from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import requests

from src.config import ROOT_DIR, AppConfig
from src.models import TranscriptSegment, WordTiming


GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def get_ffmpeg_exe() -> str:
    """
    Retorna o caminho do FFmpeg e garante que um executável chamado exatamente `ffmpeg.exe`
    esteja no PATH do processo (necessário para `yt_dlp.downloader.external.FFmpegFD.available()`
    funcionar no download parcial por seção sem baixar o vídeo inteiro!).
    """
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg") or "ffmpeg"

    if exe and exe != "ffmpeg" and not shutil.which("ffmpeg"):
        try:
            bin_dir = ROOT_DIR / "tmp" / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            shim = bin_dir / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
            if not shim.exists() or shim.stat().st_size != Path(exe).stat().st_size:
                try:
                    if shim.exists():
                        shim.unlink()
                    os.link(exe, shim)
                except OSError:
                    shutil.copy2(exe, shim)
            bin_str = str(bin_dir.resolve())
            cur_path = os.environ.get("PATH", "")
            if bin_str not in cur_path:
                os.environ["PATH"] = f"{bin_str}{os.pathsep}{cur_path}"
        except Exception:
            pass

    return exe


def _base_ydl_opts(config: AppConfig) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
    }
    if config.ytdlp_cookies_file and Path(config.ytdlp_cookies_file).exists():
        opts["cookiefile"] = config.ytdlp_cookies_file
    elif config.ytdlp_cookies_from_browser:
        opts["cookiesfrombrowser"] = (config.ytdlp_cookies_from_browser,)
    return opts


def parse_youtube_json3(raw_json: str) -> list[TranscriptSegment]:
    """Parseia legendas json3 do YouTube preservando timestamps palavra por palavra."""
    data = json.loads(raw_json)
    events = data.get("events") or []
    segments: list[TranscriptSegment] = []

    for idx, ev in enumerate(events):
        segs = ev.get("segs")
        if not segs:
            continue
        t_start_ms = int(ev.get("tStartMs", 0))
        d_dur_ms = int(ev.get("dDurationMs", 0))
        if d_dur_ms <= 0 and idx + 1 < len(events):
            next_start = int(events[idx + 1].get("tStartMs", t_start_ms + 2500))
            d_dur_ms = max(400, min(6000, next_start - t_start_ms))
        if d_dur_ms <= 0:
            d_dur_ms = 2500

        seg_start = t_start_ms / 1000.0
        seg_end = (t_start_ms + d_dur_ms) / 1000.0

        words: list[WordTiming] = []
        raw_parts: list[str] = []
        for s_idx, piece in enumerate(segs):
            txt = str(piece.get("utf8", ""))
            if not txt or txt == "\n":
                continue
            cleaned = re.sub(r"\s+", " ", txt).strip()
            if not cleaned:
                continue
            raw_parts.append(cleaned)
            offset_ms = int(piece.get("tOffsetMs", 0) or 0)
            w_start = (t_start_ms + offset_ms) / 1000.0

            # Calcula fim da palavra usando o próximo token ou o fim do evento
            next_w_start = seg_end
            for nxt in segs[s_idx + 1:]:
                ntxt = str(nxt.get("utf8", "")).strip()
                if ntxt:
                    nxt_off = int(nxt.get("tOffsetMs", 0) or 0)
                    if nxt_off > offset_ms:
                        next_w_start = (t_start_ms + nxt_off) / 1000.0
                    break

            sub_tokens = [tok for tok in cleaned.split(" ") if tok]
            if len(sub_tokens) == 1:
                words.append(WordTiming(word=sub_tokens[0], start=w_start, end=max(w_start + 0.08, next_w_start)))
            else:
                span = max(0.15, next_w_start - w_start)
                step = span / len(sub_tokens)
                for k, tok in enumerate(sub_tokens):
                    words.append(
                        WordTiming(
                            word=tok,
                            start=w_start + k * step,
                            end=w_start + (k + 1) * step,
                        )
                    )

        full_text = re.sub(r"\s+", " ", " ".join(raw_parts)).strip()
        if not full_text:
            continue
        segments.append(TranscriptSegment(start=seg_start, end=seg_end, text=full_text, words=words))

    return _merge_short_segments(segments)


def _vtt_time_to_sec(ts: str) -> float:
    parts = ts.replace(",", ".").strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def parse_vtt(raw_vtt: str) -> list[TranscriptSegment]:
    """Parser de fallback para arquivos .vtt do YouTube."""
    blocks = re.split(r"\r?\n\r?\n", raw_vtt)
    segments: list[TranscriptSegment] = []
    last_text = ""

    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        time_idx = -1
        for i, ln in enumerate(lines):
            if "-->" in ln:
                time_idx = i
                break
        if time_idx < 0:
            continue
        m = re.search(r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})", lines[time_idx])
        if not m:
            continue
        start = _vtt_time_to_sec(m.group(1))
        end = _vtt_time_to_sec(m.group(2))
        text_lines = lines[time_idx + 1:]
        text = " ".join(text_lines)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text == last_text:
            continue
        last_text = text
        words = interpolate_words(text, start, end)
        segments.append(TranscriptSegment(start=start, end=end, text=text, words=words))

    return _merge_short_segments(segments)


def interpolate_words(text: str, start: float, end: float) -> list[WordTiming]:
    tokens = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    if not tokens:
        return []
    total_dur = max(0.2, end - start)
    weights = [max(1, len(re.sub(r"\W+", "", t))) for t in tokens]
    total_weight = sum(weights) or len(tokens)
    cursor = start
    out: list[WordTiming] = []
    for tok, w in zip(tokens, weights):
        dur = total_dur * (w / total_weight)
        out.append(WordTiming(word=tok, start=cursor, end=cursor + dur))
        cursor += dur
    return out


def _merge_short_segments(segments: list[TranscriptSegment], max_gap: float = 0.6, max_dur: float = 10.0) -> list[TranscriptSegment]:
    if not segments:
        return []
    merged: list[TranscriptSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if (seg.start - prev.end) <= max_gap and (seg.end - prev.start) <= max_dur and len(prev.text) < 120:
            combined_text = (prev.text + " " + seg.text).strip()
            combined_words = list(prev.words) + list(seg.words)
            merged[-1] = TranscriptSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                text=combined_text,
                words=combined_words,
            )
        else:
            merged.append(seg)
    return merged


def fetch_youtube_subtitles(
    video_url: str,
    video_id: str,
    cache_dir: Path,
    config: AppConfig,
    language: str = "pt",
) -> list[TranscriptSegment]:
    """Tenta baixar legendas (manuais ou automáticas) do YouTube sem baixar o vídeo."""
    import yt_dlp

    sub_dir = cache_dir / f"subs_{video_id}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Verifica se já temos legenda em cache
    for ext in ("json3", "vtt"):
        existing = sorted(sub_dir.glob(f"*.{ext}"))
        if existing:
            raw = existing[0].read_text(encoding="utf-8", errors="ignore")
            segs = parse_youtube_json3(raw) if ext == "json3" else parse_vtt(raw)
            if segs:
                return segs

    langs = [language, f"{language}-BR", "pt", "pt-BR", "en"]
    dedup_langs: list[str] = []
    for lg in langs:
        if lg and lg not in dedup_langs:
            dedup_langs.append(lg)

    opts = _base_ydl_opts(config)
    opts.update(
        {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": dedup_langs,
            "subtitlesformat": "json3/vtt/best",
            "outtmpl": str(sub_dir / "%(id)s.%(ext)s"),
        }
    )

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
    except Exception:
        pass

    # Prefere português e formato json3 (tem timestamps por palavra)
    candidates = list(sub_dir.glob("*.json3")) + list(sub_dir.glob("*.vtt"))
    if not candidates:
        return []

    def rank_file(p: Path) -> tuple[int, int]:
        name = p.name.lower()
        is_pt = 0 if (".pt" in name) else 1
        is_json3 = 0 if p.suffix.lower() == ".json3" else 1
        return (is_pt, is_json3)

    candidates.sort(key=rank_file)
    chosen = candidates[0]
    raw = chosen.read_text(encoding="utf-8", errors="ignore")
    if chosen.suffix.lower() == ".json3":
        return parse_youtube_json3(raw)
    return parse_vtt(raw)


def transcribe_audio_with_groq(
    audio_path: Path,
    config: AppConfig,
    language: str = "pt",
    time_offset: float = 0.0,
) -> list[TranscriptSegment]:
    """Transcreve um arquivo de áudio (<24MB) via Groq Whisper com timestamps palavra por palavra."""
    if not config.groq_api_key:
        raise RuntimeError("GROQ_API_KEY não configurada.")
    if not audio_path.exists():
        raise FileNotFoundError(f"Áudio não encontrado: {audio_path}")

    with open(audio_path, "rb") as f:
        resp = requests.post(
            GROQ_TRANSCRIBE_URL,
            headers={"Authorization": f"Bearer {config.groq_api_key}"},
            files={"file": (audio_path.name, f, "audio/mpeg")},
            data={
                "model": config.groq_whisper_model or "whisper-large-v3-turbo",
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["word", "segment"],
                "language": language[:2] if language else "pt",
            },
            timeout=120,
        )
    resp.raise_for_status()
    payload = resp.json()

    raw_words = payload.get("words") or []
    all_words: list[WordTiming] = []
    for w in raw_words:
        txt = str(w.get("word", "")).strip()
        if not txt:
            continue
        all_words.append(
            WordTiming(
                word=txt,
                start=float(w.get("start", 0.0)) + time_offset,
                end=float(w.get("end", 0.0)) + time_offset,
            )
        )

    raw_segments = payload.get("segments") or []
    segments: list[TranscriptSegment] = []
    for seg in raw_segments:
        s_start = float(seg.get("start", 0.0)) + time_offset
        s_end = float(seg.get("end", 0.0)) + time_offset
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        seg_words = [w for w in all_words if w.start >= s_start - 0.15 and w.end <= s_end + 0.2]
        if not seg_words:
            seg_words = interpolate_words(text, s_start, s_end)
        segments.append(TranscriptSegment(start=s_start, end=s_end, text=text, words=seg_words))

    if not segments and all_words:
        full_text = " ".join(w.word for w in all_words)
        segments.append(
            TranscriptSegment(
                start=all_words[0].start,
                end=all_words[-1].end,
                text=full_text,
                words=all_words,
            )
        )
    return segments


def _download_audio_and_transcribe_groq(
    video_url: str,
    video_id: str,
    cache_dir: Path,
    config: AppConfig,
    language: str = "pt",
    log: Callable[[str], None] | None = None,
) -> list[TranscriptSegment]:
    import yt_dlp

    emit = log or (lambda _m: None)
    audio_dir = cache_dir / f"audio_{video_id}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    mp3_path = audio_dir / f"{video_id}.mp3"

    if not mp3_path.exists():
        emit("🎧 Baixando áudio leve para transcrição via Groq Whisper...")
        opts = _base_ydl_opts(config)
        opts.update(
            {
                "format": "bestaudio/best",
                "outtmpl": str(audio_dir / f"{video_id}.%(ext)s"),
            }
        )
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
            downloaded = Path(ydl.prepare_filename(info))

        # Converte para mono 16kHz 32kbps mp3 (~240KB por minuto — 60 min cabe em ~14MB!)
        ffmpeg = get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(downloaded),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # Divide em partes de 25 minutos caso o arquivo seja grande (>20MB)
    size_mb = mp3_path.stat().st_size / (1024 * 1024)
    if size_mb <= 20.0:
        emit("📝 Transcrevendo áudio com Groq Whisper...")
        return transcribe_audio_with_groq(mp3_path, config=config, language=language, time_offset=0.0)

    chunk_sec = 1500  # 25 min
    ffmpeg = get_ffmpeg_exe()
    pattern = str(audio_dir / "part_%03d.mp3")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(mp3_path),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_sec),
            "-c",
            "copy",
            pattern,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    parts = sorted(audio_dir.glob("part_*.mp3"))
    all_segments: list[TranscriptSegment] = []
    for idx, part in enumerate(parts):
        emit(f"📝 Transcrevendo parte {idx + 1}/{len(parts)} via Groq Whisper...")
        segs = transcribe_audio_with_groq(
            part, config=config, language=language, time_offset=idx * chunk_sec
        )
        all_segments.extend(segs)
    return all_segments


def get_full_transcript(
    video_url: str,
    video_id: str,
    cache_dir: Path,
    config: AppConfig,
    language: str = "pt",
    log: Callable[[str], None] | None = None,
) -> list[TranscriptSegment]:
    """Obtém a transcrição completa do vídeo (legendas YouTube rápidas -> fallback Groq Whisper)."""
    emit = log or (lambda _m: None)
    emit("📄 Buscando legendas/transcrição do vídeo no YouTube...")
    segments = fetch_youtube_subtitles(
        video_url=video_url,
        video_id=video_id,
        cache_dir=cache_dir,
        config=config,
        language=language,
    )
    if segments and len(segments) >= 5:
        emit(f"✅ Transcrição obtida do YouTube ({len(segments)} trechos).")
        return segments

    if config.groq_api_key:
        emit("⚡ Vídeo sem legenda nativa — usando Groq Whisper (ultra-rápido)...")
        return _download_audio_and_transcribe_groq(
            video_url=video_url,
            video_id=video_id,
            cache_dir=cache_dir,
            config=config,
            language=language,
            log=emit,
        )

    if segments:
        return segments

    raise RuntimeError(
        "Este vídeo não tem legendas no YouTube e GROQ_API_KEY não está configurada para transcrição de áudio."
    )


def extract_clip_word_timings(
    clip_media_path: Path,
    start_sec: float,
    end_sec: float,
    full_segments: list[TranscriptSegment],
    config: AppConfig,
    language: str = "pt",
    log: Callable[[str], None] | None = None,
) -> list[WordTiming]:
    """
    Obtém timestamps precisos palavra-por-palavra (relativos ao início do corte, t=0)
    para renderizar legendas dinâmicas estilo TikTok.
    Prioridade:
      1) Groq Whisper no áudio exato do corte (~1-2s, pontuação e sync perfeitos)
      2) Palavras do json3/vtt do YouTube deslocadas por -start_sec
    """
    emit = log or (lambda _m: None)
    if config.groq_api_key and clip_media_path.exists():
        tmp_mp3 = clip_media_path.with_suffix(".clip_whisper.mp3")
        try:
            ffmpeg = get_ffmpeg_exe()
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(clip_media_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-b:a",
                    "48k",
                    str(tmp_mp3),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            emit("🎯 Sincronizando legendas palavra-por-palavra via Groq Whisper...")
            segs = transcribe_audio_with_groq(tmp_mp3, config=config, language=language, time_offset=0.0)
            words = [w for seg in segs for w in seg.words if w.word.strip()]
            if words:
                return _normalize_word_timings(words, max_duration=max(1.0, end_sec - start_sec))
        except Exception as exc:
            emit(f"⚠️ Groq Whisper falhou no corte ({exc}); usando timestamps da transcrição base.")
        finally:
            if tmp_mp3.exists():
                try:
                    tmp_mp3.unlink()
                except OSError:
                    pass

    # Fallback: extrai das legendas do YouTube já carregadas
    clip_words: list[WordTiming] = []
    for seg in full_segments:
        if seg.end < start_sec - 0.3 or seg.start > end_sec + 0.3:
            continue
        source_words = seg.words if seg.words else interpolate_words(seg.text, seg.start, seg.end)
        for w in source_words:
            if w.end < start_sec or w.start > end_sec:
                continue
            rel_start = max(0.0, w.start - start_sec)
            rel_end = min(end_sec - start_sec, max(rel_start + 0.08, w.end - start_sec))
            clip_words.append(WordTiming(word=w.word, start=rel_start, end=rel_end))

    return _normalize_word_timings(clip_words, max_duration=max(1.0, end_sec - start_sec))


def _normalize_word_timings(words: list[WordTiming], max_duration: float) -> list[WordTiming]:
    cleaned: list[WordTiming] = []
    for w in sorted(words, key=lambda item: item.start):
        txt = w.word.strip()
        if not txt:
            continue
        s = max(0.0, min(max_duration - 0.05, float(w.start)))
        e = max(s + 0.07, min(max_duration, float(w.end)))
        if cleaned and s < cleaned[-1].start:
            s = cleaned[-1].start
        if cleaned and s < cleaned[-1].end:
            cleaned[-1].end = max(cleaned[-1].start + 0.05, s)
        cleaned.append(WordTiming(word=txt, start=s, end=e))
    return cleaned


def split_transcript_for_llm(
    segments: list[TranscriptSegment],
    max_chars: int = 42000,
    overlap_lines: int = 40,
    video_duration: float = 0.0,
) -> list[str]:
    """
    Formata a transcrição usando SEGUNDOS INTEIROS exatos `[1245s]` para o LLM
    NUNCA precisar converter HH:MM:SS de cabeça (evitando erros de timestamp).
    Em vídeos longos (> 6 min), remove automaticamente os primeiros 45s (vinheta/intro)
    e os últimos 95s (aviso legal, tela 'Assista Também' e encerramento).
    Vídeos longos são divididos em blocos (com sobreposição) para a IA ler tudo.
    """
    total_dur = video_duration or (segments[-1].end if segments else 0.0)
    trim_start = 45.0 if total_dur >= 360.0 else 0.0
    trim_end = (total_dur - 95.0) if total_dur >= 420.0 else total_dur

    filtered = [
        seg for seg in segments if seg.start >= trim_start and seg.end <= max(trim_start + 60.0, trim_end)
    ]
    use_segments = filtered if len(filtered) >= 12 else segments

    lines: list[str] = []
    for seg in use_segments:
        sec_int = int(max(0, round(seg.start)))
        lines.append(f"[{sec_int}s] {seg.text}")

    blocks: list[str] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + len(lines[end]) + 1 <= max_chars):
            size += len(lines[end]) + 1
            end += 1
        blocks.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        start = max(start + 1, end - overlap_lines)
    return blocks


def format_transcript_for_llm(
    segments: list[TranscriptSegment],
    max_chars: int = 42000,
    video_duration: float = 0.0,
) -> str:
    """Compatibilidade: retorna o primeiro bloco formatado da transcrição."""
    blocks = split_transcript_for_llm(segments, max_chars=max_chars, video_duration=video_duration)
    return blocks[0] if blocks else ""
