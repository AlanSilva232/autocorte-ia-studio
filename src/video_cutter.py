from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.caption_renderer import (
    alpha_blend_into,
    build_caption_overlays,
    build_top_headline_overlay,
    build_watermark_overlay,
    export_srt,
    group_words_into_chunks,
)
from src.config import AppConfig
from src.face_tracker import FrameCropDecision, analyze_video_tracking
from src.intro_generator import IntroBundle, render_intro_frames
from src.models import WordTiming
from src.transcriber import get_ffmpeg_exe


def _base_ydl_opts(config: AppConfig) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "ffmpeg_location": get_ffmpeg_exe(),
    }
    if config.ytdlp_cookies_file and Path(config.ytdlp_cookies_file).exists():
        opts["cookiefile"] = config.ytdlp_cookies_file
    elif config.ytdlp_cookies_from_browser:
        opts["cookiesfrombrowser"] = (config.ytdlp_cookies_from_browser,)
    return opts


def download_video_segment(
    video_url: str,
    video_id: str,
    start_sec: float,
    end_sec: float,
    out_path: Path,
    cache_dir: Path,
    config: AppConfig,
    log: Callable[[str], None] | None = None,
) -> Path:
    """
    Baixa apenas o trecho necessário do YouTube (economiza banda e tempo!).
    Se o download por seção falhar em algum vídeo específico, faz fallback para
    baixar em cache e recortar com FFmpeg.
    """
    import yt_dlp
    from yt_dlp.utils import download_range_func

    emit = log or (lambda _m: None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return out_path

    # 1) Tenta download cirúrgico apenas da seção (com 1s de margem depois aparada)
    raw_seg_base = out_path.with_suffix("")
    opts = _base_ydl_opts(config)
    opts.update(
        {
            "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "merge_output_format": "mp4",
            "download_ranges": download_range_func(None, [(max(0.0, start_sec), end_sec)]),
            "force_keyframes_at_cuts": True,
            "outtmpl": str(raw_seg_base) + ".%(ext)s",
        }
    )

    try:
        emit(f"⬇️ Baixando trecho {int(start_sec)}s–{int(end_sec)}s do YouTube...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
        if out_path.exists() and out_path.stat().st_size > 100_000:
            return out_path
        # Caso yt-dlp tenha salvo com outra extensão
        for alt in out_path.parent.glob(f"{raw_seg_base.name}.*"):
            if alt.suffix.lower() in (".mp4", ".mkv", ".webm") and alt.stat().st_size > 100_000:
                _reencode_cut(alt, out_path, start_offset=0.0, duration=max(1.0, end_sec - start_sec))
                return out_path
    except Exception as exc:
        emit(f"⚠️ Download por seção falhou ({exc}); usando fallback com cache local...")

    # 2) Fallback: baixa o vídeo em 1080p para cache_dir e recorta com FFmpeg
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_mp4 = cache_dir / f"full1080_{video_id}.mp4"
    if not cached_mp4.exists() or cached_mp4.stat().st_size < 100_000:
        emit("⬇️ Baixando vídeo fonte para cache local...")
        full_opts = _base_ydl_opts(config)
        full_opts.update(
            {
                "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080]/best",
                "merge_output_format": "mp4",
                "outtmpl": str(cache_dir / f"full1080_{video_id}.%(ext)s"),
            }
        )
        with yt_dlp.YoutubeDL(full_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
            downloaded = Path(ydl.prepare_filename(info))
            if downloaded.exists() and downloaded != cached_mp4:
                cached_mp4 = downloaded

    _reencode_cut(cached_mp4, out_path, start_offset=start_sec, duration=max(1.0, end_sec - start_sec))
    return out_path


def _reencode_cut(src: Path, dst: Path, start_offset: float, duration: float) -> None:
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-y"]
    if start_offset > 0:
        cmd.extend(["-ss", f"{start_offset:.2f}"])
    cmd.extend(
        [
            "-i",
            str(src),
            "-t",
            f"{duration:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            str(dst),
        ]
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _crop_single_9_16(
    frame: np.ndarray,
    center_x_norm: float,
    out_w: int,
    out_h: int,
    center_y_norm: float = 0.36,
    face_h_norm: float = 0.28,
) -> np.ndarray:
    """
    Recorte 9:16 inteligente centrado em (cx, cy) com zoom suave e proteção contra
    lower-thirds/banners de patrocinador no rodapé e QR Codes nos cantos extremos.
    """
    fh, fw = frame.shape[:2]
    target_ratio = out_w / float(out_h)  # 9/16 = 0.5625

    # Evita os 12% inferiores (onde podcasts colocam tarjas/patrocinadores) sempre que o rosto permitir
    safe_bottom = int(fh * 0.88) if center_y_norm < 0.62 else fh
    avail_h = max(int(fh * 0.72), safe_bottom)

    # Aproxima suavemente quando o rosto está distante (plano aberto)
    zoom_h_factor = 0.96
    if 0.06 <= face_h_norm < 0.22:
        zoom_h_factor = max(0.74, min(0.92, face_h_norm * 4.2))

    crop_h = max(int(fh * 0.62), min(avail_h, int(round(avail_h * zoom_h_factor))))
    crop_w = int(round(crop_h * target_ratio))

    if crop_w > fw:
        crop_w = fw
        crop_h = min(fh, int(round(crop_w / target_ratio)))

    # Evita encostar nos 3% extremos laterais (QR codes / logos de canto) quando o rosto não exige
    margin_x = int(fw * 0.03) if (fw - crop_w) > int(fw * 0.08) else 0
    min_x0 = margin_x if center_x_norm > 0.22 else 0
    max_x0 = (fw - crop_w - margin_x) if center_x_norm < 0.78 else (fw - crop_w)
    if max_x0 < min_x0:
        min_x0, max_x0 = 0, fw - crop_w

    cx_px = int(round(center_x_norm * fw))
    cy_px = int(round(center_y_norm * fh))
    # Posiciona o rosto em ~36% da altura (abaixo da manchete, bem acima da legenda)
    x0 = max(min_x0, min(max_x0, cx_px - crop_w // 2))
    y0 = max(0, min(avail_h - crop_h, cy_px - int(crop_h * 0.36)))
    cropped = frame[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


def compute_split_dual_rects(
    fw: int,
    fh: int,
    left_x_norm: float,
    right_x_norm: float,
    out_w: int,
    out_h: int,
    left_y_norm: float = 0.36,
    right_y_norm: float = 0.36,
    left_h_norm: float = 0.20,
    right_h_norm: float = 0.20,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """
    Calcula os retângulos (x0, y0, x1, y1) do painel superior (esquerdo) e inferior (direito)
    garantindo matematicamente:
      - ZERO sobreposição horizontal (x1_left <= mid_x <= x0_right) -> nunca duplica a mesma pessoa!
      - Margem inferior segura contra lower-thirds/banners de patrocinador e cantos com QR Code
      - Rosto do painel de cima abaixo da manchete (~50%) e rosto de baixo acima da legenda (~29%)
    """
    half_h = out_h // 2
    panel_ratio = out_w / float(half_h)  # 1080 / 960 = 1.125
    mid_x = max(int(fw * 0.25), min(int(fw * 0.75), int(round(((left_x_norm + right_x_norm) * 0.5) * fw))))
    safe_bottom = int(fh * 0.87)

    def calc_panel(
        cx_norm: float,
        cy_norm: float,
        face_h: float,
        target_y_frac: float,
        bound_x_min: int,
        bound_x_max: int,
    ) -> tuple[int, int, int, int]:
        avail_w = max(32, bound_x_max - bound_x_min)
        avail_h = max(32, safe_bottom if cy_norm < 0.65 else fh)

        desired_crop_h = int(round(fh * max(0.46, min(0.70, face_h * 3.4))))
        crop_h = max(int(fh * 0.42), min(avail_h, desired_crop_h))
        crop_w = int(round(crop_h * panel_ratio))

        # Trava estrita dentro da sua metade (impede sobreposição/duplicação de pessoa!)
        if crop_w > avail_w:
            crop_w = avail_w
            crop_h = min(avail_h, max(32, int(round(crop_w / panel_ratio))))

        cx_px = int(round(cx_norm * fw))
        cy_px = int(round(cy_norm * fh))
        x0 = max(bound_x_min, min(bound_x_max - crop_w, cx_px - crop_w // 2))
        y0 = max(0, min(avail_h - crop_h, cy_px - int(crop_h * target_y_frac)))
        return (x0, y0, x0 + crop_w, y0 + crop_h)

    # Pequena margem nas bordas externas (2%) quando há espaço para cortar QR Codes de canto
    outer_pad = int(fw * 0.02)
    left_min = outer_pad if left_x_norm > 0.18 else 0
    right_max = (fw - outer_pad) if right_x_norm < 0.82 else fw

    top_rect = calc_panel(left_x_norm, left_y_norm, left_h_norm, target_y_frac=0.50, bound_x_min=left_min, bound_x_max=mid_x)
    bot_rect = calc_panel(right_x_norm, right_y_norm, right_h_norm, target_y_frac=0.29, bound_x_min=mid_x, bound_x_max=right_max)
    return top_rect, bot_rect


def _crop_split_dual(
    frame: np.ndarray,
    left_x_norm: float,
    right_x_norm: float,
    out_w: int,
    out_h: int,
    left_y_norm: float = 0.36,
    right_y_norm: float = 0.36,
    left_h_norm: float = 0.20,
    right_h_norm: float = 0.20,
) -> np.ndarray:
    """Layout Split-Screen vertical (máx. 2 painéis) sem sobreposição horizontal entre as pessoas."""
    fh, fw = frame.shape[:2]
    half_h = out_h // 2
    (lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1) = compute_split_dual_rects(
        fw=fw,
        fh=fh,
        left_x_norm=left_x_norm,
        right_x_norm=right_x_norm,
        out_w=out_w,
        out_h=out_h,
        left_y_norm=left_y_norm,
        right_y_norm=right_y_norm,
        left_h_norm=left_h_norm,
        right_h_norm=right_h_norm,
    )
    top = cv2.resize(frame[ly0:ly1, lx0:lx1], (out_w, half_h), interpolation=cv2.INTER_LINEAR)
    bottom = cv2.resize(frame[ry0:ry1, rx0:rx1], (out_w, half_h), interpolation=cv2.INTER_LINEAR)
    combined = np.vstack([top, bottom])
    combined[half_h - 3 : half_h + 3, :] = (16, 18, 26)
    return combined


def detect_speech_keep_intervals(
    video_path: Path,
    min_silence_sec: float = 0.95,
    keep_pad_sec: float = 0.14,
    threshold_db: float = -36.0,
) -> tuple[list[tuple[float, float]], float]:
    """
    Detecta pausas longas de silêncio (>= min_silence_sec) no áudio do corte e devolve
    os intervalos de fala a manter (jump cuts suaves mantendo respiro natural).
    """
    ffmpeg = get_ffmpeg_exe()
    sr = 16000
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    audio = np.frombuffer(res.stdout, dtype=np.float32)
    total_dur = len(audio) / float(sr)
    if total_dur < 6.0:
        return [(0.0, total_dur)], total_dur

    win_sec = 0.05  # janelas de 50ms
    win_n = int(sr * win_sec)
    n_wins = len(audio) // win_n
    if n_wins <= 2:
        return [(0.0, total_dur)], total_dur

    frames = audio[: n_wins * win_n].reshape(n_wins, win_n)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    # Limiar adaptativo: nunca corta fala baixa, só silêncio real relativo ao nível do áudio
    ref_rms = float(np.percentile(rms, 85))
    abs_thresh = 10.0 ** (threshold_db / 20.0)
    thresh = min(abs_thresh, max(0.004, ref_rms * 0.14))
    is_silent = rms < thresh

    # Encontra blocos contínuos de silêncio >= min_silence_sec
    min_sil_wins = int(round(min_silence_sec / win_sec))
    pad_wins = int(round(keep_pad_sec / win_sec))

    cut_ranges: list[tuple[float, float]] = []
    i = 0
    while i < n_wins:
        if not is_silent[i]:
            i += 1
            continue
        j = i
        while j < n_wins and is_silent[j]:
            j += 1
        # Evita cortar o início/fim absoluto se muito curto; mantém pad natural nos dois lados
        if (j - i) >= min_sil_wins and i > 2 and j < n_wins - 2:
            c_start = (i + pad_wins) * win_sec
            c_end = (j - pad_wins) * win_sec
            if c_end - c_start >= 0.40:
                cut_ranges.append((c_start, c_end))
        i = j

    if not cut_ranges:
        return [(0.0, total_dur)], total_dur

    keep: list[tuple[float, float]] = []
    cursor = 0.0
    for cs, ce in cut_ranges:
        if cs > cursor + 0.1:
            keep.append((round(cursor, 3), round(cs, 3)))
        cursor = ce
    if total_dur > cursor + 0.1:
        keep.append((round(cursor, 3), round(total_dur, 3)))
    return keep, total_dur


def remap_words_for_keep_intervals(
    words: list[WordTiming],
    keep_intervals: list[tuple[float, float]],
) -> list[WordTiming]:
    """Remapeia timestamps de palavras após remoção suave de silêncios (jump cuts)."""
    if not keep_intervals or len(keep_intervals) <= 1:
        return words

    # Constrói offsets acumulados para cada segmento mantido
    mapped_segs: list[tuple[float, float, float]] = []  # (orig_start, orig_end, new_start)
    acc = 0.0
    for s, e in keep_intervals:
        mapped_segs.append((s, e, acc))
        acc += max(0.0, e - s)

    def map_t(t: float) -> float:
        for os_, oe_, ns_ in mapped_segs:
            if t <= os_:
                return ns_
            if os_ <= t <= oe_:
                return ns_ + (t - os_)
        return acc

    out: list[WordTiming] = []
    for w in words:
        ns = map_t(w.start)
        ne = max(ns + 0.07, map_t(w.end))
        if out and ns < out[-1].end:
            out[-1].end = max(out[-1].start + 0.05, ns)
        out.append(WordTiming(word=w.word, start=round(ns, 3), end=round(ne, 3)))
    return out


def trim_long_silences(
    raw_clip_path: Path,
    words: list[WordTiming],
    log: Callable[[str], None] | None = None,
) -> tuple[Path, list[WordTiming]]:
    """
    Remove pausas longas de silêncio (>= 0.95s) com jump cuts suaves, deixando o ritmo
    mais ágil no TikTok/Shorts e mantendo as legendas 100% sincronizadas.
    """
    emit = log or (lambda _m: None)
    try:
        keep, total_dur = detect_speech_keep_intervals(raw_clip_path)
    except Exception:
        return raw_clip_path, words

    kept_dur = sum(e - s for s, e in keep)
    saved = total_dur - kept_dur
    if len(keep) <= 1 or saved < 0.65 or len(keep) > 20:
        return raw_clip_path, words

    trimmed_path = raw_clip_path.with_name("_raw_clip_trimmed.mp4")
    ffmpeg = get_ffmpeg_exe()
    parts: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []
    for idx, (s, e) in enumerate(keep):
        dur = max(0.1, e - s)
        fade_d = min(0.02, dur * 0.15)
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}];")
        parts.append(
            f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fade_d:.3f},afade=t=out:st={max(0.0, dur - fade_d):.3f}:d={fade_d:.3f}[a{idx}];"
        )
        v_labels.append(f"[v{idx}]")
        a_labels.append(f"[a{idx}]")

    concat_inputs = "".join(f"{v}{a}" for v, a in zip(v_labels, a_labels))
    filter_complex = "".join(parts) + f"{concat_inputs}concat=n={len(keep)}:v=1:a=1[vout][aout]"

    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(raw_clip_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(trimmed_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if trimmed_path.exists() and trimmed_path.stat().st_size > 50_000:
            emit(f"⚡ Jump cuts suaves: removidos {saved:.1f}s de pausas longas ({len(keep) - 1} corte(s)).")
            new_words = remap_words_for_keep_intervals(words, keep)
            return trimmed_path, new_words
    except Exception as exc:
        emit(f"⚠️ Jump cut de silêncio ignorado ({exc}); seguindo com áudio contínuo.")
        if trimmed_path.exists():
            try:
                trimmed_path.unlink()
            except OSError:
                pass
    return raw_clip_path, words


def _render_split_blur(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Mantém o vídeo 16:9 nítido no centro sobre um fundo 9:16 desfocado elegante."""
    fh, fw = frame.shape[:2]
    # Fundo desfocado preenchendo 9:16
    bg = _crop_single_9_16(frame, 0.5, out_w // 4, out_h // 4)
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    bg = cv2.resize(bg, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    bg = (bg.astype(np.float32) * 0.42).astype(np.uint8)

    # Vídeo original centralizado ocupando toda a largura
    fg_h = int(round(out_w * (fh / float(max(1, fw)))))
    fg_h = min(out_h - 320, max(360, fg_h))
    fg = cv2.resize(frame, (out_w, fg_h), interpolation=cv2.INTER_LINEAR)

    y0 = (out_h - fg_h) // 2 - 40
    y0 = max(240, min(out_h - fg_h - 260, y0))
    bg[y0 : y0 + fg_h, 0:out_w] = fg
    return bg


def render_vertical_clip(
    raw_clip_path: Path,
    output_mp4_path: Path,
    srt_path: Path,
    thumb_path: Path,
    words: list[WordTiming],
    hook_headline: str,
    config: AppConfig,
    intro_bundle: IntroBundle | None = None,
    log: Callable[[str], None] | None = None,
) -> float:
    """
    Renderiza o corte final em 1080x1920 (9:16) com:
      - Intro viral única opcional com voz neural + zoom + legenda gigante + transição whoosh
      - Smart Face Tracking (ou Split-Screen automático para 2 pessoas / Split-Blur)
      - Headline viral no topo (opcional)
      - Legendas dinâmicas palavra-por-palavra estilo TikTok
      - Marca d'água discreta do canal
      - Áudio original sincronizado e normalizado (loudnorm)
    Retorna a duração final em segundos.
    """
    emit = log or (lambda _m: None)
    out_w = int(config.video_width)
    out_h = int(config.video_height)

    cap = cv2.VideoCapture(str(raw_clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo recortado: {raw_clip_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or float(config.video_fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    # 1) Análise de Face Tracking
    crop_mode = (config.crop_mode or "smart_face").lower()
    decisions: list[FrameCropDecision] = []
    if crop_mode == "smart_face":
        emit("🎯 Rodando Smart Face Tracking (acompanhando quem fala)...")
        decisions = analyze_video_tracking(raw_clip_path, sample_fps=4.0, enable_dual_split=True, log=emit)
    else:
        decisions = [FrameCropDecision(mode="single", center_x=0.5)] * max(1, total_frames)

    # 2) Pré-renderização rápida de legendas, headline e marca d'água
    chunks, caption_overlays = build_caption_overlays(words, config)
    has_intro = bool(intro_bundle is not None and intro_bundle.audio_wav_path.exists())
    intro_dur = float(intro_bundle.duration) if has_intro and intro_bundle else 0.0

    # Exporta SRT completo (intro + corte principal com timestamps deslocados)
    srt_chunks = []
    if has_intro and intro_bundle:
        srt_chunks.extend(group_words_into_chunks(intro_bundle.words, max_words=3, max_chars=21))
    for ch in chunks:
        shifted_words = [
            WordTiming(word=w.word, start=w.start + intro_dur, end=w.end + intro_dur)
            for w in ch.words
        ]
        srt_chunks.append(type(ch)(words=shifted_words, start=ch.start + intro_dur, end=ch.end + intro_dur))
    export_srt(srt_chunks, srt_path)

    headline_ov = (
        build_top_headline_overlay(hook_headline, config)
        if config.show_top_headline and hook_headline
        else None
    )
    watermark_ov = build_watermark_overlay(config.channel_handle, config)

    # Posições verticais seguras:
    # - Manchete bem no topo (nunca tampa rostos)
    # - Legenda em single: 70%; em split_dual: 76.5% (abaixo do rosto do painel inferior!)
    headline_y = int(out_h * 0.032)
    caption_y_single = int(out_h * 0.70)
    caption_y_split = int(out_h * 0.765)
    watermark_y = int(out_h * 0.905)

    # 3) Pipe de vídeo raw BGR direto para FFmpeg + áudio (intro + original) normalizado
    # IMPORTANTE: usar arquivo de log (não PIPE) no stderr evita deadlock de buffer no Windows!
    ffmpeg = get_ffmpeg_exe()
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_log_path = output_mp4_path.with_suffix(".ffmpeg.log")

    audio_post = ",loudnorm=I=-14:TP=-1.5:LRA=11" if config.audio_normalize else ""
    if has_intro and intro_bundle:
        filter_complex = (
            "[1:a]aresample=48000,aformat=channel_layouts=stereo[a0];"
            "[2:a]aresample=48000,aformat=channel_layouts=stereo[a1];"
            f"[a0][a1]concat=n=2:v=0:a=1{audio_post}[aout]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-nostats",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{src_fps:.3f}",
            "-i",
            "pipe:0",
            "-i",
            str(intro_bundle.audio_wav_path),
            "-i",
            str(raw_clip_path),
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4_path),
        ]
    else:
        audio_filter = "loudnorm=I=-14:TP=-1.5:LRA=11" if config.audio_normalize else "anull"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-nostats",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{src_fps:.3f}",
            "-i",
            "pipe:0",
            "-i",
            str(raw_clip_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-af",
            audio_filter,
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_mp4_path),
        ]

    intro_frame_count = int(round(intro_dur * src_fps)) if has_intro else 0
    emit(
        f"🎬 Renderizando corte 9:16 ({out_w}x{out_h}, ~{total_frames + intro_frame_count} frames)"
        + (f" com intro viral ({intro_dur:.1f}s)..." if has_intro else " com legendas dinâmicas...")
    )
    log_fp = open(ffmpeg_log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=log_fp,
    )

    def _compose_vertical_frame(frame: np.ndarray, idx: int) -> tuple[np.ndarray, str]:
        if crop_mode == "split_blur":
            return _render_split_blur(frame, out_w, out_h), "single"
        if crop_mode == "center":
            return _crop_single_9_16(frame, 0.5, out_w, out_h), "single"
        dec = (
            decisions[idx]
            if idx < len(decisions)
            else (decisions[-1] if decisions else FrameCropDecision("single", 0.5))
        )
        if dec.mode == "split_dual":
            return (
                _crop_split_dual(
                    frame,
                    dec.left_x,
                    dec.right_x,
                    out_w,
                    out_h,
                    left_y_norm=dec.left_y,
                    right_y_norm=dec.right_y,
                    left_h_norm=dec.left_h,
                    right_h_norm=dec.right_h,
                ),
                "split_dual",
            )
        return (
            _crop_single_9_16(
                frame,
                dec.center_x,
                out_w,
                out_h,
                center_y_norm=dec.center_y,
                face_h_norm=dec.face_h,
            ),
            "single",
        )

    cap = cv2.VideoCapture(str(raw_clip_path))
    ov_idx = 0
    ov_count = len(caption_overlays)
    frame_idx = 0
    written_frames = 0
    intro_written = False
    thumb_saved = False
    thumb_target_frame = max(10, min(60, total_frames // 5 if total_frames else 30))
    next_progress_pct = 25

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            canvas, active_layout = _compose_vertical_frame(frame, frame_idx)

            # Na primeira leitura, gera e envia os frames da Intro usando o próprio frame real do vídeo!
            if has_intro and intro_bundle and not intro_written:
                # Para a intro, garante fundo em plano único focado no rosto (mais limpo que split)
                intro_bg = (
                    _crop_single_9_16(frame, 0.5, out_w, out_h)
                    if active_layout == "split_dual"
                    else canvas
                )
                intro_frames = render_intro_frames(intro_bg, intro_bundle, fps=src_fps, config=config)
                assert proc.stdin is not None
                for iframe in intro_frames:
                    if watermark_ov is not None:
                        alpha_blend_into(iframe, watermark_ov[0], watermark_ov[1], watermark_y)
                    proc.stdin.write(iframe.tobytes())
                    written_frames += 1
                intro_written = True

            t_sec = frame_idx / float(max(1.0, src_fps))
            if headline_ov is not None:
                alpha_blend_into(canvas, headline_ov[0], headline_ov[1], headline_y)

            # Avança ponteiro de legenda em O(1) e usa altura segura conforme o layout
            while ov_idx < ov_count and caption_overlays[ov_idx].end < t_sec:
                ov_idx += 1
            if ov_idx < ov_count:
                cur_ov = caption_overlays[ov_idx]
                if cur_ov.start <= t_sec <= cur_ov.end:
                    active_cap_y = caption_y_split if active_layout == "split_dual" else caption_y_single
                    alpha_blend_into(canvas, cur_ov.bgr, cur_ov.alpha, active_cap_y)

            if watermark_ov is not None:
                alpha_blend_into(canvas, watermark_ov[0], watermark_ov[1], watermark_y)

            if not thumb_saved and frame_idx >= thumb_target_frame:
                cv2.imwrite(str(thumb_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                thumb_saved = True

            assert proc.stdin is not None
            proc.stdin.write(canvas.tobytes())
            frame_idx += 1
            written_frames += 1

            if total_frames > 0:
                pct = int((frame_idx * 100) / total_frames)
                if pct >= next_progress_pct and next_progress_pct < 100:
                    emit(f"⏳ Renderizando vídeo 9:16... {next_progress_pct}% ({frame_idx}/{total_frames} frames)")
                    next_progress_pct += 25
    finally:
        cap.release()
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass

    retcode = proc.wait()
    log_fp.close()
    err_msg = ""
    if ffmpeg_log_path.exists():
        try:
            err_msg = ffmpeg_log_path.read_text(encoding="utf-8", errors="ignore")[-600:]
            ffmpeg_log_path.unlink()
        except OSError:
            pass

    if retcode != 0:
        raise RuntimeError(f"FFmpeg falhou ao renderizar o corte (código {retcode}): {err_msg}")

    if not output_mp4_path.exists() or output_mp4_path.stat().st_size < 10_000:
        raise RuntimeError(f"FFmpeg terminou mas o vídeo final ficou vazio/inválido. Log: {err_msg}")

    duration = written_frames / float(max(1.0, src_fps))
    emit(f"✅ Corte renderizado com sucesso ({duration:.1f}s)!")
    return round(duration, 2)
