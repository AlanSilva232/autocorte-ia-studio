from __future__ import annotations

import asyncio
import random
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.caption_renderer import TimedOverlay, alpha_blend_into, build_caption_overlays
from src.config import AppConfig
from src.models import WordTiming
from src.transcriber import get_ffmpeg_exe, interpolate_words


INTRO_VOICES = ("pt-BR-AntonioNeural", "pt-BR-FranciscaNeural")


@dataclass
class IntroBundle:
    text: str
    voice: str
    audio_wav_path: Path
    duration: float
    words: list[WordTiming]


def _pick_intro_voice(configured: str) -> str:
    val = (configured or "").strip()
    if not val or val.lower() == "auto":
        return random.choice(INTRO_VOICES)
    return val


async def _synthesize_edge_tts_async(
    text: str,
    voice: str,
    rate: str,
    out_mp3: Path,
) -> list[WordTiming]:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, boundary="WordBoundary")
    words: list[WordTiming] = []
    out_mp3.parent.mkdir(parents=True, exist_ok=True)

    with open(out_mp3, "wb") as f:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                w_text = str(chunk.get("text") or "").strip()
                if not w_text:
                    continue
                start_s = float(chunk.get("offset", 0)) / 10_000_000.0
                dur_s = float(chunk.get("duration", 1_500_000)) / 10_000_000.0
                words.append(WordTiming(word=w_text, start=start_s, end=start_s + max(0.08, dur_s)))
    return words


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def _decode_mp3_to_pcm_float(mp3_path: Path, sample_rate: int = 48000) -> np.ndarray:
    """Decodifica MP3 para array float32 mono em [-1, 1] usando FFmpeg."""
    ffmpeg = get_ffmpeg_exe()
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mp3_path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _synth_whoosh_impact(sample_rate: int = 48000, duration: float = 0.28) -> np.ndarray:
    """Sintetiza um whoosh + sub-impacto cinematográfico limpo para a virada da intro pro corte."""
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)

    # Ruído filtrado suave subindo até o ponto de impacto
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    # Passa-baixa simples por média móvel
    kernel = np.ones(18, dtype=np.float32) / 18.0
    whoosh = np.convolve(noise, kernel, mode="same")
    env_whoosh = np.power(np.sin(np.pi * t / duration), 1.4).astype(np.float32)
    whoosh = whoosh * env_whoosh * 0.24

    # Sub-impacto punchy no finalzinho (últimos 0.14s)
    hit_start = int(n * 0.45)
    sub = np.zeros(n, dtype=np.float32)
    t_hit = np.linspace(0.0, duration * 0.55, n - hit_start, endpoint=False, dtype=np.float32)
    freq = 135.0 * np.exp(-9.0 * t_hit) + 48.0
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sample_rate)
    env_sub = np.exp(-14.0 * t_hit).astype(np.float32)
    sub[hit_start:] = np.sin(phase).astype(np.float32) * env_sub * 0.42

    return np.clip(whoosh + sub, -0.95, 0.95)


def _write_stereo_wav(path: Path, mono_samples: np.ndarray, sample_rate: int = 48000) -> None:
    clipped = np.clip(mono_samples, -0.98, 0.98)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm16, pcm16]).ravel()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


def generate_intro_bundle(
    intro_text: str,
    work_dir: Path,
    config: AppConfig,
    log: Callable[[str], None] | None = None,
) -> IntroBundle | None:
    """
    Gera a narração neural gratuita (Edge-TTS) + efeito de transição whoosh/impacto
    + word timings sincronizados para a Intro Viral personalizada do vídeo.
    """
    emit = log or (lambda _m: None)
    clean_text = (intro_text or "").strip()
    if not clean_text or not config.intro_enabled:
        return None

    voice = _pick_intro_voice(config.intro_voice)
    rate = config.intro_rate or "+8%"
    tmp_mp3 = work_dir / "_intro_tts.mp3"
    out_wav = work_dir / "_intro_audio.wav"
    sample_rate = 48000

    emit(f"🎙️ Gerando intro única com voz neural ({voice}): \"{clean_text}\"")
    words = _run_async(_synthesize_edge_tts_async(clean_text, voice=voice, rate=rate, out_mp3=tmp_mp3))
    if not tmp_mp3.exists() or tmp_mp3.stat().st_size < 1000:
        raise RuntimeError("Edge-TTS não gerou áudio válido para a intro.")

    speech = _decode_mp3_to_pcm_float(tmp_mp3, sample_rate=sample_rate)
    try:
        tmp_mp3.unlink()
    except OSError:
        pass

    # Remove silêncio exagerado das pontas da fala para a intro começar com impacto imediato!
    abs_s = np.abs(speech)
    nonzero = np.where(abs_s > 0.015)[0]
    trim_start_sec = 0.0
    if len(nonzero) > 0:
        s0 = max(0, int(nonzero[0]) - int(sample_rate * 0.03))
        s1 = min(len(speech), int(nonzero[-1]) + int(sample_rate * 0.08))
        trim_start_sec = s0 / float(sample_rate)
        speech = speech[s0:s1]

    # Normaliza volume da voz da intro para ficar bem presente
    peak = float(np.max(np.abs(speech))) if len(speech) else 1.0
    if peak > 1e-4:
        speech = speech * (0.86 / peak)

    # Adiciona 0.22s de respiro + mistura o whoosh/impacto na transição pro corte
    tail_pad = np.zeros(int(sample_rate * 0.22), dtype=np.float32)
    combined = np.concatenate([speech, tail_pad])
    sfx = _synth_whoosh_impact(sample_rate=sample_rate, duration=0.28)
    mix_start = max(0, len(combined) - len(sfx))
    mix_len = min(len(sfx), len(combined) - mix_start)
    combined[mix_start : mix_start + mix_len] = np.clip(
        combined[mix_start : mix_start + mix_len] + sfx[:mix_len], -0.98, 0.98
    )

    _write_stereo_wav(out_wav, combined, sample_rate=sample_rate)
    duration = len(combined) / float(sample_rate)

    # Ajusta timestamps das palavras descontando o corte do silêncio inicial
    adjusted_words: list[WordTiming] = []
    if words:
        for w in words:
            ws = max(0.0, w.start - trim_start_sec)
            we = min(duration - 0.05, max(ws + 0.08, w.end - trim_start_sec))
            adjusted_words.append(WordTiming(word=w.word, start=ws, end=we))
    else:
        adjusted_words = interpolate_words(clean_text, 0.0, max(0.4, duration - 0.22))

    emit(f"⚡ Intro viral pronta ({duration:.2f}s) com impacto de transição!")
    return IntroBundle(
        text=clean_text,
        voice=voice,
        audio_wav_path=out_wav,
        duration=round(duration, 3),
        words=adjusted_words,
    )


def render_intro_frames(
    base_frame_9_16: np.ndarray,
    intro_bundle: IntroBundle,
    fps: float,
    config: AppConfig,
) -> list[np.ndarray]:
    """
    Gera os frames 9:16 de alto impacto da Intro:
      - Fundo real do próprio vídeo com zoom punch-in suave + leve vinheta na parte inferior
      - Legendas gigantes palavra-por-palavra posicionadas na FAIXA INFERIOR SEGURA (y ≈ 66%),
        deixando o rosto (olhos e boca) do convidado 100% visível e nunca coberto!
      - Micro-flash branco nos 3 últimos frames para transição limpa pro corte!
    """
    out_h, out_w = base_frame_9_16.shape[:2]
    total_frames = max(1, int(round(intro_bundle.duration * fps)))

    # Desfoque mais leve na metade superior (preserva expressão do rosto) + gradiente escuro embaixo
    bg_blur = cv2.GaussianBlur(base_frame_9_16, (15, 15), 0)
    bg_dark = (bg_blur.astype(np.float32) * 0.58).astype(np.uint8)
    # Gradiente escuro na metade inferior para leitura impecável da legenda gigante da intro
    grad_y = np.linspace(0.88, 0.35, out_h, dtype=np.float32).reshape(out_h, 1, 1)
    bg_dark = np.clip(bg_dark.astype(np.float32) * grad_y, 0, 255).astype(np.uint8)

    # Config temporária com fonte grande para a legenda de impacto da intro
    intro_cfg = AppConfig(**dict(config.__dict__))
    intro_cfg.caption_font_size = max(78, int(config.caption_font_size * 1.12))
    intro_cfg.caption_words_per_chunk = 3
    _chunks, overlays = build_caption_overlays(intro_bundle.words, intro_cfg)

    # Posiciona a legenda gigante no terço inferior seguro (abaixo do queixo/peito — nunca sobre olhos/boca!)
    caption_y = int(out_h * 0.65)
    frames: list[np.ndarray] = []
    ov_idx = 0
    ov_count = len(overlays)

    for i in range(total_frames):
        progress = i / float(max(1, total_frames - 1))
        t_sec = i / float(max(1.0, fps))

        # Zoom punch-in suave de 1.00x até 1.14x
        zoom = 1.0 + 0.14 * progress
        crop_w = int(round(out_w / zoom))
        crop_h = int(round(out_h / zoom))
        x0 = (out_w - crop_w) // 2
        y0 = (out_h - crop_h) // 2
        zoomed = cv2.resize(
            bg_dark[y0 : y0 + crop_h, x0 : x0 + crop_w],
            (out_w, out_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Legenda gigante palavra-por-palavra no centro
        while ov_idx < ov_count and overlays[ov_idx].end < t_sec:
            ov_idx += 1
        if ov_idx < ov_count:
            cur_ov = overlays[ov_idx]
            if cur_ov.start <= t_sec <= cur_ov.end:
                alpha_blend_into(zoomed, cur_ov.bgr, cur_ov.alpha, caption_y)

        # Micro-flash sutil de transição nos últimos 3 frames
        frames_left = total_frames - 1 - i
        if frames_left < 3:
            flash_strength = (3 - frames_left) * 0.16  # 0.16, 0.32, 0.48
            zoomed = np.clip(
                zoomed.astype(np.float32) * (1.0 - flash_strength) + 255.0 * flash_strength,
                0,
                255,
            ).astype(np.uint8)

        frames.append(zoomed)

    return frames
