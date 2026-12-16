from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import AppConfig
from src.models import CaptionChunk, WordTiming


@dataclass
class TimedOverlay:
    start: float
    end: float
    bgr: np.ndarray     # (H, W, 3) uint8
    alpha: np.ndarray   # (H, W, 1) float32 em [0..1]


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    cleaned = (hex_color or "#FFFFFF").lstrip("#")
    if len(cleaned) != 6:
        return (255, 255, 255, alpha)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16), alpha)


def _find_bold_font_path() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\impact.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\verdanab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_bold_font_path()
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def group_words_into_chunks(
    words: list[WordTiming],
    max_words: int = 3,
    max_chars: int = 20,
) -> list[CaptionChunk]:
    """Agrupa palavras em blocos curtos de alto impacto estilo TikTok/Reels."""
    if not words:
        return []
    chunks: list[CaptionChunk] = []
    buffer: list[WordTiming] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        chunks.append(CaptionChunk(words=list(buffer), start=buffer[0].start, end=buffer[-1].end))
        buffer = []

    for wt in words:
        projected_len = sum(len(w.word) for w in buffer) + len(buffer) + len(wt.word)
        if buffer and (len(buffer) >= max_words or projected_len > max_chars):
            flush()
        buffer.append(wt)
        if wt.word.endswith((".", "!", "?", ";")):
            flush()
    flush()
    return chunks


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(max(0.0, seconds) * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def export_srt(chunks: list[CaptionChunk], output_path: Path) -> Path:
    lines: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = " ".join(w.word for w in chunk.words)
        lines.append(str(idx))
        lines.append(f"{_format_srt_time(chunk.start)} --> {_format_srt_time(chunk.end)}")
        lines.append(text)
        lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _pil_rgba_to_bgr_alpha(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(img, dtype=np.uint8)
    bgr = arr[:, :, [2, 1, 0]].copy()
    alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def _render_caption_strip(
    words_text: list[str],
    active_index: int,
    config: AppConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Renderiza faixa RGBA transparente com destaque dinâmico na palavra falada."""
    canvas_w = config.video_width
    canvas_h = 260
    max_text_width = int(canvas_w * 0.88)

    base_size = config.caption_font_size
    highlight_size = int(round(base_size * 1.14))

    chosen_metrics = []
    chosen_total_w = 0
    chosen_space_w = 22
    chosen_stroke_w = 7

    for scale in (1.0, 0.9, 0.8, 0.72, 0.64):
        normal_font = _load_font(int(base_size * scale))
        active_font = _load_font(int(highlight_size * scale))
        space_w = int(22 * scale)
        stroke_w = max(5, int(8 * scale))

        probe = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(probe)

        metrics = []
        total_w = 0
        for idx, word in enumerate(words_text):
            fnt = active_font if idx == active_index else normal_font
            display = word.upper()
            bbox = pdraw.textbbox((0, 0), display, font=fnt, stroke_width=stroke_w)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            metrics.append((display, fnt, w, h, bbox[1]))
            total_w += w
        total_w += space_w * max(0, len(words_text) - 1)

        chosen_metrics = metrics
        chosen_total_w = total_w
        chosen_space_w = space_w
        chosen_stroke_w = stroke_w
        if total_w <= max_text_width:
            break

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    text_color = _hex_to_rgba(config.caption_text_color, 255)
    highlight_color = _hex_to_rgba(config.caption_highlight_color, 255)
    stroke_color = _hex_to_rgba(config.caption_stroke_color, 255)
    shadow_color = (0, 0, 0, 185)

    # Pílula escura bem sutil atrás do bloco para garantir 100% de leitura em qualquer fundo
    pad_x = 34
    max_h = max((m[3] for m in chosen_metrics), default=80)
    box_w = min(canvas_w - 48, chosen_total_w + pad_x * 2)
    box_h = min(canvas_h - 24, max_h + 44)
    bx0 = (canvas_w - box_w) // 2
    by0 = (canvas_h - box_h) // 2
    draw.rounded_rectangle(
        [(bx0, by0), (bx0 + box_w, by0 + box_h)],
        radius=26,
        fill=(10, 10, 16, 135),
    )

    x_cursor = (canvas_w - chosen_total_w) // 2
    center_y = canvas_h // 2

    for idx, (display, fnt, w, h, top_off) in enumerate(chosen_metrics):
        y_pos = int(center_y - h / 2 - top_off)
        fill = highlight_color if idx == active_index else text_color

        # Sombra projetada
        draw.text(
            (x_cursor + 5, y_pos + 6),
            display,
            font=fnt,
            fill=shadow_color,
            stroke_width=chosen_stroke_w,
            stroke_fill=shadow_color,
        )
        # Texto principal com contorno grosso
        draw.text(
            (x_cursor, y_pos),
            display,
            font=fnt,
            fill=fill,
            stroke_width=chosen_stroke_w,
            stroke_fill=stroke_color,
        )
        x_cursor += w + chosen_space_w

    return _pil_rgba_to_bgr_alpha(img)


def build_caption_overlays(
    words: list[WordTiming],
    config: AppConfig,
) -> tuple[list[CaptionChunk], list[TimedOverlay]]:
    chunks = group_words_into_chunks(words, max_words=config.caption_words_per_chunk, max_chars=21)
    overlays: list[TimedOverlay] = []

    for chunk in chunks:
        words_text = [w.word for w in chunk.words]
        for idx, wt in enumerate(chunk.words):
            seg_start = wt.start
            seg_end = chunk.words[idx + 1].start if idx + 1 < len(chunk.words) else wt.end
            if seg_end <= seg_start:
                seg_end = seg_start + 0.12
            bgr, alpha = _render_caption_strip(words_text, idx, config)
            overlays.append(TimedOverlay(start=seg_start, end=seg_end, bgr=bgr, alpha=alpha))

    return chunks, overlays


def build_top_headline_overlay(
    headline: str,
    config: AppConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Renderiza a manchete de gancho compacta no topo (sem invadir a área dos rostos)."""
    clean = (headline or "").strip().upper()
    if not clean:
        return None

    canvas_w = config.video_width
    canvas_h = 160
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    wrapped = textwrap.wrap(clean, width=28)[:2]
    font = _load_font(42 if len(wrapped) == 1 else 36)
    accent = _hex_to_rgba(config.caption_highlight_color, 255)

    line_metrics = []
    max_w = 0
    total_h = 0
    for ln in wrapped:
        bbox = draw.textbbox((0, 0), ln, font=font, stroke_width=3)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        line_metrics.append((ln, lw, lh, bbox[1]))
        max_w = max(max_w, lw)
        total_h += lh
    line_gap = 8
    total_h += line_gap * max(0, len(line_metrics) - 1)

    pad_x = 30
    pad_y = 16
    box_w = min(canvas_w - 72, max_w + pad_x * 2)
    box_h = min(canvas_h - 14, total_h + pad_y * 2)
    bx0 = (canvas_w - box_w) // 2
    by0 = (canvas_h - box_h) // 2

    draw.rounded_rectangle(
        [(bx0, by0), (bx0 + box_w, by0 + box_h)],
        radius=20,
        fill=(12, 14, 22, 215),
        outline=accent,
        width=4,
    )

    y_cursor = by0 + (box_h - total_h) // 2
    for ln, lw, lh, top_off in line_metrics:
        x_pos = (canvas_w - lw) // 2
        draw.text(
            (x_pos, y_cursor - top_off),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 255),
        )
        y_cursor += lh + line_gap

    return _pil_rgba_to_bgr_alpha(img)


def build_watermark_overlay(handle: str, config: AppConfig) -> tuple[np.ndarray, np.ndarray] | None:
    clean = (handle or "").strip()
    if not clean:
        return None
    canvas_w = config.video_width
    canvas_h = 76
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _load_font(34)
    bbox = draw.textbbox((0, 0), clean, font=font, stroke_width=3)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = (canvas_w - tw) // 2
    y = (canvas_h - th) // 2 - bbox[1]
    draw.text(
        (x, y),
        clean,
        font=font,
        fill=(255, 255, 255, 170),
        stroke_width=3,
        stroke_fill=(0, 0, 0, 165),
    )
    return _pil_rgba_to_bgr_alpha(img)


def alpha_blend_into(
    frame_bgr: np.ndarray,
    overlay_bgr: np.ndarray,
    overlay_alpha: np.ndarray,
    y_top: int,
) -> None:
    """Mistura um overlay pré-renderizado diretamente no frame BGR (in-place, ultra-rápido)."""
    fh, fw = frame_bgr.shape[:2]
    oh, ow = overlay_bgr.shape[:2]
    if y_top >= fh or y_top + oh <= 0:
        return
    src_y0 = max(0, -y_top)
    dst_y0 = max(0, y_top)
    copy_h = min(oh - src_y0, fh - dst_y0)
    copy_w = min(ow, fw)
    if copy_h <= 0 or copy_w <= 0:
        return

    roi = frame_bgr[dst_y0 : dst_y0 + copy_h, :copy_w]
    ov = overlay_bgr[src_y0 : src_y0 + copy_h, :copy_w]
    al = overlay_alpha[src_y0 : src_y0 + copy_h, :copy_w]
    blended = roi.astype(np.float32) * (1.0 - al) + ov.astype(np.float32) * al
    frame_bgr[dst_y0 : dst_y0 + copy_h, :copy_w] = blended.astype(np.uint8)
