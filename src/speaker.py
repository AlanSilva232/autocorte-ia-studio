"""Estima quem está falando pelo movimento da boca enquanto há voz no áudio."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.transcriber import get_ffmpeg_exe

MIN_TALK = 2.0        # abaixo disso o movimento é ruído
SWITCH_RATIO = 1.5    # o outro rosto precisa mexer bem mais a boca para assumir


def _crop(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray | None:
    h, w = gray.shape[:2]
    part = gray[max(0, int(y0)) : min(h, int(y1)), max(0, int(x0)) : min(w, int(x1))]
    if part.shape[0] < 3 or part.shape[1] < 3:
        return None
    return cv2.resize(part, (32, 16), interpolation=cv2.INTER_AREA).astype(np.float32)


def mouth_activity(prev_gray, gray, mouth: tuple[float, float, float], face_h: float) -> float:
    """`mouth` = (x, y, largura) em pixels. Desconta o movimento da cabeça inteira."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0
    mx, my, mw = mouth
    half_w, half_h = max(4.0, mw * 0.75), max(3.0, face_h * 0.13)
    diffs = []
    for cy in (my, my - face_h * 0.38):  # boca e região dos olhos
        box = (mx - half_w, cy - half_h, mx + half_w, cy + half_h)
        now, before = _crop(gray, *box), _crop(prev_gray, *box)
        if now is None or before is None:
            return 0.0
        diffs.append(float(np.abs((now - now.mean()) - (before - before.mean())).mean()))
    return max(0.0, diffs[0] - diffs[1])


def voice_flags(video_path: Path, times: list[float]) -> list[bool]:
    """True onde há som de fala provável. Se o áudio não puder ser lido, não filtra nada."""
    try:
        raw = subprocess.run(
            [get_ffmpeg_exe(), "-v", "error", "-i", str(video_path), "-vn", "-ac", "1",
             "-ar", "8000", "-f", "s16le", "-"],
            capture_output=True, timeout=120, check=True,
        ).stdout
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if not audio.size:
            raise ValueError("sem áudio")
    except Exception:
        return [True] * len(times)
    levels = []
    for t in times:
        chunk = audio[max(0, int((t - 0.15) * 8000)) : int((t + 0.15) * 8000)]
        levels.append(float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0)
    threshold = float(np.percentile(levels, 80)) * 0.25
    return [level > threshold for level in levels]


def pick_speaker_targets(samples: list[list], window: int = 4, hold: int = 6) -> list:
    """
    Para cada amostra de uma cena, devolve o rosto de quem fala (ou None para manter o
    comportamento normal). Só atua quando há 2+ rostos e evita trocas rápidas.
    """
    targets = []
    current_x: float | None = None
    last_switch = -hold
    for i, faces in enumerate(samples):
        if len(faces) < 2:
            targets.append(None)
            continue
        scores = []
        for face in faces[:3]:
            near = [
                min(fs, key=lambda f: abs(f.cx - face.cx))
                for fs in samples[max(0, i - window) : i + window + 1]
                if fs
            ]
            scores.append(float(np.mean([f.talk for f in near if abs(f.cx - face.cx) < 0.1] or [0.0])))
        best = int(np.argmax(scores))
        if current_x is None:
            if scores[best] >= MIN_TALK:
                current_x = faces[best].cx
                last_switch = i
        else:
            cur = min(range(len(scores)), key=lambda k: abs(faces[k].cx - current_x))
            if (
                best != cur
                and i - last_switch >= hold
                and scores[best] >= MIN_TALK
                and scores[best] > scores[cur] * SWITCH_RATIO
            ):
                cur, last_switch = best, i
            current_x = faces[cur].cx
        targets.append(
            None if current_x is None else min(faces[:3], key=lambda f: abs(f.cx - current_x))
        )
    return targets
