from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
YUNET_MODEL_PATH = ROOT_DIR / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass
class FaceBox:
    cx: float      # centro X normalizado (0..1)
    cy: float      # centro Y normalizado (0..1)
    fw: float      # largura normalizada
    fh: float      # altura normalizada
    score: float   # área * confiança


@dataclass
class FrameCropDecision:
    mode: str  # "single" | "split_dual"
    center_x: float = 0.5
    center_y: float = 0.38
    face_h: float = 0.28
    left_x: float = 0.25
    left_y: float = 0.36
    left_h: float = 0.20
    right_x: float = 0.75
    right_y: float = 0.36
    right_h: float = 0.20


def ensure_yunet_model(allow_download: bool = True) -> Path | None:
    """Garante o modelo leve YuNet (~227KB) para detecção precisa de rostos no OpenCV 5."""
    if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 50_000:
        return YUNET_MODEL_PATH
    if not allow_download:
        return None
    try:
        import requests

        YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(YUNET_MODEL_URL, timeout=12)
        if resp.ok and len(resp.content) > 50_000:
            YUNET_MODEL_PATH.write_bytes(resp.content)
            return YUNET_MODEL_PATH
    except Exception:
        pass
    return None


class _FaceDetectorBackend:
    """Detector unificado compatível com OpenCV 5 (FaceDetectorYN), OpenCV 4 (Haar) e fallback offline."""

    def __init__(self, allow_download: bool = True) -> None:
        self.kind = "motion_skin"
        self._yunet: Any = None
        self._frontal: Any = None
        self._profile: Any = None

        # 1) OpenCV 5 / 4.8+: FaceDetectorYN (YuNet) — carregado via bytes em memória
        #    para funcionar em caminhos com acento (ex: "Área de Trabalho") e threshold 0.48 p/ perfis!
        if hasattr(cv2, "FaceDetectorYN_create") or hasattr(cv2, "FaceDetectorYN"):
            model_path = ensure_yunet_model(allow_download=allow_download)
            if model_path is not None:
                creator = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
                try:
                    model_bytes = model_path.read_bytes()
                    self._yunet = creator("onnx", model_bytes, b"", (320, 320), 0.48, 0.3, 10)
                    self.kind = "yunet"
                    return
                except Exception:
                    try:
                        self._yunet = creator(str(model_path), "", (320, 320), 0.48, 0.3, 10)
                        self.kind = "yunet"
                        return
                    except Exception:
                        self._yunet = None

        # 2) OpenCV 4.x: Haar Cascade clássico
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            base = Path(cv2.data.haarcascades)
            f_xml = base / "haarcascade_frontalface_default.xml"
            p_xml = base / "haarcascade_profileface.xml"
            if f_xml.exists():
                self._frontal = cv2.CascadeClassifier(str(f_xml))
                self._profile = cv2.CascadeClassifier(str(p_xml)) if p_xml.exists() else None
                self.kind = "haar"
                return

    def detect(
        self,
        bgr_small: np.ndarray,
        prev_gray: np.ndarray | None = None,
    ) -> list[FaceBox]:
        """Retorna lista de FaceBox ordenada por relevância decrescente."""
        h, w = bgr_small.shape[:2]
        frame_area = float(max(1, w * h))

        if self.kind == "yunet" and self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(bgr_small)
                results: list[FaceBox] = []
                if faces is not None and len(faces) > 0:
                    for row in faces:
                        x, y, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        conf = float(row[14]) if len(row) > 14 else 0.75
                        if fw <= 10 or fh <= 10 or conf < 0.46:
                            continue
                        cx = max(0.05, min(0.95, (x + fw * 0.5) / float(w)))
                        cy = max(0.06, min(0.88, (y + fh * 0.5) / float(h)))
                        nw = fw / float(w)
                        nh = fh / float(h)
                        area = (fw * fh) / frame_area
                        if area < 0.0025 or nh < 0.055 or cy > 0.85:
                            continue
                        results.append(FaceBox(cx=cx, cy=cy, fw=nw, fh=nh, score=area * conf))
                results.sort(key=lambda item: item.score, reverse=True)
                if results:
                    return results
            except Exception:
                pass

        if self.kind == "haar" and self._frontal is not None:
            gray = cv2.equalizeHist(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY))
            boxes = self._frontal.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(max(24, w // 16), max(24, h // 12)),
            )
            found = [tuple(map(int, b)) for b in boxes] if len(boxes) else []
            if not found and self._profile is not None and not self._profile.empty():
                pboxes = self._profile.detectMultiScale(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(max(24, w // 16), max(24, h // 12)),
                )
                if len(pboxes):
                    found.extend(tuple(map(int, b)) for b in pboxes)
            results = []
            for x, y, fw, fh in found:
                cx = (x + fw * 0.5) / float(w)
                cy = (y + fh * 0.5) / float(h)
                nw = fw / float(w)
                nh = fh / float(h)
                area = (fw * fh) / frame_area
                if area < 0.003 or cy > 0.85:
                    continue
                results.append(FaceBox(cx=cx, cy=cy, fw=nw, fh=nh, score=area))
            results.sort(key=lambda item: item.score, reverse=True)
            if results:
                return results

        return _detect_active_subject_fallback(bgr_small, prev_gray)


def _detect_active_subject_fallback(
    bgr_small: np.ndarray,
    prev_gray: np.ndarray | None,
) -> list[FaceBox]:
    h, w = bgr_small.shape[:2]
    upper_h = max(1, int(h * 0.72))
    roi_bgr = bgr_small[:upper_h, :]

    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    col_energy = skin_mask.astype(np.float32).mean(axis=0) / 255.0

    if prev_gray is not None:
        cur_gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        if cur_gray.shape == prev_gray.shape:
            diff = cv2.absdiff(cur_gray[:upper_h, :], prev_gray[:upper_h, :]).astype(np.float32) / 255.0
            col_energy = col_energy * 0.65 + diff.mean(axis=0) * 1.4

    total = float(col_energy.sum())
    if total < 0.8:
        return []

    xs = np.linspace(0.0, 1.0, num=w, dtype=np.float32)
    cx = float((col_energy * xs).sum() / total)
    return [FaceBox(cx=max(0.15, min(0.85, cx)), cy=0.38, fw=0.14, fh=0.22, score=min(0.2, total / float(w)))]


def _frame_histogram(bgr_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _find_dual_pair(faces: list[FaceBox]) -> tuple[FaceBox, FaceBox] | None:
    """
    Retorna um par (left_face, right_face) APENAS quando o frame realmente é um plano aberto
    com 2 pessoas bem separadas em lados opostos (nunca em close-up de 1 pessoa!).
    """
    if len(faces) < 2:
        return None
    # Se o rosto principal já é um close-up grande ocupando a tela, NÃO dividir em dois!
    if faces[0].fh >= 0.34:
        return None

    f1 = faces[0]
    for cand in faces[1:4]:
        ratio = min(f1.fh, cand.fh) / max(1e-5, max(f1.fh, cand.fh))
        dist = abs(f1.cx - cand.cx)
        if ratio < 0.50 or dist < 0.32:
            continue
        left_f, right_f = (f1, cand) if f1.cx < cand.cx else (cand, f1)
        # Garante que estão realmente em lados opostos (impede cortar alguém no meio!)
        if left_f.cx <= 0.45 and right_f.cx >= 0.55:
            return (left_f, right_f)
    return None


def _is_clear_single_shot(faces: list[FaceBox]) -> bool:
    """Detecta se o frame é claramente uma câmera focada em apenas 1 pessoa."""
    if not faces:
        return False
    if _find_dual_pair(faces) is not None:
        return False
    # 1 rosto só, ou 1 rosto dominante grande / centralizado
    if len(faces) == 1:
        return True
    f0 = faces[0]
    if f0.fh >= 0.28:
        return True
    if 0.34 <= f0.cx <= 0.66 and f0.score >= faces[1].score * 2.2:
        return True
    return False


def _smooth_dual_flags(scene_faces: list[list[FaceBox]], enable_dual_split: bool) -> list[bool]:
    """
    Decide amostra a amostra dentro de uma cena se usa `split_dual` ou `single`:
    - Se a cena tem sub-trechos de 1 pessoa (ex: corte de câmera sutil no mesmo estúdio),
      volta IMEDIATAMENTE para `single` e NUNCA corta uma pessoa sozinha no meio!
    - Usa histerese curta (1 amostra) apenas para ignorar piscadas isoladas de detecção.
    """
    n = len(scene_faces)
    if not enable_dual_split or n == 0:
        return [False] * n

    raw_dual = [_find_dual_pair(fs) is not None for fs in scene_faces]
    clear_single = [_is_clear_single_shot(fs) for fs in scene_faces]

    # 1) Preenche apenas falhas isoladas de 1 amostra (ex: [True, False, True]) quando o meio
    #    NÃO é um close-up óbvio de 1 pessoa.
    flags = list(raw_dual)
    for i in range(1, n - 1):
        if not flags[i] and flags[i - 1] and flags[i + 1]:
            # Se no meio detectou rosto grande/centralizado de 1 pessoa, NÃO força split!
            if not (scene_faces[i] and scene_faces[i][0].fh >= 0.27):
                flags[i] = True

    # 2) Remove "ilhas" curtas demais de split (< 3 amostras consecutivas = < 0.75s) para evitar piscar
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        if (j - i) < 3:
            for k in range(i, j):
                flags[k] = False
        i = j

    # 3) Trava absoluta de segurança: se um frame tem close-up claro de 1 pessoa centralizada,
    #    NUNCA permite split_dual nele!
    for i in range(n):
        if flags[i] and clear_single[i]:
            fs = scene_faces[i]
            if fs and (fs[0].fh >= 0.27 or (0.36 <= fs[0].cx <= 0.64 and len(fs) == 1)):
                flags[i] = False

    return flags


def analyze_video_tracking(
    video_path: Path,
    sample_fps: float = 4.0,
    enable_dual_split: bool = True,
    allow_model_download: bool = True,
    log: Callable[[str], None] | None = None,
) -> list[FrameCropDecision]:
    """
    Analisa o corte e devolve 1 FrameCropDecision (com coordenadas 2D cx, cy e tamanho do rosto)
    por frame do vídeo, com:
      - Detecção precisa de corte de câmera (histograma HSV + diferença estrutural de pixels)
      - Split-Screen 2D APENAS nos trechos onde realmente existem 2 pessoas em lados opostos
      - Troca imediata para Single 2D quando a câmera foca em 1 pessoa (nunca corta a pessoa no meio!)
    """
    emit = log or (lambda _m: None)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo para análise: {video_path}")

    sampled_indices: list[int] = []
    sampled_faces: list[list[FaceBox]] = []
    scene_breaks: list[int] = [0]
    frame_idx = 0
    total_frames = 0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / max(1.0, sample_fps))))

        detector = _FaceDetectorBackend(allow_download=allow_model_download)
        prev_hist: np.ndarray | None = None
        prev_gray: np.ndarray | None = None
        prev_tiny: np.ndarray | None = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                fh, fw = frame.shape[:2]
                scale = 480.0 / float(max(1, fw))
                small = cv2.resize(frame, (max(1, int(fw * scale)), max(1, int(fh * scale))))
                hist = _frame_histogram(small)
                cur_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                cur_tiny = cv2.resize(cur_gray, (64, 36), interpolation=cv2.INTER_AREA)

                is_cut = False
                if prev_hist is not None and prev_tiny is not None:
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    mad = float(cv2.absdiff(cur_tiny, prev_tiny).mean())
                    # Pega tanto cortes de cenário quanto cortes entre câmeras no mesmo estúdio!
                    if corr < 0.78 or mad > 22.0:
                        is_cut = True

                if is_cut:
                    scene_breaks.append(len(sampled_indices))
                    prev_gray = None

                prev_hist = hist
                prev_tiny = cur_tiny

                faces = detector.detect(small, prev_gray=prev_gray)
                prev_gray = cur_gray
                sampled_indices.append(frame_idx)
                sampled_faces.append(faces)
            frame_idx += 1
    finally:
        cap.release()

    actual_total = max(total_frames, frame_idx)
    if not sampled_indices or actual_total <= 0:
        return [FrameCropDecision(mode="single", center_x=0.5, center_y=0.38)] * max(1, actual_total)

    scene_breaks.append(len(sampled_indices))
    emit(f"🎥 Face Tracking 2D ({detector.kind}) analisou {len(sampled_indices)} amostras em {len(scene_breaks) - 1} cena(s).")

    sample_decisions: list[FrameCropDecision] = [
        FrameCropDecision(mode="single", center_x=0.5, center_y=0.38) for _ in sampled_indices
    ]

    # Divide cada cena em sub-blocos contíguos do mesmo modo (single vs split_dual)
    mode_breaks: set[int] = set(scene_breaks)

    for s_idx in range(len(scene_breaks) - 1):
        start_i = scene_breaks[s_idx]
        end_i = scene_breaks[s_idx + 1]
        if end_i <= start_i:
            continue

        scene_slice = sampled_faces[start_i:end_i]
        dual_flags = _smooth_dual_flags(scene_slice, enable_dual_split=enable_dual_split)

        # Quebra a cena em runs homogêneos (cada run é 100% split_dual OU 100% single)
        local_pos = 0
        while local_pos < len(scene_slice):
            is_dual_run = dual_flags[local_pos]
            run_end = local_pos + 1
            while run_end < len(scene_slice) and dual_flags[run_end] == is_dual_run:
                run_end += 1

            g_start = start_i + local_pos
            g_end = start_i + run_end
            mode_breaks.add(g_start)

            if is_dual_run:
                pairs = [p for fs in scene_slice[local_pos:run_end] if (p := _find_dual_pair(fs)) is not None]
                if pairs:
                    med_lx = float(np.median([p[0].cx for p in pairs]))
                    med_ly = float(np.median([p[0].cy for p in pairs]))
                    med_lh = float(np.median([p[0].fh for p in pairs]))
                    med_rx = float(np.median([p[1].cx for p in pairs]))
                    med_ry = float(np.median([p[1].cy for p in pairs]))
                    med_rh = float(np.median([p[1].fh for p in pairs]))
                    dec = FrameCropDecision(
                        mode="split_dual",
                        center_x=0.5,
                        center_y=0.38,
                        left_x=max(0.10, min(0.45, med_lx)),
                        left_y=max(0.14, min(0.70, med_ly)),
                        left_h=max(0.08, min(0.35, med_lh)),
                        right_x=max(0.55, min(0.90, med_rx)),
                        right_y=max(0.14, min(0.70, med_ry)),
                        right_h=max(0.08, min(0.35, med_rh)),
                    )
                    for k in range(g_start, g_end):
                        sample_decisions[k] = dec
                    local_pos = run_end
                    continue

            # Run de 1 pessoa (single): ancora na mediana 2D do run com acompanhamento suave
            primary_boxes = [fs[0] for fs in scene_slice[local_pos:run_end] if fs]
            base_x = float(np.median([b.cx for b in primary_boxes])) if primary_boxes else 0.5
            base_y = float(np.median([b.cy for b in primary_boxes])) if primary_boxes else 0.38
            base_h = float(np.median([b.fh for b in primary_boxes])) if primary_boxes else 0.28

            sx, sy, sh = base_x, base_y, base_h
            for k in range(g_start, g_end):
                faces = sampled_faces[k]
                if faces:
                    best = min(faces[:3], key=lambda f: abs(f.cx - sx))
                    if abs(best.cx - sx) > 0.045:
                        sx = sx * 0.78 + best.cx * 0.22
                    if abs(best.cy - sy) > 0.05:
                        sy = sy * 0.82 + best.cy * 0.18
                    sh = sh * 0.85 + best.fh * 0.15
                sample_decisions[k] = FrameCropDecision(
                    mode="single",
                    center_x=max(0.12, min(0.88, sx)),
                    center_y=max(0.15, min(0.72, sy)),
                    face_h=max(0.08, min(0.55, sh)),
                )
            local_pos = run_end

    # Expande decisões das amostras para todos os frames com interpolação suave dentro do mesmo run
    per_frame: list[FrameCropDecision] = [
        FrameCropDecision(mode="single", center_x=0.5, center_y=0.38)
    ] * actual_total

    for i, f_start in enumerate(sampled_indices):
        f_end = sampled_indices[i + 1] if i + 1 < len(sampled_indices) else actual_total
        d0 = sample_decisions[i]
        d1 = sample_decisions[i + 1] if (i + 1 < len(sampled_indices) and (i + 1) not in mode_breaks) else d0
        span = max(1, f_end - f_start)
        for f in range(f_start, min(actual_total, f_end)):
            if d0.mode != d1.mode or d0.mode == "split_dual":
                per_frame[f] = d0
            else:
                t = (f - f_start) / float(span)
                per_frame[f] = FrameCropDecision(
                    mode="single",
                    center_x=d0.center_x * (1.0 - t) + d1.center_x * t,
                    center_y=d0.center_y * (1.0 - t) + d1.center_y * t,
                    face_h=d0.face_h * (1.0 - t) + d1.face_h * t,
                )

    return per_frame
