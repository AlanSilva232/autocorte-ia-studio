from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.speaker import mouth_activity, pick_speaker_targets, voice_flags


ROOT_DIR = Path(__file__).resolve().parent.parent
YUNET_MODEL_PATH = ROOT_DIR / "assets" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass
class FaceBox:
    cx: float       # centro X normalizado (0..1)
    cy: float       # centro Y normalizado (0..1)
    fw: float       # largura normalizada
    fh: float       # altura normalizada
    score: float    # área * confiança
    activity: float = 0.0  # energia de movimento na região da boca/rosto (indicador de fala)
    mouth: tuple[float, float, float] | None = None  # x, y, largura da boca (pixels)
    talk: float = 0.0  # movimento da boca descontando movimento da cabeça (via speaker.py)


@dataclass
class FrameCropDecision:
    mode: str  # "single" | "split_dual" (NUNCA mais que 2 painéis!)
    center_x: float = 0.5
    center_y: float = 0.36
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


def _box_iou(a: FaceBox, b: FaceBox) -> float:
    ax0, ay0 = a.cx - a.fw * 0.5, a.cy - a.fh * 0.5
    ax1, ay1 = a.cx + a.fw * 0.5, a.cy + a.fh * 0.5
    bx0, by0 = b.cx - b.fw * 0.5, b.cy - b.fh * 0.5
    bx1, by1 = b.cx + b.fw * 0.5, b.cy + b.fh * 0.5

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, a.fw * a.fh + b.fw * b.fh - inter)
    return inter / union


def deduplicate_faces(faces: list[FaceBox]) -> list[FaceBox]:
    """
    Remove detecções duplicadas ou sobrepostas da MESMA pessoa (IoU, distância entre centros
    ou falso positivo vertical no torso/roupa abaixo do rosto principal).
    """
    if len(faces) <= 1:
        return list(faces)

    ordered = sorted(faces, key=lambda f: f.score, reverse=True)
    kept: list[FaceBox] = []

    for cand in ordered:
        is_dup = False
        for prev in kept:
            if _box_iou(cand, prev) >= 0.22:
                is_dup = True
                break
            dx = abs(cand.cx - prev.cx)
            dy = abs(cand.cy - prev.cy)
            max_w = max(cand.fw, prev.fw)
            max_h = max(cand.fh, prev.fh)
            # Centros muito próximos (mesma cabeça detectada duas vezes)
            if dx < max(0.14, max_w * 1.15) and dy < max(0.20, max_h * 1.15):
                is_dup = True
                break
            # Mesmo eixo horizontal (falso positivo no torso/ombro/camiseta abaixo ou acima do rosto)
            if dx < max(0.16, max_w * 1.25) and dy < max(0.42, max_h * 2.4):
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


def _measure_face_activity(
    face: FaceBox,
    cur_gray: np.ndarray,
    prev_gray: np.ndarray | None,
) -> float:
    """Mede atividade de movimento na metade inferior do rosto (boca/mandíbula) para estimar quem fala."""
    if prev_gray is None or cur_gray.shape != prev_gray.shape:
        return 0.0
    h, w = cur_gray.shape[:2]
    # Região da boca/queixo (45% a 105% da altura da caixa do rosto)
    x0 = max(0, int((face.cx - face.fw * 0.45) * w))
    x1 = min(w, int((face.cx + face.fw * 0.45) * w))
    y0 = max(0, int((face.cy - face.fh * 0.05) * h))
    y1 = min(h, int((face.cy + face.fh * 0.55) * h))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return 0.0
    diff = cv2.absdiff(cur_gray[y0:y1, x0:x1], prev_gray[y0:y1, x0:x1])
    return float(diff.mean()) / 255.0


class _FaceDetectorBackend:
    """Detector unificado compatível com OpenCV 5 (FaceDetectorYN), OpenCV 4 (Haar) e fallback offline."""

    def __init__(self, allow_download: bool = True) -> None:
        self.kind = "motion_skin"
        self._yunet: Any = None
        self._frontal: Any = None
        self._profile: Any = None

        # 1) OpenCV 5 / 4.8+: FaceDetectorYN (YuNet) — carregado via bytes em memória
        if hasattr(cv2, "FaceDetectorYN_create") or hasattr(cv2, "FaceDetectorYN"):
            model_path = ensure_yunet_model(allow_download=allow_download)
            if model_path is not None:
                creator = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
                try:
                    model_bytes = model_path.read_bytes()
                    self._yunet = creator("onnx", model_bytes, b"", (320, 320), 0.52, 0.3, 10)
                    self.kind = "yunet"
                    return
                except Exception:
                    try:
                        self._yunet = creator(str(model_path), "", (320, 320), 0.52, 0.3, 10)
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
        cur_gray: np.ndarray | None = None,
        prev_gray: np.ndarray | None = None,
    ) -> list[FaceBox]:
        """Retorna lista deduplicada de FaceBox com atividade de fala estimada."""
        h, w = bgr_small.shape[:2]
        frame_area = float(max(1, w * h))
        gray_now = cur_gray if cur_gray is not None else cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)

        raw_results: list[FaceBox] = []

        if self.kind == "yunet" and self._yunet is not None:
            try:
                self._yunet.setInputSize((w, h))
                _, faces = self._yunet.detect(bgr_small)
                if faces is not None and len(faces) > 0:
                    for row in faces:
                        x, y, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        conf = float(row[14]) if len(row) > 14 else 0.75
                        if fw <= 12 or fh <= 12 or conf < 0.50:
                            continue
                        cx = max(0.05, min(0.95, (x + fw * 0.5) / float(w)))
                        cy = max(0.06, min(0.84, (y + fh * 0.5) / float(h)))
                        nw = fw / float(w)
                        nh = fh / float(h)
                        area = (fw * fh) / frame_area
                        # Ignora mini-rostos de fundo/banners/quadros e região inferior de lower-third
                        if area < 0.0035 or nh < 0.065 or cy > 0.80:
                            continue
                        mouth = None
                        if len(row) > 14:
                            mouth = (
                                float(row[10] + row[12]) / 2.0,
                                float(row[11] + row[13]) / 2.0,
                                abs(float(row[12] - row[10])),
                            )
                        raw_results.append(FaceBox(cx=cx, cy=cy, fw=nw, fh=nh, score=area * conf, mouth=mouth))
            except Exception:
                raw_results = []

        elif self.kind == "haar" and self._frontal is not None:
            eq = cv2.equalizeHist(gray_now)
            boxes = self._frontal.detectMultiScale(
                eq,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(max(24, w // 16), max(24, h // 12)),
            )
            found = [tuple(map(int, b)) for b in boxes] if len(boxes) else []
            if not found and self._profile is not None and not self._profile.empty():
                pboxes = self._profile.detectMultiScale(
                    eq,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(max(24, w // 16), max(24, h // 12)),
                )
                if len(pboxes):
                    found.extend(tuple(map(int, b)) for b in pboxes)
            for x, y, fw, fh in found:
                cx = (x + fw * 0.5) / float(w)
                cy = (y + fh * 0.5) / float(h)
                nw = fw / float(w)
                nh = fh / float(h)
                area = (fw * fh) / frame_area
                if area < 0.004 or cy > 0.80:
                    continue
                raw_results.append(FaceBox(cx=cx, cy=cy, fw=nw, fh=nh, score=area))

        if not raw_results:
            raw_results = _detect_active_subject_fallback(bgr_small, prev_gray)

        deduped = deduplicate_faces(raw_results)
        for fb in deduped:
            fb.activity = _measure_face_activity(fb, gray_now, prev_gray)
        return deduped


def _detect_active_subject_fallback(
    bgr_small: np.ndarray,
    prev_gray: np.ndarray | None,
) -> list[FaceBox]:
    h, w = bgr_small.shape[:2]
    # Ignora rodapé (lower-third/banners) e cantos extremos (QR codes/logos)
    upper_h = max(1, int(h * 0.72))
    x_pad = int(w * 0.08)
    roi_bgr = bgr_small[:upper_h, x_pad : max(x_pad + 1, w - x_pad)]

    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    col_energy = skin_mask.astype(np.float32).mean(axis=0) / 255.0

    if prev_gray is not None:
        cur_gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        if cur_gray.shape == prev_gray.shape:
            diff = cv2.absdiff(
                cur_gray[:upper_h, x_pad : max(x_pad + 1, w - x_pad)],
                prev_gray[:upper_h, x_pad : max(x_pad + 1, w - x_pad)],
            ).astype(np.float32) / 255.0
            col_energy = col_energy * 0.65 + diff.mean(axis=0) * 1.4

    total = float(col_energy.sum())
    if total < 0.8:
        return []

    xs = np.linspace(0.08, 0.92, num=len(col_energy), dtype=np.float32)
    cx = float((col_energy * xs).sum() / total)
    return [FaceBox(cx=max(0.18, min(0.82, cx)), cy=0.36, fw=0.14, fh=0.22, score=min(0.2, total / float(w)))]


def _frame_histogram(bgr_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _relevant_faces(faces: list[FaceBox]) -> list[FaceBox]:
    """Filtra rostos realmente relevantes (pelo menos 35% da altura do rosto principal)."""
    deduped = deduplicate_faces(faces)
    if not deduped:
        return []
    max_h = max(f.fh for f in deduped)
    return [f for f in deduped if f.fh >= max(0.075, max_h * 0.45)]


def _find_strict_dual_pair(faces: list[FaceBox]) -> tuple[FaceBox, FaceBox] | None:
    """
    Regras estritas para Split-Screen (máximo 2 painéis):
      - Exige EXATAMENTE 2 pessoas relevantes no quadro (NUNCA entra com 3 ou 4 pessoas -> evita grade 4x!)
      - Os 2 rostos devem estar em lados opostos (left <= 0.44, right >= 0.56) e separados por >= 0.34
      - Nenhum deles pode ser um close-up grande (fh >= 0.31)
      - Alturas proporcionais (ratio >= 0.55)
    """
    rel = _relevant_faces(faces)
    if len(rel) != 2:
        return None

    f1, f2 = rel[0], rel[1]
    if max(f1.fh, f2.fh) >= 0.31:
        return None
    ratio = min(f1.fh, f2.fh) / max(1e-5, max(f1.fh, f2.fh))
    if ratio < 0.55:
        return None
    dist = abs(f1.cx - f2.cx)
    if dist < 0.34:
        return None

    left_f, right_f = (f1, f2) if f1.cx < f2.cx else (f2, f1)
    if left_f.cx <= 0.44 and right_f.cx >= 0.56:
        return (left_f, right_f)
    return None


def _both_participants_active(pairs: list[tuple[FaceBox, FaceBox]]) -> bool:
    """
    Verifica se AMBAS as pessoas participam da conversa neste trecho (fala alternada ou reação).
    Se apenas uma pessoa fala e a outra fica estática, prefere tela cheia no falante!
    """
    if len(pairs) < 4:
        return False

    # Combina movimento da boca sincronizado com voz (`talk`) e atividade facial (`activity`)
    left_acts = [p[0].activity + p[0].talk * 0.02 for p in pairs]
    right_acts = [p[1].activity + p[1].talk * 0.02 for p in pairs]
    sum_l = float(sum(left_acts))
    sum_r = float(sum(right_acts))
    total = sum_l + sum_r

    # Se não houve medição de movimento (ex: testes sintéticos sem movimento),
    # exige evidência explícita de participação; na dúvida, retorna False (prefere tela cheia!).
    if total < 1e-4:
        return False

    # 1) Ambas tiveram atividade significativa (a menor >= 30% da maior)
    min_s, max_s = min(sum_l, sum_r), max(sum_l, sum_r)
    if max_s > 0 and (min_s / max_s) >= 0.30:
        return True

    # 2) Ou houve alternância clara de quem liderou o movimento em diferentes amostras
    left_wins = sum(1 for la, ra in zip(left_acts, right_acts) if la > ra * 1.25 and la > 0.008)
    right_wins = sum(1 for la, ra in zip(left_acts, right_acts) if ra > la * 1.25 and ra > 0.008)
    return left_wins >= 2 and right_wins >= 2


def _pick_active_speaker(scene_faces: list[list[FaceBox]]) -> FaceBox | None:
    """
    Escolhe o rosto do falante principal em um trecho `single`.
    Usa clusters espaciais de rostos e combina atividade de boca/movimento + tamanho/centralidade.
    Na dúvida (sem atividade confiável), escolhe o rosto maior e mais central.
    """
    clusters: list[dict[str, Any]] = []
    for faces in scene_faces:
        for fb in _relevant_faces(faces):
            matched = None
            for cl in clusters:
                if abs(fb.cx - cl["cx"]) < 0.14 and abs(fb.cy - cl["cy"]) < 0.18:
                    matched = cl
                    break
            if matched is None:
                clusters.append(
                    {
                        "cx": fb.cx,
                        "cy": fb.cy,
                        "boxes": [fb],
                        "activity_sum": fb.activity,
                        "score_sum": fb.score,
                    }
                )
            else:
                matched["boxes"].append(fb)
                matched["activity_sum"] += fb.activity
                matched["score_sum"] += fb.score
                matched["cx"] = float(np.median([b.cx for b in matched["boxes"]]))
                matched["cy"] = float(np.median([b.cy for b in matched["boxes"]]))

    if not clusters:
        return None

    total_act = sum(c["activity_sum"] for c in clusters)
    best_cl = None
    best_rank = -1.0
    for cl in clusters:
        freq = len(cl["boxes"]) / float(max(1, len(scene_faces)))
        med_h = float(np.median([b.fh for b in cl["boxes"]]))
        center_bonus = 1.0 - min(0.5, abs(cl["cx"] - 0.5))
        act_share = (cl["activity_sum"] / total_act) if total_act > 0.015 else 0.0
        # Se há sinal de atividade confiável, prioriza fortemente o falante ativo;
        # senão, prioriza rosto maior, mais frequente e mais central.
        if total_act > 0.015:
            rank = act_share * 2.2 + freq * 0.7 + med_h * 1.4 + center_bonus * 0.4
        else:
            rank = freq * 1.0 + med_h * 2.4 + center_bonus * 0.8
        if rank > best_rank:
            best_rank = rank
            best_cl = cl

    assert best_cl is not None
    boxes = best_cl["boxes"]
    return FaceBox(
        cx=float(np.median([b.cx for b in boxes])),
        cy=float(np.median([b.cy for b in boxes])),
        fw=float(np.median([b.fw for b in boxes])),
        fh=float(np.median([b.fh for b in boxes])),
        score=float(np.median([b.score for b in boxes])),
        activity=float(best_cl["activity_sum"]),
    )


def _apply_temporal_hysteresis(
    flags: list[bool],
    min_run_samples: int = 7,
) -> list[bool]:
    """
    Aplica histerese temporal (~1,75s–2,0s com sample_fps=4) para evitar alternância rápida
    entre tela cheia e split-screen. Na dúvida, prefere `False` (tela cheia no falante).
    """
    n = len(flags)
    if n == 0:
        return []
    out = list(flags)

    # 1) Remove qualquer run de split_dual menor que min_run_samples (~1.75s)
    i = 0
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i
        while j < n and out[j]:
            j += 1
        if (j - i) < min_run_samples:
            for k in range(i, j):
                out[k] = False
        i = j

    # 2) Evita troca rápida split -> single (< 1s) -> split se não for longo o bastante,
    #    mas só se os vizinhos forem split consolidados.
    return out


def _smooth_dual_flags(
    scene_faces: list[list[FaceBox]],
    enable_dual_split: bool,
    min_dual_samples: int = 7,
    require_both_active: bool = True,
) -> list[bool]:
    """
    Decide amostra a amostra dentro de uma cena se usa `split_dual` ou `single`:
      - Somente quando há EXATAMENTE 2 pessoas relevantes em lados opostos (nunca 3 ou 4!)
      - Somente se o trecho dual durar pelo menos `min_dual_samples` (~1.75s)
      - Somente se AMBAS as pessoas participarem (atividade/alternância), quando `require_both_active=True`
      - Na dúvida, sempre `False` (tela cheia no falante).
    """
    n = len(scene_faces)
    if not enable_dual_split or n == 0:
        return [False] * n

    pairs_per_sample = [_find_strict_dual_pair(fs) for fs in scene_faces]
    flags = [p is not None for p in pairs_per_sample]

    # Preenche apenas 1 amostra isolada piscando entre dois duais válidos,
    # desde que não seja um close-up de 1 pessoa ou cena com 3+ pessoas.
    for i in range(1, n - 1):
        if not flags[i] and flags[i - 1] and flags[i + 1]:
            rel = _relevant_faces(scene_faces[i])
            if len(rel) <= 2 and not (rel and rel[0].fh >= 0.28):
                flags[i] = True

    # Aplica histerese mínima (~1.75s)
    flags = _apply_temporal_hysteresis(flags, min_run_samples=min_dual_samples)

    # Para cada bloco contínuo de split_dual, valida participação real das 2 pessoas
    if require_both_active:
        i = 0
        while i < n:
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < n and flags[j]:
                j += 1
            valid_pairs = [p for p in pairs_per_sample[i:j] if p is not None]
            if not _both_participants_active(valid_pairs):
                for k in range(i, j):
                    flags[k] = False
            i = j

    # Trava final: nunca split em frame com 1 pessoa grande/centralizada ou 3+ pessoas
    for i in range(n):
        if flags[i]:
            rel = _relevant_faces(scene_faces[i])
            if len(rel) >= 3:
                flags[i] = False
            elif len(rel) == 1 and (rel[0].fh >= 0.26 or 0.35 <= rel[0].cx <= 0.65):
                flags[i] = False

    return _apply_temporal_hysteresis(flags, min_run_samples=min_dual_samples)


def analyze_video_tracking(
    video_path: Path,
    sample_fps: float = 4.0,
    enable_dual_split: bool = True,
    allow_model_download: bool = True,
    log: Callable[[str], None] | None = None,
) -> list[FrameCropDecision]:
    """
    Analisa o corte e devolve 1 FrameCropDecision (com coordenadas 2D cx, cy e tamanho do rosto)
    por frame do vídeo, seguindo regras conservadoras de alta retenção:
      - Deduplicação de rostos (nunca duplica a mesma pessoa!)
      - Nunca entra em split-screen com 3 ou 4 pessoas (vai para tela cheia no falante)
      - Split-screen (máx. 2 painéis) APENAS quando há exatamente 2 pessoas em lados opostos
        E ambas participam naquele trecho, com histerese temporal >= 1.75s
      - Em tela cheia (`single`), prioriza o falante ativo (ou rosto maior/mais central)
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
        last_frame: np.ndarray | None = None  # quadro imediatamente anterior à amostra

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
                    if corr < 0.78 or mad > 22.0:
                        is_cut = True

                if is_cut:
                    scene_breaks.append(len(sampled_indices))
                    prev_gray = None

                prev_hist = hist
                prev_tiny = cur_tiny

                faces = detector.detect(small, cur_gray=cur_gray, prev_gray=prev_gray)
                if last_frame is not None and not is_cut and len(faces) > 1:
                    before = cv2.cvtColor(cv2.resize(last_frame, (small.shape[1], small.shape[0])), cv2.COLOR_BGR2GRAY)
                    for face in faces[:3]:
                        if face.mouth:
                            face.talk = mouth_activity(before, cur_gray, face.mouth, face.fh * small.shape[0])
                prev_gray = cur_gray
                sampled_indices.append(frame_idx)
                sampled_faces.append(faces)
            last_frame = frame if (frame_idx + 1) % step == 0 else None
            frame_idx += 1
    finally:
        cap.release()

    actual_total = max(total_frames, frame_idx)
    if not sampled_indices or actual_total <= 0:
        return [FrameCropDecision(mode="single", center_x=0.5, center_y=0.36)] * max(1, actual_total)

    # Boca mexendo sem voz no áudio não conta como fala
    if any(f.talk for fs in sampled_faces for f in fs):
        for voiced, fs in zip(voice_flags(video_path, [i / fps for i in sampled_indices]), sampled_faces):
            if not voiced:
                for face in fs:
                    face.talk = 0.0

    scene_breaks.append(len(sampled_indices))
    min_dual_samples = max(6, int(round(sample_fps * 1.75)))  # ~1.75s de histerese mínima

    # 1) Decide flags `split_dual` por cena com trava de 2 pessoas ativas + histerese
    global_dual_flags = [False] * len(sampled_indices)
    for s_idx in range(len(scene_breaks) - 1):
        start_i = scene_breaks[s_idx]
        end_i = scene_breaks[s_idx + 1]
        if end_i <= start_i:
            continue
        local_flags = _smooth_dual_flags(
            sampled_faces[start_i:end_i],
            enable_dual_split=enable_dual_split,
            min_dual_samples=min_dual_samples,
            require_both_active=True,
        )
        global_dual_flags[start_i:end_i] = local_flags

    # 2) Histerese global adicional: evita ficar alternando layout por menos de 1.75s entre cortes de câmera
    global_dual_flags = _apply_temporal_hysteresis(global_dual_flags, min_run_samples=min_dual_samples)

    dual_count = sum(1 for f in global_dual_flags if f)
    emit(
        f"🎥 Face Tracking 2D ({detector.kind}) analisou {len(sampled_indices)} amostras "
        f"em {len(scene_breaks) - 1} cena(s) | Split-Screen ativo em {int(round(100 * dual_count / len(sampled_indices)))}% do corte."
    )

    sample_decisions: list[FrameCropDecision] = [
        FrameCropDecision(mode="single", center_x=0.5, center_y=0.36) for _ in sampled_indices
    ]
    mode_breaks: set[int] = set(scene_breaks)

    for s_idx in range(len(scene_breaks) - 1):
        start_i = scene_breaks[s_idx]
        end_i = scene_breaks[s_idx + 1]
        if end_i <= start_i:
            continue

        local_pos = 0
        scene_len = end_i - start_i
        while local_pos < scene_len:
            is_dual_run = global_dual_flags[start_i + local_pos]
            run_end = local_pos + 1
            while run_end < scene_len and global_dual_flags[start_i + run_end] == is_dual_run:
                run_end += 1

            g_start = start_i + local_pos
            g_end = start_i + run_end
            mode_breaks.add(g_start)

            if is_dual_run:
                pairs = [
                    p
                    for fs in sampled_faces[g_start:g_end]
                    if (p := _find_strict_dual_pair(fs)) is not None
                ]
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
                        center_y=0.36,
                        left_x=max(0.10, min(0.43, med_lx)),
                        left_y=max(0.14, min(0.62, med_ly)),
                        left_h=max(0.09, min(0.32, med_lh)),
                        right_x=max(0.57, min(0.90, med_rx)),
                        right_y=max(0.14, min(0.62, med_ry)),
                        right_h=max(0.09, min(0.32, med_rh)),
                    )
                    for k in range(g_start, g_end):
                        sample_decisions[k] = dec
                    local_pos = run_end
                    continue

            # Run `single` (tela cheia no falante ativo, com corte seco via speaker.py quando troca quem fala!)
            speaker = _pick_active_speaker(sampled_faces[g_start:g_end])
            base_x = speaker.cx if speaker is not None else 0.5
            base_y = speaker.cy if speaker is not None else 0.36
            base_h = speaker.fh if speaker is not None else 0.28

            sx, sy, sh = base_x, base_y, base_h
            targets = pick_speaker_targets(sampled_faces[g_start:g_end])
            speaker_x: float | None = None
            for k in range(g_start, g_end):
                faces = _relevant_faces(sampled_faces[k])
                target = targets[k - g_start]
                if target is not None:
                    if speaker_x is None or abs(target.cx - speaker_x) > 0.1:
                        sx, sy, sh = target.cx, target.cy, target.fh
                        mode_breaks.add(k)
                    speaker_x = target.cx
                if faces:
                    best = target or min(faces, key=lambda f: abs(f.cx - sx))
                    if target is not None or abs(best.cx - sx) <= 0.18:
                        if abs(best.cx - sx) > 0.045:
                            sx = sx * 0.80 + best.cx * 0.20
                        if abs(best.cy - sy) > 0.05:
                            sy = sy * 0.84 + best.cy * 0.16
                        sh = sh * 0.86 + best.fh * 0.14
                sample_decisions[k] = FrameCropDecision(
                    mode="single",
                    center_x=max(0.14, min(0.86, sx)),
                    center_y=max(0.14, min(0.64, sy)),
                    face_h=max(0.09, min(0.55, sh)),
                )
            local_pos = run_end

    # Expande decisões das amostras para todos os frames com interpolação suave dentro do mesmo run
    per_frame: list[FrameCropDecision] = [
        FrameCropDecision(mode="single", center_x=0.5, center_y=0.36)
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
