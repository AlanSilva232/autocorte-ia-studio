"""Ajusta início e fim do corte usando o tempo de cada palavra."""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from src.models import TranscriptSegment, WordTiming
from src.transcriber import interpolate_words

MIN_PAUSE = 0.5
END_PUNCTUATION = re.compile(r"[.!?…][\"'”’)]*$")


def _norm(word: str) -> str:
    text = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in text if c.isalnum())


def _words(segments: list[TranscriptSegment]) -> list[WordTiming]:
    words: list[WordTiming] = []
    for seg in segments:
        words.extend(seg.words or interpolate_words(seg.text, seg.start, seg.end))
    return sorted((w for w in words if _norm(w.word)), key=lambda w: w.start)


def find_quote_start(segments: list[TranscriptSegment], quote: str, hint: float) -> float | None:
    """Segundo em que começa a frase citada pela IA; None se não houver correspondência confiável."""
    target = [t for t in (_norm(w) for w in (quote or "").split()) if t]
    words = _words(segments)
    size = len(target)
    if size < 4 or len(words) < size:
        return None
    tokens = [_norm(w.word) for w in words]
    best: tuple[float, float, float] | None = None
    for i in range(len(words) - size + 1):
        # só vale se o corte começar numa das duas primeiras palavras da citação
        if tokens[i] not in target[:2]:
            continue
        score = SequenceMatcher(None, target, tokens[i : i + size], autojunk=False).ratio()
        candidate = (score, -abs(words[i].start - hint), words[i].start)
        if score >= 0.7 and (best is None or candidate > best):
            best = candidate
    return best[2] if best else None


def find_sentence_end(
    segments: list[TranscriptSegment], wanted: float, earliest: float, latest: float
) -> float | None:
    """Fim de frase (pontuação) ou pausa na fala mais próximo de `wanted`, dentro dos limites."""
    words = _words(segments)
    punctuated: list[float] = []
    pauses: list[float] = []
    for i, word in enumerate(words):
        following = words[i + 1].start if i + 1 < len(words) else None
        end = word.end if following is None else min(word.end, following)
        if not earliest <= end <= latest:
            continue
        if END_PUNCTUATION.search(word.word.strip()):
            punctuated.append(end)
        elif following is None or following - word.end >= MIN_PAUSE:
            pauses.append(end)
    options = punctuated or pauses
    return min(options, key=lambda t: abs(t - wanted)) if options else None
