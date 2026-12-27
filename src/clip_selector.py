from __future__ import annotations

import json
import re
from typing import Any, Callable

import requests

from pydantic import BaseModel, Field

from src.clip_bounds import find_quote_start, find_sentence_end
from src.config import AppConfig
from src.history import intervals_overlap
from src.models import SourceVideo, TranscriptSegment, ViralClipPlan
from src.profiles import ChannelProfile
from src.transcriber import split_transcript_for_llm


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Modelos Gemini validados na API atual (ordenados por estabilidade/disponibilidade)
VALID_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
)

# Modelos descontinuados/indisponíveis para novas chaves (pulados sem desperdiçar requisição)
DEPRECATED_GEMINI_MODELS = {
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
}


def _sanitize_error(exc: Exception | str, secrets: tuple[str, ...] = ()) -> str:
    msg = str(exc).replace("\n", " ").strip()
    for sec in secrets:
        if sec and len(sec) >= 6:
            msg = msg.replace(sec, "***")
    msg = re.sub(r"AIza[0-9A-Za-z\-_]{10,}", "***", msg)
    msg = re.sub(r"gsk_[0-9A-Za-z\-_]{10,}", "***", msg)
    msg = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9\-_.]+", r"\1***", msg)
    msg = re.sub(r"(?i)(key=)[A-Za-z0-9\-_.]+", r"\1***", msg)
    return msg[:220]


class _ClipItemSchema(BaseModel):
    start_sec: float = Field(description="Numero exato em SEGUNDOS copiado do colchete [1245s] da transcricao")
    end_sec: float = Field(description="Numero exato em SEGUNDOS do final de uma frase completa (prefira 40..60s; ate 88s so se sustentar)")
    opening_quote: str = Field(description="Primeiras 5 a 10 palavras EXATAS faladas no inicio do corte, copiadas da transcricao")
    viral_score: int = Field(description="Nota de potencial viral entre 60 e 99")
    reason: str = Field(description="Motivo curto explicando por que este trecho viraliza e onde entrega a promessa")
    intro_hook: str = Field(description="Frase falada unica de 6 a 12 palavras para narrar antes do corte, prometendo algo respondido logo no inicio")
    hook_headline: str = Field(description="Manchete curta em caixa alta de 3 a 7 palavras para o topo do video")
    title: str = Field(description="Titulo chamativo em portugues do Brasil ate 85 caracteres")
    description: str = Field(description="Descricao curta com chamada para comentarios e creditos")
    hashtags: list[str] = Field(description="Lista de 5 a 8 hashtags relevantes com #")


class _ClipSelectionSchema(BaseModel):
    clips: list[_ClipItemSchema]


def _parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value or "").strip().strip("[]")
    if not raw:
        return 0.0
    if re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return float(raw)
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
    except ValueError:
        pass
    return 0.0


def _repair_common_json_issues(raw: str) -> str:
    """Corrige erros comuns de LLMs em JSON (ex: start_sec: 12:34 sem aspas, vírgulas sobrando)."""
    fixed = raw
    # Ex: "start_sec": 12:34 ou "end_sec": 01:12:34 -> coloca aspas no timestamp
    fixed = re.sub(
        r'("(?:start_sec|end_sec)"\s*:\s*)(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)',
        r'\1"\2"',
        fixed,
    )
    # Remove vírgulas sobrando antes de } ou ]
    fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
    return fixed


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    candidates = [cleaned, _repair_common_json_issues(cleaned)]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        sliced = cleaned[start : end + 1]
        candidates.append(sliced)
        candidates.append(_repair_common_json_issues(sliced))

    last_err: Exception | None = None
    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
            if isinstance(data, list):
                return {"clips": data}
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
    raise ValueError(f"A IA não retornou um JSON válido de cortes ({last_err}).")


def _build_clip_selection_prompt(
    source_video: SourceVideo,
    profile: ChannelProfile,
    transcript_text: str,
    num_clips: int,
    min_sec: int,
    max_sec: int,
    used_intervals: list[tuple[float, float]] | None = None,
) -> str:
    avoid_note = ""
    if used_intervals:
        ranges = ", ".join(f"{int(s)}s-{int(e)}s" for s, e in used_intervals[:20])
        avoid_note = f"\n- EVITE sobrepor os intervalos já cortados antes: {ranges}."

    default_tags = " ".join(profile.default_hashtags[:6])
    return f"""Você é um editor viral especialista em TikTok, YouTube Shorts e Reels no Brasil.
Sua missão é analisar a transcrição abaixo e selecionar exatamente os {num_clips} MELHORES trechos virais do vídeo.

INFORMAÇÕES DO VÍDEO ORIGINAL:
- Título: {source_video.title}
- Canal original: {source_video.channel or 'Desconhecido'}
- Duração total: {int(source_video.duration)} segundos

NICHO DO NOSSO CANAL DE CORTES:
- Canal/Nicho: {profile.name} ({profile.niche_description})
- Critério editorial: {profile.clip_criteria}

REGRAS OBRIGATÓRIAS DOS CORTES (RITMO E RETENÇÃO MÁXIMA):
1. Cada linha da transcrição começa com o tempo EXATO EM SEGUNDOS entre colchetes, por exemplo `[1245s]`. COPIE o número em segundos diretamente para `start_sec` e `end_sec` (NUNCA invente segundos nem use MM:SS!).
2. DURAÇÃO E RITMO: PRIORIZE cortes enxutos de **40 a 60 segundos** quando o assunto se fechar com força; use **62 a {max_sec} segundos** SOMENTE se a história/argumento realmente sustentar sem enrolação! Limite permitido: {min_sec}s a {max_sec}s.
3. PROIBIDO escolher vinhetas de abertura, avisos legais ("declarações feitas pelos entrevistados..."), propagandas/patrocinadores, recados de "inscreva-se" ou encerramento do podcast!
4. ENTREGA RÁPIDA (SEM ENROLAÇÃO):
   - Comece DIRETO no conflito, revelação ou frase forte — ZERO aquecimento ou rodeio.
   - PENALIZE e EVITE trechos com longas estatísticas, números de inscritos, dados frios ou contexto demorado entre o gancho e a resposta.
   - A promessa feita no `title` e na `intro_hook` DEVE ser respondida claramente DENTRO do corte — idealmente já na PRIMEIRA METADE!
5. FECHAMENTO EM FRASE COMPLETA:
   - `start_sec` DEVE iniciar no começo de uma frase completa.
   - `end_sec` DEVE terminar EXATAMENTE no ponto final de uma frase completa e conclusiva — NUNCA corte no meio de uma frase ou após vírgula/conector!
6. `opening_quote`: copie LITERALMENTE as 5 a 10 primeiras palavras faladas no instante `start_sec` da transcrição.
7. Os cortes escolhidos NÃO podem se sobrepor entre si.{avoid_note}
8. `intro_hook`: uma FRASE FALADA DE ABERTURA ÚNICA (6 a 12 palavras, ~2 segundos) para ser narrada ANTES do corte começar, prometendo EXATAMENTE o que é entregue no trecho! Fale em português natural do Brasil (ex: "Olha o que ele falou sobre trabalhar em navios!", "Escuta o verdadeiro motivo dele morar fora do Brasil!"). NUNCA use frases genéricas ("Assista até o final", "Confira esse corte").
9. `hook_headline`: manchete ULTRA CURTA em CAIXA ALTA (3 a 7 palavras, máx. 40 caracteres) para o topo do vídeo 9:16.
10. `title`: título irresistível em português do Brasil (máx. 85 caracteres) para YouTube Shorts / TikTok.
11. `description`: descrição curta (2 a 3 linhas) + pergunta para comentários + crédito discreto ao canal original "{source_video.channel}".
12. `hashtags`: lista de 5 a 8 hashtags relevantes em português (pode incluir algumas de: {default_tags}).
13. `viral_score`: nota inteira de 60 a 99 estimando o potencial de retenção real (dê notas menores se houver enrolação).

RESPONDA APENAS COM JSON PURO NO FORMATO EXATO ABAIXO (sem markdown, sem comentários fora do JSON):
{{
  "clips": [
    {{
      "start_sec": 1245.0,
      "end_sec": 1297.0,
      "opening_quote": "quando eu entrei naquele navio pela primeira vez",
      "viral_score": 92,
      "reason": "Começa direto no conflito e entrega o motivo principal nos primeiros 20 segundos sem enrolação.",
      "intro_hook": "Olha o que ele revelou sobre trabalhar em navios!",
      "hook_headline": "A VERDADE SOBRE TRABALHAR EM NAVIOS",
      "title": "A revelação que deixou o estúdio inteiro em silêncio",
      "description": "Você concordaria com essa visão? Comente abaixo o que achou!\\n\\nCréditos: {source_video.channel or 'Canal Original'}",
      "hashtags": ["#cortes", "#podcast", "#viral", "#shorts", "#tiktok"]
    }}
  ]
}}

TRANSCRIÇÃO COM TIMESTAMPS:
{transcript_text}
"""


def _call_gemini(prompt: str, config: AppConfig, log: Callable[[str], None] | None = None) -> str:
    from google import genai
    from google.genai import types

    emit = log or (lambda _m: None)
    secrets = (config.gemini_api_key, config.groq_api_key)
    client = genai.Client(
        api_key=config.gemini_api_key,
        http_options=types.HttpOptions(timeout=35000),
    )

    models_to_try: list[str] = []
    preferred = (config.gemini_model or "").strip()
    if preferred:
        if preferred in DEPRECATED_GEMINI_MODELS:
            emit(f"ℹ️ Modelo configurado '{preferred}' está descontinuado na API — pulando para lista ativa.")
        else:
            models_to_try.append(preferred)
    for m in VALID_GEMINI_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)

    errors: list[str] = []
    for model_name in models_to_try:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    response_mime_type="application/json",
                    response_schema=_ClipSelectionSchema,
                ),
            )
            txt = (resp.text or "").strip()
            if txt:
                if errors:
                    emit(f"ℹ️ Modelos anteriores falharam ({' | '.join(errors)}); failover concluído.")
                emit(f"✅ Momentos virais selecionados via Gemini ({model_name})!")
                return txt
            errors.append(f"{model_name}: resposta vazia")
        except Exception as exc:
            short_err = _sanitize_error(exc, secrets=secrets)
            errors.append(f"{model_name}: {short_err}")
            emit(f"⚠️ Gemini ({model_name}) falhou: {short_err}")
            continue
    raise RuntimeError("Todos os modelos Gemini falharam: " + " | ".join(errors[:4]))


def _call_groq(prompt: str, config: AppConfig, log: Callable[[str], None] | None = None) -> str:
    emit = log or (lambda _m: None)
    model_name = config.groq_model or "llama-3.3-70b-versatile"
    resp = requests.post(
        GROQ_CHAT_URL,
        headers={
            "Authorization": f"Bearer {config.groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model_name,
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "Você é um editor especialista em cortes virais de TikTok e Shorts. Responda apenas JSON válido.",
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()
    emit(f"✅ Momentos virais selecionados via Groq ({model_name})!")
    return str(data["choices"][0]["message"]["content"]).strip()


DISCLAIMER_PATTERNS = (
    "declarações feitas pelos entrevistados",
    "declaracoes feitas pelos entrevistados",
    "exclusiva responsabilidade deles",
    "não refletem necessariamente a posição",
    "nao refletem necessariamente a posicao",
    "assista também",
    "inscreva-se no canal",
    "ative o sininho",
    "cupom de desconto",
    "link na descrição",
    "patrocinador oficial",
)


def _normalize_search_tokens(text: str) -> list[str]:
    import unicodedata

    norm = unicodedata.normalize("NFKD", (text or "").lower())
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return [tok for tok in re.findall(r"[a-z0-9]+", norm) if len(tok) >= 3]


def _text_in_interval(segments: list[TranscriptSegment], start_sec: float, end_sec: float) -> str:
    return " ".join(
        seg.text for seg in segments if seg.end >= start_sec and seg.start <= end_sec
    ).lower()


def _is_disclaimer_or_outro(segments: list[TranscriptSegment], start_sec: float, end_sec: float, total_dur: float) -> bool:
    if total_dur >= 420.0:
        if start_sec < 30.0 or end_sec > total_dur - 45.0:
            return True
    txt = _text_in_interval(segments, start_sec, end_sec)
    if len(txt.strip()) < 40:
        return True
    for pat in DISCLAIMER_PATTERNS:
        if pat in txt:
            return True
    return False


def _anchor_start_by_quote(
    raw_start: float,
    opening_quote: str,
    segments: list[TranscriptSegment],
    total_dur: float,
) -> float:
    """
    Se a IA informar `opening_quote`, verifica se essa fala realmente ocorre perto de `raw_start`.
    Caso o número de segundos tenha vindo errado (ou fora dos limites), localiza na transcrição
    real o timestamp EXATO onde a frase foi falada!
    """
    q_tokens = _normalize_search_tokens(opening_quote)
    if len(q_tokens) < 2 or not segments:
        return raw_start

    q_set = set(q_tokens[:8])

    # Verifica se já bate próximo de raw_start (+/- 20s)
    if 0.0 <= raw_start <= max(0.0, total_dur - 45.0):
        nearby_txt = _text_in_interval(segments, max(0.0, raw_start - 15.0), raw_start + 20.0)
        nearby_tokens = set(_normalize_search_tokens(nearby_txt))
        if len(q_set & nearby_tokens) >= max(2, int(len(q_set) * 0.5)):
            return raw_start

    # Procura melhor janela de 2 segmentos consecutivos na transcrição inteira
    best_score = 0.0
    best_sec = raw_start
    min_safe = 40.0 if total_dur >= 360.0 else 0.0
    max_safe = (total_dur - 120.0) if total_dur >= 420.0 else total_dur

    for i in range(len(segments)):
        seg = segments[i]
        if seg.start < min_safe or seg.start > max_safe:
            continue
        window_txt = seg.text
        if i + 1 < len(segments) and (segments[i + 1].start - seg.end) <= 10.0:
            window_txt += " " + segments[i + 1].text
        w_tokens = set(_normalize_search_tokens(window_txt))
        hits = len(q_set & w_tokens)
        score = hits / float(len(q_set))
        if score > best_score:
            best_score = score
            best_sec = seg.start

    if best_score >= 0.5:
        return best_sec
    return raw_start


_INCOMPLETE_TRAILING_WORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "para", "pra", "pro", "por", "com", "sem", "sob", "sobre",
    "e", "ou", "mas", "porém", "porem", "nem", "que", "porque", "pois",
    "então", "entao", "quando", "onde", "como", "se", "caso", "embora",
    "eu", "ele", "ela", "nós", "nos", "você", "voce", "eles", "elas",
    "não", "nao", "é", "era", "foi", "vai", "vão", "vao", "tá", "ta",
    "meu", "minha", "seu", "sua", "esse", "essa", "isso", "isto", "aquele",
}


def is_complete_sentence_end(text: str, next_gap_sec: float = 0.0) -> bool:
    """Verifica se um texto/segmento encerra uma frase completa (nunca vírgula ou conector aberto)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    # Nunca termina frase após vírgula, ponto-e-vírgula, dois-pontos ou travessão
    if cleaned.endswith((",", ";", ":", "-", "—")):
        return False
    # Pontuação forte de encerramento
    if cleaned.endswith((".", "!", "?", "...")):
        return True
    # Em legendas automáticas sem pontuação, aceita pausa natural clara (>= 0.45s)
    # desde que a última palavra não seja artigo/preposição/conector aberto
    if next_gap_sec >= 0.45:
        tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9]+", cleaned.lower())
        if tokens and tokens[-1] not in _INCOMPLETE_TRAILING_WORDS:
            return True
    return False


def _collect_all_words(segments: list[TranscriptSegment]) -> list[Any]:
    from src.models import WordTiming
    from src.transcriber import interpolate_words

    words: list[WordTiming] = []
    for seg in segments:
        if seg.words:
            words.extend(seg.words)
        else:
            words.extend(interpolate_words(seg.text, seg.start, seg.end))
    return sorted(words, key=lambda w: w.start)


def find_complete_sentence_end_in_words(
    words: list[Any],
    target_end: float,
    min_end: float,
    max_end: float,
) -> float | None:
    """
    Procura fronteiras de frase completa nos `WordTiming` dentro de `[min_end, max_end]`
    e devolve o timestamp mais natural (estendendo até o fim da frase atual ou recuando
    para o fim da frase anterior, o que ficar mais próximo).
    """
    if not words:
        return None

    candidates: list[tuple[float, int]] = []  # (end_time, priority: 2=strong punct, 1=pause)
    n = len(words)
    for i, wt in enumerate(words):
        if wt.end < min_end or wt.end > max_end:
            continue
        gap = (words[i + 1].start - wt.end) if (i + 1 < n) else 1.0
        txt = (wt.word or "").strip()
        if txt.endswith((".", "!", "?", "...")):
            candidates.append((wt.end, 2))
        elif is_complete_sentence_end(txt, next_gap_sec=gap):
            candidates.append((wt.end, 1))

    if not candidates:
        return None

    # Prioriza fronteira forte (. ! ?) dentro de 8s do alvo; depois compara distância de estender vs recuar
    strong = [t for t, prio in candidates if prio == 2]
    pool = strong if strong else [t for t, _ in candidates]
    # Leve preferência por estender até fechar a frase em andamento (se dentro de +6s) vs cortar antes
    best_t = min(pool, key=lambda t: (abs(t - target_end) - (1.2 if 0.0 <= (t - target_end) <= 6.0 else 0.0)))
    return best_t


def _snap_to_segment_boundaries(
    start_sec: float,
    end_sec: float,
    segments: list[TranscriptSegment],
    min_sec: int,
    max_sec: int,
    video_duration: float,
) -> tuple[float, float]:
    """
    Encaixa início e fim em FRONTEIRAS DE FRASE COMPLETA (usando palavras + pausas + pontuação):
      - Nunca termina no meio de frase (ex: vírgula ou conector aberto).
      - Se o fim cair no meio de uma frase, estende até o fim dela (respeitando o teto)
        ou recua para o fim da frase anterior, escolhendo o fechamento mais natural.
    """
    if not segments:
        s = max(0.0, start_sec)
        e = min(video_duration or (s + max_sec), max(s + min_sec, end_sec))
        return round(s, 2), round(e, 2)

    max_possible = video_duration if video_duration > 0 else (segments[-1].end + 1.0)
    safe_floor = 40.0 if max_possible >= 360.0 else 0.0
    safe_ceil = (max_possible - 90.0) if max_possible >= 420.0 else max_possible

    all_words = _collect_all_words(segments)

    # 1) Encaixa início no começo de frase completa mais próximo (logo após .!? ou pausa >= 0.4s)
    best_start = start_sec
    start_candidates: list[float] = []
    for i, wt in enumerate(all_words):
        if abs(wt.start - start_sec) > 6.0:
            continue
        if i == 0:
            start_candidates.append(wt.start)
        else:
            prev = all_words[i - 1]
            gap = wt.start - prev.end
            if is_complete_sentence_end(prev.word, next_gap_sec=gap):
                start_candidates.append(wt.start)

    if start_candidates:
        best_start = min(start_candidates, key=lambda t: abs(t - start_sec))
    else:
        min_dist = 5.5
        for seg in segments:
            dist = abs(seg.start - start_sec)
            if dist < min_dist:
                min_dist = dist
                best_start = seg.start

    best_start = max(safe_floor, min(best_start, max(safe_floor, safe_ceil - min_sec)))

    # 2) Encaixa fim EXATAMENTE em fronteira de frase completa (estendendo até o teto ou recuando)
    target_end = max(best_start + min_sec, min(best_start + max_sec, end_sec))
    min_allowed_end = max(best_start + max(25, min_sec - 4), best_start + 25.0)
    max_allowed_end = min(safe_ceil, best_start + max_sec + 6.0)

    sentence_end = find_complete_sentence_end_in_words(
        words=all_words,
        target_end=target_end,
        min_end=min_allowed_end,
        max_end=max_allowed_end,
    )

    if sentence_end is not None:
        best_end = sentence_end
    else:
        # Fallback por segmento com pausa natural
        best_end = target_end
        min_end_dist = 7.0
        for idx, seg in enumerate(segments):
            dur = seg.end - best_start
            if (min_sec - 4) <= dur <= (max_sec + 6):
                gap = (segments[idx + 1].start - seg.end) if (idx + 1 < len(segments)) else 1.0
                bonus = 2.0 if is_complete_sentence_end(seg.text, next_gap_sec=gap) else 0.0
                dist = abs(seg.end - target_end) - bonus
                if dist < min_end_dist:
                    min_end_dist = dist
                    best_end = seg.end

    best_end = min(safe_ceil, max(min_allowed_end, min(max_allowed_end, best_end)))
    # Respiro limpo nas pontas sem invadir a frase seguinte
    best_start = max(0.0, best_start - 0.15)
    best_end = min(max_possible, best_end + 0.22)
    return round(best_start, 2), round(best_end, 2)


def validate_clip_words_ending(
    words: list[Any],
    clip_duration: float,
    min_keep_sec: float = 28.0,
) -> tuple[list[Any], float | None]:
    """
    Validação pós-seleção antes de renderizar:
    Se a última frase do corte ainda estiver incompleta (ex: terminando em vírgula ou conector
    aberto como 'eu não é ingratidão,'), recua automaticamente para o fim da última frase
    completa e retorna `(words_filtradas, trim_end_sec)`.
    """
    if not words or len(words) < 6:
        return words, None

    last_word = words[-1]
    last_txt = (last_word.word or "").strip()
    # Já termina em pontuação forte? Então o fechamento está limpo!
    if last_txt.endswith((".", "!", "?", "...")):
        return words, None

    # Verifica se está claramente incompleto (vírgula, conector aberto ou corte abrupto no último 0.15s)
    last_clean_tok = re.sub(r"[^a-zA-ZÀ-ÿ0-9]+", "", last_txt).lower()
    clearly_incomplete = (
        last_txt.endswith((",", ";", ":", "-", "—"))
        or last_clean_tok in _INCOMPLETE_TRAILING_WORDS
        or (clip_duration - last_word.end) < 0.12
    )
    if not clearly_incomplete:
        return words, None

    # Procura nos últimos ~14s o último fechamento completo de frase
    search_floor = max(min_keep_sec, clip_duration - 14.0)
    cut_t = find_complete_sentence_end_in_words(
        words=words[:-1],
        target_end=clip_duration - 0.5,
        min_end=search_floor,
        max_end=clip_duration - 0.15,
    )
    if cut_t is None or cut_t < min_keep_sec:
        return words, None

    trimmed_words = [w for w in words if w.start < cut_t + 0.05]
    if not trimmed_words:
        return words, None
    trim_end = min(clip_duration, round(cut_t + 0.22, 2))
    return trimmed_words, trim_end


def _compute_pacing_adjustment(
    segments: list[TranscriptSegment],
    start_sec: float,
    end_sec: float,
    intro_hook: str,
    title: str,
) -> int:
    """
    Ajusta o score editorial do corte premiando ritmo ágil (40–60s) e entrega rápida,
    e penalizando enrolação com excesso de estatísticas/números antes da entrega.
    """
    dur = max(1.0, end_sec - start_sec)
    adj = 0

    # Prioriza 40–60s quando o assunto se sustenta com ritmo rápido
    if 40.0 <= dur <= 62.0:
        adj += 4
    elif dur > 78.0:
        adj -= 2

    # Verifica densidade de números/estatísticas na primeira metade do corte
    mid_sec = start_sec + dur * 0.52
    first_half = _text_in_interval(segments, start_sec, mid_sec)
    num_hits = len(re.findall(r"\b(?:\d+|milh(?:ão|ao|ões|oes)|mil|por cento|%|inscritos|visualiza(?:ções|coes)|seguidores)\b", first_half))
    if num_hits >= 5:
        adj -= 10
    elif num_hits >= 3:
        adj -= 5

    # Verifica se a promessa da intro/título já aparece respondida na primeira metade
    promise_tokens = set(_normalize_search_tokens(f"{intro_hook} {title}"))
    first_tokens = set(_normalize_search_tokens(first_half))
    if promise_tokens and len(promise_tokens & first_tokens) >= 1:
        adj += 3
    elif promise_tokens:
        adj -= 4

    return adj


def _heuristic_fallback_clips(
    source_video: SourceVideo,
    profile: ChannelProfile,
    segments: list[TranscriptSegment],
    num_clips: int,
    min_sec: int,
    max_sec: int,
    used_intervals: list[tuple[float, float]],
) -> list[ViralClipPlan]:
    """Fallback caso nenhuma chave LLM esteja configurada: escolhe janelas ricas em fala."""
    total_dur = source_video.duration or (segments[-1].end if segments else 300.0)
    target_len = min(max_sec, max(min_sec + 8, 72))
    plans: list[ViralClipPlan] = []
    chosen = list(used_intervals)

    # Pula os primeiros 20s (vinheta/intro) e divide o vídeo em janelas candidatas
    cursor = min(25.0, max(0.0, total_dur * 0.08))
    step = max(target_len + 15.0, (total_dur - cursor - target_len) / max(1, num_clips + 1))

    for i in range(num_clips * 3):
        if len(plans) >= num_clips:
            break
        s = cursor + i * step
        e = s + target_len
        if e > total_dur - 5:
            break
        s, e = _snap_to_segment_boundaries(s, e, segments, min_sec, max_sec, total_dur)
        if intervals_overlap(s, e, chosen):
            continue
        chosen.append((s, e))
        plans.append(
            ViralClipPlan(
                start_sec=s,
                end_sec=e,
                viral_score=78,
                reason="Trecho contínuo selecionado automaticamente pela densidade de fala.",
                intro_hook=f"Olha o que ele falou nesse momento sobre {source_video.title[:38].strip()}!",
                hook_headline=source_video.title[:38].upper(),
                title=f"{source_video.title[:70]} — Parte {len(plans) + 1}",
                description=(
                    f"Confira esse corte imperdível!\n\n"
                    f"Créditos: {source_video.channel or 'Canal Original'}"
                ),
                hashtags=list(profile.default_hashtags[:6]),
            )
        )
    return plans


MAX_BLOCKS = 6


def _score_of(item: Any) -> int:
    try:
        return int(float(item.get("viral_score") or 85))
    except (AttributeError, TypeError, ValueError):
        return 85


def select_viral_clips(
    source_video: SourceVideo,
    profile: ChannelProfile,
    segments: list[TranscriptSegment],
    config: AppConfig,
    num_clips: int = 1,
    used_intervals: list[tuple[float, float]] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[ViralClipPlan]:
    """Usa IA (Gemini com failover automático para Groq) lendo o vídeo em blocos para escolher os melhores cortes."""
    emit = log or (lambda _m: None)
    secrets = (config.gemini_api_key, config.groq_api_key)
    min_sec = int(profile.clip_min_seconds or config.clip_min_seconds or 40)
    max_sec = int(profile.clip_max_seconds or config.clip_max_seconds or 88)
    used = list(used_intervals or [])
    request_count = max(1, min(8, int(num_clips)))

    blocks = split_transcript_for_llm(segments, video_duration=source_video.duration)
    if len(blocks) > MAX_BLOCKS:
        emit(f"⚠️ Vídeo muito longo: analisando {MAX_BLOCKS} de {len(blocks)} blocos.")
        blocks = [blocks[round(i * (len(blocks) - 1) / (MAX_BLOCKS - 1))] for i in range(MAX_BLOCKS)]
    prompts = [
        _build_clip_selection_prompt(
            source_video=source_video,
            profile=profile,
            transcript_text=block,
            num_clips=max(request_count, min(request_count + 2, 5)),
            min_sec=min_sec,
            max_sec=max_sec,
            used_intervals=used,
        )
        for block in blocks
    ]

    providers: list[str] = []
    pref = (config.llm_provider or "auto").lower()
    if pref == "groq":
        providers = ["groq", "gemini"]
    elif pref == "gemini":
        providers = ["gemini", "groq"]
    else:
        providers = ["gemini", "groq"]

    errors: list[str] = []

    def ask(prompt: str) -> str:
        for prov in providers:
            if prov == "gemini" and config.gemini_api_key:
                try:
                    emit("🧠 Analisando transcrição com Gemini para encontrar momentos virais...")
                    return _call_gemini(prompt, config, log=emit)
                except Exception as exc:
                    safe_err = _sanitize_error(exc, secrets=secrets)
                    errors.append(f"Gemini: {safe_err}")
                    emit(f"⚠️ Gemini indisponível ({safe_err}), tentando próximo provedor...")
            elif prov == "groq" and config.groq_api_key:
                try:
                    emit(f"🧠 Analisando transcrição com Groq ({config.groq_model or 'llama-3.3-70b-versatile'})...")
                    return _call_groq(prompt, config, log=emit)
                except Exception as exc:
                    safe_err = _sanitize_error(exc, secrets=secrets)
                    errors.append(f"Groq: {safe_err}")
                    emit(f"⚠️ Groq indisponível ({safe_err}), tentando próximo provedor...")
        return ""

    raw_clips: list[Any] = []
    answered = 0
    for number, prompt in enumerate(prompts, 1):
        if len(prompts) > 1:
            emit(f"📖 Lendo bloco {number}/{len(prompts)} do vídeo...")
        response = ask(prompt)
        if not response:
            continue
        try:
            found = _extract_json_block(response).get("clips") or []
        except Exception as exc:
            errors.append(f"Resposta inválida no bloco {number}: {_sanitize_error(exc, secrets=secrets)}")
            continue
        answered += 1
        if isinstance(found, list):
            raw_clips.extend(found)

    if not answered:
        if not config.gemini_api_key and not config.groq_api_key:
            emit("⚠️ Nenhuma chave de IA (GEMINI_API_KEY / GROQ_API_KEY) configurada — usando seleção automática.")
            return _heuristic_fallback_clips(
                source_video, profile, segments, request_count, min_sec, max_sec, used
            )
        raise RuntimeError("Falha ao selecionar cortes com IA: " + " | ".join(errors[:4]))
    if answered < len(prompts):
        emit(f"⚠️ Só {answered} de {len(prompts)} blocos foram analisados.")
    # Os melhores de todos os blocos têm prioridade quando há sobreposição
    raw_clips.sort(key=_score_of, reverse=True)

    total_dur = source_video.duration or (segments[-1].end if segments else 0.0)
    accepted: list[ViralClipPlan] = []
    chosen_intervals = list(used)

    for item in raw_clips:
        if not isinstance(item, dict):
            continue
        raw_start = _parse_timestamp(item.get("start_sec"))
        raw_end = _parse_timestamp(item.get("end_sec"))
        desired_dur = raw_end - raw_start
        if desired_dur < min_sec - 5 or desired_dur > max_sec + 15:
            desired_dur = max(min_sec + 8, min(max_sec - 4, 74.0))

        # Re-ancora pela citação exata falada (`opening_quote`) usando correspondência por palavra
        opening_quote = str(item.get("opening_quote") or "").strip()
        exact_start = find_quote_start(segments, opening_quote, raw_start)
        anchored_start = (
            exact_start
            if exact_start is not None
            else _anchor_start_by_quote(raw_start, opening_quote, segments, total_dur)
        )
        if abs(anchored_start - raw_start) > 10.0:
            emit(f"🎯 Timestamp corrigido automaticamente pela fala real: {int(raw_start)}s → {int(anchored_start)}s")
            raw_start = anchored_start
            raw_end = raw_start + desired_dur
        elif raw_end <= raw_start:
            raw_end = raw_start + desired_dur

        s, e = _snap_to_segment_boundaries(raw_start, raw_end, segments, min_sec, max_sec, total_dur)
        # Começa na primeira palavra da frase citada e termina em fim de frase ou pausa
        if exact_start is not None:
            s = round(max(0.0, exact_start - 0.15), 2)
        limit = s + max_sec
        if total_dur >= 420.0:
            limit = min(limit, total_dur - 90.0)
        elif total_dur > 0:
            limit = min(limit, total_dur)
        e = min(max(e, s + min_sec), limit)
        sentence_end = find_sentence_end(segments, wanted=e, earliest=s + min_sec, latest=limit)
        if sentence_end is not None:
            e = min(sentence_end + 0.25, limit)
        e = round(e, 2)
        if e - s < max(20, min_sec - 8):
            continue
        if _is_disclaimer_or_outro(segments, s, e, total_dur):
            emit(f"🚫 Descartando trecho {int(s)}s–{int(e)}s (aviso legal, vinheta ou encerramento).")
            continue
        if intervals_overlap(s, e, chosen_intervals):
            continue

        hashtags_raw = item.get("hashtags") or profile.default_hashtags
        if isinstance(hashtags_raw, str):
            hashtags_raw = [h.strip() for h in re.split(r"[\s,]+", hashtags_raw) if h.strip()]
        hashtags = []
        for h in hashtags_raw:
            h_clean = str(h).strip()
            if not h_clean:
                continue
            if not h_clean.startswith("#"):
                h_clean = f"#{h_clean}"
            if h_clean.lower() not in [x.lower() for x in hashtags]:
                hashtags.append(h_clean)
        if not any(h.lower() == "#shorts" for h in hashtags):
            hashtags.append("#shorts")

        headline = str(item.get("hook_headline") or "").strip().upper()[:46]
        title = str(item.get("title") or source_video.title).strip()[:95]
        intro_hook = str(item.get("intro_hook") or "").strip()[:120]
        if not intro_hook:
            intro_hook = f"Olha o que ele falou sobre {title[:55].strip()}!"
        desc = str(item.get("description") or "").strip()
        if source_video.channel and source_video.channel.lower() not in desc.lower():
            desc = f"{desc}\n\nCréditos: {source_video.channel}".strip()

        raw_score = max(50, min(99, _score_of(item)))
        pacing_adj = _compute_pacing_adjustment(segments, s, e, intro_hook, title)
        final_score = max(50, min(99, raw_score + pacing_adj))

        chosen_intervals.append((s, e))
        accepted.append(
            ViralClipPlan(
                start_sec=s,
                end_sec=e,
                viral_score=final_score,
                reason=str(item.get("reason") or "Momento de alta retenção selecionado pela IA.").strip(),
                hook_headline=headline,
                intro_hook=intro_hook,
                title=title,
                description=desc,
                hashtags=hashtags[:10],
            )
        )

    accepted.sort(key=lambda c: c.viral_score, reverse=True)
    if not accepted:
        emit("⚠️ IA não retornou intervalos válidos — usando seleção automática de fallback.")
        return _heuristic_fallback_clips(
            source_video, profile, segments, request_count, min_sec, max_sec, used
        )

    return accepted[:request_count]
