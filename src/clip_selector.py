from __future__ import annotations

import json
import re
from typing import Any, Callable

import requests

from pydantic import BaseModel, Field

from src.config import AppConfig
from src.history import intervals_overlap
from src.models import SourceVideo, TranscriptSegment, ViralClipPlan
from src.profiles import ChannelProfile
from src.transcriber import format_transcript_for_llm


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class _ClipItemSchema(BaseModel):
    start_sec: float = Field(description="Numero exato em SEGUNDOS copiado do colchete [1245s] da transcricao")
    end_sec: float = Field(description="Numero exato em SEGUNDOS do final do trecho (start_sec + 62..88)")
    opening_quote: str = Field(description="Primeiras 5 a 10 palavras EXATAS faladas no inicio do corte, copiadas da transcricao")
    viral_score: int = Field(description="Nota de potencial viral entre 60 e 99")
    reason: str = Field(description="Motivo curto explicando por que este trecho viraliza")
    intro_hook: str = Field(description="Frase falada unica de 6 a 13 palavras para narrar antes do corte")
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

REGRAS OBRIGATÓRIAS DOS CORTES:
1. Cada linha da transcrição começa com o tempo EXATO EM SEGUNDOS entre colchetes, por exemplo `[1245s]`. COPIE o número em segundos diretamente para `start_sec` e `end_sec` (NUNCA invente segundos nem use MM:SS!).
2. Cada corte DEVE ter duração entre {min_sec} e {max_sec} segundos (ideal ~70 a 82 segundos).
3. PROIBIDO escolher vinhetas de abertura, avisos legais ("declarações feitas pelos entrevistados..."), propagandas/patrocinadores, recados de "inscreva-se" ou encerramento do podcast! Escolha APENAS conversa/história real do convidado/apresentador!
4. `opening_quote`: copie LITERALMENTE as 5 a 10 primeiras palavras faladas no instante `start_sec` da transcrição.
5. O início (`start_sec`) DEVE começar em um gancho imediato (frase forte, revelação, história ou debate), e o fim (`end_sec`) DEVE encerrar uma ideia completa.
6. Os cortes escolhidos NÃO podem se sobrepor entre si.{avoid_note}
7. `intro_hook`: uma FRASE FALADA DE ABERTURA ÚNICA (6 a 13 palavras, 2 a 3 segundos) para ser narrada ANTES do corte começar e prender a atenção imediatamente no assunto EXATO desse trecho! Fale em português natural e conversacional do Brasil (ex: "Olha o que ele falou sobre trabalhar em navios!", "Você não vai acreditar no que ele revelou sobre ficar rico...", "Escuta a história absurda que aconteceu naquela viagem!"). NUNCA use frases genéricas como "Assista até o final" ou "Confira esse corte".
8. `hook_headline`: uma manchete ULTRA CURTA em CAIXA ALTA (3 a 7 palavras, máx. 40 caracteres) para colocar no topo do vídeo 9:16 estilo TikTok viral (ex: "O ERRO QUE DESTRÓI SUA RENDA").
9. `title`: título irresistível em português do Brasil (máx. 85 caracteres) para YouTube Shorts / TikTok.
10. `description`: descrição curta (2 a 3 linhas) gerando curiosidade + pergunta para comentários + crédito discreto ao canal original "{source_video.channel}".
11. `hashtags`: lista de 5 a 8 hashtags relevantes em português (pode incluir algumas de: {default_tags}).
12. `viral_score`: nota inteira de 60 a 99 estimando o potencial viral do corte.

RESPONDA APENAS COM JSON PURO NO FORMATO EXATO ABAIXO (sem markdown, sem comentários fora do JSON):
{{
  "clips": [
    {{
      "start_sec": 1245.0,
      "end_sec": 1318.0,
      "opening_quote": "quando eu entrei naquele navio pela primeira vez",
      "viral_score": 92,
      "reason": "Começa com uma afirmação polêmica nos primeiros 2 segundos e entrega uma história completa com reviravolta.",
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
    client = genai.Client(
        api_key=config.gemini_api_key,
        http_options=types.HttpOptions(timeout=35000),
    )
    models_to_try = [
        config.gemini_model,
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
    ]
    tried: set[str] = set()
    errors: list[str] = []

    for model_name in models_to_try:
        m = (model_name or "").strip()
        if not m or m in tried:
            continue
        tried.add(m)
        try:
            resp = client.models.generate_content(
                model=m,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    response_mime_type="application/json",
                    response_schema=_ClipSelectionSchema,
                ),
            )
            txt = (resp.text or "").strip()
            if txt:
                emit(f"✅ Momentos virais selecionados via {m}!")
                return txt
        except Exception as exc:
            short_err = str(exc).replace("\n", " ")[:160]
            errors.append(f"{m}: {short_err}")
            continue
    raise RuntimeError("Gemini falhou ao selecionar cortes: " + " | ".join(errors[:3]))


def _call_groq(prompt: str, config: AppConfig) -> str:
    resp = requests.post(
        GROQ_CHAT_URL,
        headers={
            "Authorization": f"Bearer {config.groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.groq_model or "llama-3.3-70b-versatile",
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


def _snap_to_segment_boundaries(
    start_sec: float,
    end_sec: float,
    segments: list[TranscriptSegment],
    min_sec: int,
    max_sec: int,
    video_duration: float,
) -> tuple[float, float]:
    """Ajusta levemente início/fim para cair nas bordas de frases da transcrição sem cortar palavras."""
    if not segments:
        s = max(0.0, start_sec)
        e = min(video_duration or (s + max_sec), max(s + min_sec, end_sec))
        return round(s, 2), round(e, 2)

    # Encontra o segmento mais próximo do início pedido (tolerância 5s)
    best_start = start_sec
    min_dist = 5.5
    for seg in segments:
        dist = abs(seg.start - start_sec)
        if dist < min_dist:
            min_dist = dist
            best_start = seg.start

    # Encontra o segmento mais próximo do fim pedido respeitando min_sec..max_sec
    target_end = max(best_start + min_sec, min(best_start + max_sec, end_sec))
    best_end = target_end
    min_end_dist = 6.5
    for seg in segments:
        dur = seg.end - best_start
        if min_sec - 2 <= dur <= max_sec + 4:
            dist = abs(seg.end - target_end)
            if dist < min_end_dist:
                min_end_dist = dist
                best_end = seg.end

    # Garante limites rígidos (excluindo abertura/encerramento em vídeos longos)
    max_possible = video_duration if video_duration > 0 else (segments[-1].end + 1.0)
    safe_floor = 40.0 if max_possible >= 360.0 else 0.0
    safe_ceil = (max_possible - 90.0) if max_possible >= 420.0 else max_possible

    best_start = max(safe_floor, min(best_start, max(safe_floor, safe_ceil - min_sec)))
    best_end = min(safe_ceil, max(best_start + min_sec, min(best_start + max_sec + 4, best_end)))
    # Pequena folga de respiro (0.2s) no começo e fim
    best_start = max(0.0, best_start - 0.2)
    best_end = min(max_possible, best_end + 0.3)
    return round(best_start, 2), round(best_end, 2)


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


def select_viral_clips(
    source_video: SourceVideo,
    profile: ChannelProfile,
    segments: list[TranscriptSegment],
    config: AppConfig,
    num_clips: int = 1,
    used_intervals: list[tuple[float, float]] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[ViralClipPlan]:
    """Usa IA (Gemini com failover automático para Groq) para escolher os melhores cortes virais."""
    emit = log or (lambda _m: None)
    min_sec = int(profile.clip_min_seconds or config.clip_min_seconds or 62)
    max_sec = int(profile.clip_max_seconds or config.clip_max_seconds or 88)
    used = list(used_intervals or [])
    request_count = max(1, min(8, int(num_clips)))

    transcript_text = format_transcript_for_llm(segments, video_duration=source_video.duration)
    prompt = _build_clip_selection_prompt(
        source_video=source_video,
        profile=profile,
        transcript_text=transcript_text,
        num_clips=max(request_count, min(request_count + 1, 5)),
        min_sec=min_sec,
        max_sec=max_sec,
        used_intervals=used,
    )

    providers: list[str] = []
    pref = (config.llm_provider or "auto").lower()
    if pref == "groq":
        providers = ["groq", "gemini"]
    elif pref == "gemini":
        providers = ["gemini", "groq"]
    else:
        providers = ["gemini", "groq"]

    raw_response = ""
    errors: list[str] = []
    for prov in providers:
        if prov == "gemini" and config.gemini_api_key:
            try:
                emit("🧠 Analisando transcrição com Gemini para encontrar momentos virais...")
                raw_response = _call_gemini(prompt, config, log=emit)
                break
            except Exception as exc:
                errors.append(f"Gemini: {exc}")
                emit(f"⚠️ Gemini indisponível ({exc}), tentando próximo provedor...")
        elif prov == "groq" and config.groq_api_key:
            try:
                emit("🧠 Analisando transcrição com Groq (Llama 3.3 70B) para encontrar momentos virais...")
                raw_response = _call_groq(prompt, config)
                break
            except Exception as exc:
                errors.append(f"Groq: {exc}")
                emit(f"⚠️ Groq indisponível ({exc}), tentando próximo provedor...")

    if not raw_response:
        if not config.gemini_api_key and not config.groq_api_key:
            emit("⚠️ Nenhuma chave de IA (GEMINI_API_KEY / GROQ_API_KEY) configurada — usando seleção automática.")
            return _heuristic_fallback_clips(
                source_video, profile, segments, request_count, min_sec, max_sec, used
            )
        raise RuntimeError("Falha ao selecionar cortes com IA: " + " | ".join(errors))

    payload = _extract_json_block(raw_response)
    raw_clips = payload.get("clips") or []
    if not isinstance(raw_clips, list):
        raw_clips = []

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

        # Re-ancora pela citação exata falada (`opening_quote`) caso o modelo tenha errado o segundo!
        opening_quote = str(item.get("opening_quote") or "").strip()
        anchored_start = _anchor_start_by_quote(raw_start, opening_quote, segments, total_dur)
        if abs(anchored_start - raw_start) > 10.0:
            emit(f"🎯 Timestamp corrigido automaticamente pela fala real: {int(raw_start)}s → {int(anchored_start)}s")
            raw_start = anchored_start
            raw_end = raw_start + desired_dur
        elif raw_end <= raw_start:
            raw_end = raw_start + desired_dur

        s, e = _snap_to_segment_boundaries(raw_start, raw_end, segments, min_sec, max_sec, total_dur)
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

        chosen_intervals.append((s, e))
        accepted.append(
            ViralClipPlan(
                start_sec=s,
                end_sec=e,
                viral_score=max(50, min(99, int(item.get("viral_score", 85) or 85))),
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
