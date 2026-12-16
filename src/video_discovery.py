from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Callable

from src.config import AppConfig
from src.history import get_used_video_ids
from src.models import SourceVideo
from src.profiles import ChannelProfile


MIN_SOURCE_DURATION_SEC = 210   # >= 3m30s (evita Shorts e clipes curtos demais)
MAX_SOURCE_DURATION_SEC = 14400  # <= 4h


def _base_ydl_opts(config: AppConfig, quiet: bool = True) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": quiet,
        "no_warnings": quiet,
        "ignoreerrors": True,
        "nocheckcertificate": True,
        "http_headers": {"Accept-Language": "pt-BR,pt;q=0.9"},
        "extractor_args": {"youtube": {"lang": ["pt"]}},
    }
    if config.ytdlp_cookies_file and Path(config.ytdlp_cookies_file).exists():
        opts["cookiefile"] = config.ytdlp_cookies_file
    elif config.ytdlp_cookies_from_browser:
        opts["cookiesfrombrowser"] = (config.ytdlp_cookies_from_browser,)
    return opts


def normalize_channel_videos_url(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    if val.startswith("@"):
        return f"https://www.youtube.com/{val}/videos"
    if not val.startswith("http://") and not val.startswith("https://"):
        if "youtube.com" in val or "youtu.be" in val:
            val = "https://" + val.lstrip("/")
        else:
            val = f"https://www.youtube.com/@{val.lstrip('@')}/videos"
    if "youtube.com" in val and not any(
        val.rstrip("/").endswith(s) for s in ("/videos", "/streams", "/featured")
    ):
        if "/watch" not in val and "/playlist" not in val:
            val = val.rstrip("/") + "/videos"
    return val


def extract_video_id(url: str) -> str:
    patterns = [
        r"(?:v=|\/embed\/|\/shorts\/|youtu\.be\/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pat in patterns:
        m = re.search(pat, (url or "").strip())
        if m:
            return m.group(1)
    return ""


def _entry_to_source_video(entry: dict[str, Any]) -> SourceVideo | None:
    if not isinstance(entry, dict):
        return None
    vid = str(entry.get("id") or "").strip()
    if not vid:
        return None
    live_status = str(entry.get("live_status") or "").lower()
    if live_status in ("is_live", "is_upcoming"):
        return None

    duration = float(entry.get("duration") or 0.0)
    url = str(entry.get("webpage_url") or entry.get("url") or f"https://www.youtube.com/watch?v={vid}")
    if not url.startswith("http"):
        url = f"https://www.youtube.com/watch?v={vid}"
    if "/shorts/" in url:
        return None

    title = str(entry.get("title") or f"Vídeo {vid}").strip()
    channel = str(entry.get("channel") or entry.get("uploader") or "").strip()
    channel_url = str(entry.get("channel_url") or entry.get("uploader_url") or "").strip()
    view_count = int(entry.get("view_count") or 0)
    upload_date = str(entry.get("upload_date") or "")
    thumbnail = str(entry.get("thumbnail") or "")
    if not thumbnail and entry.get("thumbnails"):
        thumbs = entry.get("thumbnails") or []
        if isinstance(thumbs, list) and thumbs:
            thumbnail = str(thumbs[-1].get("url") or "")

    return SourceVideo(
        video_id=vid,
        url=url,
        title=title,
        channel=channel,
        channel_url=channel_url,
        duration=duration,
        view_count=view_count,
        upload_date=upload_date,
        thumbnail=thumbnail,
    )


def get_video_info(url: str, config: AppConfig) -> SourceVideo:
    import yt_dlp

    opts = _base_ydl_opts(config)
    opts["skip_download"] = True
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        raise RuntimeError(f"Não foi possível obter informações do vídeo: {url}")
    if "entries" in info and info["entries"]:
        info = next((e for e in info["entries"] if e), None)
    sv = _entry_to_source_video(info or {})
    if not sv:
        raise RuntimeError(f"Vídeo indisponível ou ao vivo: {url}")
    return sv


def _search_youtube_flat(query: str, limit: int, config: AppConfig) -> list[SourceVideo]:
    import yt_dlp

    opts = _base_ydl_opts(config)
    opts["extract_flat"] = "in_playlist"
    opts["skip_download"] = True
    opts["playlistend"] = limit

    search_expr = f"ytsearch{limit}:{query}"
    results: list[SourceVideo] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(search_expr, download=False)
    for entry in (info or {}).get("entries") or []:
        sv = _entry_to_source_video(entry)
        if sv:
            results.append(sv)
    return results


def _fetch_channel_videos_flat(channel_ref: str, limit: int, config: AppConfig) -> list[SourceVideo]:
    import yt_dlp

    url = normalize_channel_videos_url(channel_ref)
    if not url:
        return []
    opts = _base_ydl_opts(config)
    opts["extract_flat"] = "in_playlist"
    opts["skip_download"] = True
    opts["playlistend"] = limit

    results: list[SourceVideo] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    for entry in (info or {}).get("entries") or []:
        sv = _entry_to_source_video(entry)
        if sv:
            results.append(sv)
    return results


def _looks_english_only(title: str) -> bool:
    t = f" {(title or '').lower()} "
    if any(ch in t for ch in "áàâãéêíóôõúç"):
        return False
    pt_hits = sum(
        1
        for w in (" de ", " do ", " da ", " com ", " para ", " que ", " como ", " por ", " nao ", " mais ", " podcast ", " cortes ", " brasil ")
        if w in t
    )
    en_hits = sum(
        1
        for w in (" the ", " why ", " how ", " will ", " what ", " with ", " your ", " about ", " full ", " episode ", " interview ", " this ", " that ")
        if w in t
    )
    return en_hits >= 2 and pt_hits == 0


def _score_candidate(sv: SourceVideo, prefer_channels: bool = False, language: str = "pt") -> float:
    score = 0.0
    # Prefere vídeos entre 10 min e 2h30 (excelentes para extrair cortes)
    if 600 <= sv.duration <= 9000:
        score += 30.0
    elif MIN_SOURCE_DURATION_SEC <= sv.duration <= MAX_SOURCE_DURATION_SEC:
        score += 15.0

    # Engajamento por visualizações (escala log suave)
    if sv.view_count > 0:
        import math
        score += min(45.0, math.log10(sv.view_count + 1) * 7.5)

    # Penaliza vídeos claramente em inglês quando o canal é em português
    if (language or "pt").startswith("pt") and _looks_english_only(sv.title):
        score -= 55.0

    # Penaliza canais/vídeos que já são re-uploads de cortes (cheios de marca d'água de terceiros)
    title_ch = f"{sv.title} {sv.channel}".lower()
    if any(k in title_ch for k in ("cortes do ", "cortes de ", "cortes podcast", "melhores momentos")):
        score -= 22.0

    # Pequena aleatoriedade para variar vídeos entre execuções
    score += random.uniform(0.0, 14.0)
    if prefer_channels:
        score += 18.0
    return score


def discover_candidate_videos(
    profile: ChannelProfile,
    config: AppConfig,
    max_candidates: int = 8,
    exclude_ids: set[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> list[SourceVideo]:
    """
    Descobre automaticamente vídeos quentes do YouTube para o nicho do perfil.
    - Se o perfil tiver canais favoritos (`source_channels`), busca neles primeiro.
    - Complementa com busca automática por palavras-chave do nicho.
    - Filtra vídeos já cortados no histórico e Shorts/lives.
    """
    emit = log or (lambda _msg: None)
    used_ids = get_used_video_ids(profile.history_path)
    if exclude_ids:
        used_ids = used_ids | set(exclude_ids)

    seen_ids: set[str] = set()
    scored: list[tuple[float, SourceVideo]] = []

    def add_items(items: list[SourceVideo], from_fav_channel: bool) -> None:
        for sv in items:
            if sv.video_id in seen_ids or sv.video_id in used_ids:
                continue
            if sv.duration and (sv.duration < MIN_SOURCE_DURATION_SEC or sv.duration > MAX_SOURCE_DURATION_SEC):
                continue
            seen_ids.add(sv.video_id)
            scored.append((_score_candidate(sv, prefer_channels=from_fav_channel, language=profile.language), sv))

    # 1) Canais favoritos opcionais do perfil
    fav_channels = list(profile.source_channels)
    random.shuffle(fav_channels)
    for ch in fav_channels[:3]:
        emit(f"🔎 Buscando vídeos recentes do canal favorito: {ch}")
        try:
            items = _fetch_channel_videos_flat(ch, limit=12, config=config)
            add_items(items, from_fav_channel=True)
        except Exception as exc:
            emit(f"⚠️ Aviso ao ler canal {ch}: {exc}")

    # 2) Busca automática por nicho no YouTube
    queries = list(profile.effective_search_queries())
    random.shuffle(queries)
    for q in queries[:3]:
        if len(scored) >= max_candidates * 2:
            break
        emit(f"🌐 Pesquisando no YouTube pelo nicho: \"{q}\"")
        try:
            items = _search_youtube_flat(q, limit=12, config=config)
            add_items(items, from_fav_channel=False)
        except Exception as exc:
            emit(f"⚠️ Aviso na busca \"{q}\": {exc}")

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [sv for _, sv in scored[:max_candidates]]
