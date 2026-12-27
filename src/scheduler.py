from __future__ import annotations

import json
import re
import socket
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from src.generation_lock import GenerationBusy
from src.profiles import ChannelProfile, get_profile, list_profiles


VALID_PLATFORMS = ("youtube", "tiktok", "kwai")

DEFAULT_AUTOPILOT: dict[str, Any] = {
    "enabled": False,
    "daily_times": ["12:00", "19:00"],
    "platforms": ["youtube", "tiktok", "kwai"],
    "lead_minutes": 20,
}

_STATE_LOCK = threading.Lock()

MAX_DELAY_SECONDS = 2 * 3600  # atraso máximo tolerado para publicar
MAX_GENERATION_ATTEMPTS = 3
SCHEDULER_LOCK_PORT = 8781
_instance_socket: socket.socket | None = None


def _is_primary_scheduler() -> bool:
    """Garante um único processo agendando (painel OU daemon). O SO libera a porta se o processo morrer."""
    global _instance_socket
    if _instance_socket is not None:
        return True
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", SCHEDULER_LOCK_PORT))
    except OSError:
        sock.close()
        return False
    _instance_socket = sock
    return True


def _save_agenda_item(prof: ChannelProfile, item: dict[str, Any]) -> None:
    """Atualiza só este item, sem desfazer inclusões/exclusões feitas durante o processamento."""
    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        for idx, current in enumerate(items):
            if current.get("id") == item.get("id"):
                items[idx] = item
                _save_json(prof.agenda_path, items)
                return


def _local_now() -> datetime:
    return datetime.now()


def _parse_local_dt(iso_str: str) -> datetime:
    cleaned = (iso_str or "").strip().replace("Z", "")
    for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(cleaned[:19], fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(cleaned)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_clip_meta(folder_name: str, prof: ChannelProfile) -> tuple[Path, dict[str, Any]]:
    folder = prof.output_dir / folder_name
    mp4 = folder / "video_final.mp4"
    if not mp4.exists():
        raise FileNotFoundError(f"Corte não encontrado: {mp4}")

    meta = {
        "title": folder_name,
        "description": "Corte viral automático.",
        "hashtags": list(prof.default_hashtags),
    }
    meta_file = folder / "clip_meta.json"
    if meta_file.exists():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta.update(loaded)
        except Exception:
            pass
    return mp4, meta


def get_autopilot_config(profile_id: str | None = None) -> dict[str, Any]:
    prof = get_profile(profile_id)
    with _STATE_LOCK:
        saved = _load_json(prof.autopilot_path, {})
        merged = dict(DEFAULT_AUTOPILOT)
        if isinstance(saved, dict):
            merged.update(saved)
        return merged


def save_autopilot_config(updates: dict[str, Any], profile_id: str | None = None) -> dict[str, Any]:
    prof = get_profile(profile_id)
    with _STATE_LOCK:
        saved = _load_json(prof.autopilot_path, {})
        cfg = dict(DEFAULT_AUTOPILOT)
        if isinstance(saved, dict):
            cfg.update(saved)

        if "enabled" in updates:
            cfg["enabled"] = bool(updates["enabled"])
        if "daily_times" in updates:
            raw_times = updates["daily_times"]
            if isinstance(raw_times, str):
                raw_times = [t.strip() for t in re.split(r"[,;\s]+", raw_times) if t.strip()]
            valid = sorted({t for t in raw_times if re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(t).strip())})
            if valid:
                cfg["daily_times"] = valid
        if "platforms" in updates:
            plats = [p for p in (updates["platforms"] or []) if p in VALID_PLATFORMS]
            cfg["platforms"] = plats or ["youtube"]
        if "lead_minutes" in updates:
            cfg["lead_minutes"] = max(5, min(90, int(updates["lead_minutes"] or 20)))

        _save_json(prof.autopilot_path, cfg)
        return cfg


def list_agenda(profile_id: str | None = None) -> list[dict[str, Any]]:
    prof = get_profile(profile_id)
    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        if not isinstance(items, list):
            return []
        return sorted(items, key=lambda x: str(x.get("scheduled_at", "")))


def delete_agenda_item(item_id: str, profile_id: str | None = None) -> bool:
    prof = get_profile(profile_id)
    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        if not isinstance(items, list):
            return False
        new_items = [it for it in items if it.get("id") != item_id]
        if len(new_items) == len(items):
            return False
        _save_json(prof.agenda_path, new_items)
        return True


def _publish_single_platform(
    platform: str,
    video_path: Path,
    meta: dict[str, Any],
    prof: ChannelProfile,
    publish_at_local: datetime | None = None,
) -> dict[str, Any]:
    title = str(meta.get("title") or "Corte Viral")
    description = str(meta.get("description") or "")
    hashtags = list(meta.get("hashtags") or prof.default_hashtags)

    if platform == "youtube":
        from src.publishers.youtube_publisher import upload_to_youtube

        publish_utc = publish_at_local.astimezone() if publish_at_local is not None else None
        return upload_to_youtube(
            video_path=video_path,
            title=title,
            description=description,
            hashtags=hashtags,
            publish_at_utc=publish_utc,
            credentials_dir=prof.credentials_dir,
        )
    if platform == "tiktok":
        from src.publishers.tiktok_publisher import upload_to_tiktok

        return upload_to_tiktok(
            video_path=video_path,
            title=title,
            hashtags=hashtags,
            credentials_dir=prof.credentials_dir,
        )
    if platform == "kwai":
        from src.publishers.kwai_packager import prepare_kwai_package

        return prepare_kwai_package(
            video_path=video_path,
            title=title,
            description=description,
            hashtags=hashtags,
        )
    raise ValueError(f"Plataforma não suportada: {platform}")


def publish_clip_now(
    folder_name: str,
    platforms: list[str],
    profile_id: str | None = None,
) -> dict[str, Any]:
    prof = get_profile(profile_id)
    mp4, meta = _read_clip_meta(folder_name, prof)
    results: dict[str, Any] = {}
    for plat in platforms:
        if plat not in VALID_PLATFORMS:
            continue
        try:
            results[plat] = _publish_single_platform(plat, mp4, meta, prof, publish_at_local=None)
        except Exception as exc:
            results[plat] = {"ok": False, "error": str(exc)}
    return results


def schedule_existing_clip(
    folder_name: str,
    scheduled_at_iso: str,
    platforms: list[str],
    profile_id: str | None = None,
) -> dict[str, Any]:
    prof = get_profile(profile_id)
    mp4, meta = _read_clip_meta(folder_name, prof)
    sched_dt = _parse_local_dt(scheduled_at_iso)
    valid_plats = [p for p in platforms if p in VALID_PLATFORMS] or ["youtube"]

    platform_states: dict[str, Any] = {}
    for plat in valid_plats:
        platform_states[plat] = {"status": "pending"}

    # Se YouTube está conectado e o horário é futuro, já agenda nativamente via publishAt!
    if "youtube" in valid_plats:
        from src.publishers.youtube_publisher import get_youtube_status

        yt_st = get_youtube_status(prof.credentials_dir)
        if yt_st.get("connected") and (sched_dt - _local_now()).total_seconds() > 120:
            try:
                res = _publish_single_platform("youtube", mp4, meta, prof, publish_at_local=sched_dt)
                platform_states["youtube"] = {
                    "status": "scheduled_native" if res.get("scheduled_natively") else "published",
                    "url": res.get("url", ""),
                    "publish_at": res.get("publish_at", ""),
                }
            except Exception as exc:
                platform_states["youtube"] = {"status": "error", "error": str(exc)}

    if "kwai" in valid_plats:
        try:
            res = _publish_single_platform("kwai", mp4, meta, prof)
            platform_states["kwai"] = {"status": "ready_manual", "package_file": res.get("package_file", "")}
        except Exception as exc:
            platform_states["kwai"] = {"status": "error", "error": str(exc)}

    overall = _compute_item_status(platform_states, has_video=True)
    item = {
        "id": uuid.uuid4().hex[:10],
        "mode": "existing_clip",
        "folder_name": folder_name,
        "title": str(meta.get("title") or folder_name),
        "scheduled_at": sched_dt.strftime("%Y-%m-%dT%H:%M"),
        "platforms": valid_plats,
        "platform_states": platform_states,
        "status": overall,
        "created_at": _local_now().isoformat(timespec="seconds"),
    }

    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        if not isinstance(items, list):
            items = []
        items.append(item)
        _save_json(prof.agenda_path, items)
    return item


def _compute_item_status(platform_states: dict[str, Any], has_video: bool) -> str:
    if not has_video:
        return "awaiting_generation"
    statuses = [str((v or {}).get("status", "pending")) for v in platform_states.values()]
    if not statuses:
        return "pending"
    if all(s in ("published", "scheduled_native", "ready_manual") for s in statuses):
        return "completed"
    if any(s == "error" for s in statuses) and not any(s == "pending" for s in statuses):
        return "partial_error"
    return "scheduled"


def _compute_upcoming_slots(
    days: int,
    daily_times: list[str],
    existing_slots: set[str],
    min_lead_minutes: int = 10,
) -> list[datetime]:
    now = _local_now()
    cutoff = now + timedelta(minutes=min_lead_minutes)
    out: list[datetime] = []
    for d in range(max(1, days) + 1):
        day_date = (now + timedelta(days=d)).date()
        for t_str in sorted(daily_times):
            if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t_str):
                continue
            hh, mm = map(int, t_str.split(":"))
            dt = datetime(day_date.year, day_date.month, day_date.day, hh, mm)
            key = dt.strftime("%Y-%m-%dT%H:%M")
            if dt >= cutoff and key not in existing_slots:
                out.append(dt)
    return out


def _remove_placeholders(prof: ChannelProfile, slot_iso: str) -> None:
    """Tira o slot vazio do Piloto Automático quando o lote já preencheu aquele horário."""
    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        kept = [
            it for it in items
            if not (it.get("mode") == "auto_niche" and not it.get("folder_name") and it.get("scheduled_at") == slot_iso)
        ]
        if len(kept) != len(items):
            _save_json(prof.agenda_path, kept)


def run_weekly_batch(
    profile_id: str | None = None,
    days: int = 7,
    daily_times: list[str] | None = None,
    platforms: list[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Lote Semanal Automático 1-Clique:
    Calcula os próximos horários de `days` dias e gera + agenda cortes 9:16
    automaticamente a partir do nicho do canal!
    """
    emit = log or (lambda _m: None)
    prof = get_profile(profile_id)
    ap_cfg = get_autopilot_config(prof.id)
    times = daily_times or ap_cfg.get("daily_times") or ["12:00", "19:00"]
    plats = [p for p in (platforms or ap_cfg.get("platforms") or ["youtube", "tiktok", "kwai"]) if p in VALID_PLATFORMS]
    if not plats:
        plats = ["youtube"]

    existing = list_agenda(prof.id)
    existing_keys = {str(it.get("scheduled_at", ""))[:16] for it in existing}
    target_count = max(1, int(days)) * max(1, len(times))
    slots = _compute_upcoming_slots(days=max(1, int(days)) + 2, daily_times=times, existing_slots=existing_keys)[:target_count]

    if not slots:
        raise RuntimeError("Não há horários livres na agenda para este período.")

    emit(f"📦 Lote Semanal: gerando {len(slots)} corte(s) automático(s) para {prof.emoji} {prof.name}...")
    from src.pipeline import run_auto_niche_pipeline

    scheduled_items: list[dict[str, Any]] = []
    free_slots = iter(slots)

    def schedule_ready_clip(clip) -> None:
        slot_dt = next(free_slots)
        slot_iso = slot_dt.strftime("%Y-%m-%dT%H:%M")
        item = schedule_existing_clip(
            folder_name=clip.folder_name,
            scheduled_at_iso=slot_iso,
            platforms=plats,
            profile_id=prof.id,
        )
        _remove_placeholders(prof, slot_iso)
        scheduled_items.append(item)
        emit(f"📅 Agendado \"{clip.clip_plan.title}\" para {slot_dt.strftime('%d/%m %H:%M')}")

    clips = run_auto_niche_pipeline(
        profile_id=prof.id,
        num_clips=len(slots),
        max_clips_per_video=2,
        log=emit,
        on_clip=schedule_ready_clip,
    )

    return {
        "ok": True,
        "generated_count": len(clips),
        "scheduled_count": len(scheduled_items),
        "items": scheduled_items,
    }


def ensure_autopilot_slots(profile_id: str) -> int:
    """Garante que os horários de hoje e amanhã existam na agenda para um perfil em Piloto Automático."""
    prof = get_profile(profile_id)
    cfg = get_autopilot_config(prof.id)
    if not cfg.get("enabled"):
        return 0

    times = cfg.get("daily_times") or ["12:00", "19:00"]
    plats = [p for p in (cfg.get("platforms") or ["youtube"]) if p in VALID_PLATFORMS] or ["youtube"]
    added = 0

    with _STATE_LOCK:
        items = _load_json(prof.agenda_path, [])
        if not isinstance(items, list):
            items = []
        existing_keys = {str(it.get("scheduled_at", ""))[:16] for it in items}
        slots = _compute_upcoming_slots(days=2, daily_times=times, existing_slots=existing_keys, min_lead_minutes=2)
        for slot_dt in slots:
            items.append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "mode": "auto_niche",
                    "folder_name": "",
                    "title": f"[Piloto Automático] Corte automático — {prof.name}",
                    "scheduled_at": slot_dt.strftime("%Y-%m-%dT%H:%M"),
                    "platforms": plats,
                    "platform_states": {p: {"status": "pending"} for p in plats},
                    "status": "awaiting_generation",
                    "created_at": _local_now().isoformat(timespec="seconds"),
                }
            )
            added += 1
        if added:
            _save_json(prof.agenda_path, items)
    return added


def process_due_jobs_for_profile(
    profile_id: str,
    log: Callable[[str], None] | None = None,
) -> int:
    """Processa geração antecipada e publicações no horário para um perfil."""
    emit = log or (lambda _m: None)
    prof = get_profile(profile_id)
    cfg = get_autopilot_config(prof.id)
    ensure_autopilot_slots(prof.id)

    now = _local_now()
    lead_sec = int(cfg.get("lead_minutes", 20)) * 60
    changed = 0

    items = list_agenda(prof.id)
    for item in items:
        if item.get("status") in ("completed", "missed", "failed"):
            continue
        try:
            sched_dt = _parse_local_dt(str(item.get("scheduled_at", "")))
        except Exception:
            continue

        now = _local_now()  # a geração demora; recalcula a cada item
        secs_until = (sched_dt - now).total_seconds()
        has_pending = any(
            (s or {}).get("status", "pending") == "pending" for s in (item.get("platform_states") or {}).values()
        )
        if has_pending and secs_until < -MAX_DELAY_SECONDS:
            item["status"] = "missed"
            item["last_error"] = "Horário perdido (computador desligado ou painel fechado)."
            _save_agenda_item(prof, item)
            changed += 1
            continue

        # 1) Se for slot auto_niche ainda sem vídeo e está dentro da janela de preparo -> gera corte!
        if item.get("mode") == "auto_niche" and not item.get("folder_name") and secs_until <= lead_sec:
            if not any(it.get("id") == item.get("id") for it in list_agenda(prof.id)):
                continue  # removido enquanto outro item era processado
            try:
                emit(f"🤖 [Piloto Automático • {prof.name}] Gerando corte para o horário {item['scheduled_at']}...")
                from src.pipeline import run_auto_niche_pipeline

                clips = run_auto_niche_pipeline(profile_id=prof.id, num_clips=1, log=emit)
                clip = clips[0]
                item["folder_name"] = clip.folder_name
                item["title"] = clip.clip_plan.title
                item["status"] = "scheduled"
                changed += 1
                _save_agenda_item(prof, item)
            except GenerationBusy:
                continue  # tenta de novo no próximo ciclo, sem contar como falha
            except Exception as exc:
                item["last_error"] = str(exc)
                item["attempts"] = int(item.get("attempts", 0)) + 1
                if item["attempts"] >= MAX_GENERATION_ATTEMPTS:
                    item["status"] = "failed"
                _save_agenda_item(prof, item)
                changed += 1
                emit(f"⚠️ [Piloto Automático • {prof.name}] Erro ao gerar corte: {exc}")

        # 2) Se já tem vídeo pronto, processa plataformas pendentes
        folder_name = str(item.get("folder_name") or "").strip()
        if not folder_name:
            continue

        try:
            mp4, meta = _read_clip_meta(folder_name, prof)
        except Exception:
            continue

        pstates = item.setdefault("platform_states", {})
        for plat in item.get("platforms") or []:
            st = (pstates.get(plat) or {}).get("status", "pending")
            if st != "pending":
                continue

            # YouTube pode subir antes usando publishAt nativo; TikTok publica na hora exata
            should_run = False
            use_native_dt = None
            if plat == "youtube":
                if secs_until > 120:
                    should_run = True
                    use_native_dt = sched_dt
                elif secs_until <= 60:
                    should_run = True
            elif plat == "kwai":
                should_run = True
            elif plat == "tiktok" and secs_until <= 60:
                should_run = True

            if not should_run:
                continue

            try:
                res = _publish_single_platform(plat, mp4, meta, prof, publish_at_local=use_native_dt)
                if plat == "youtube":
                    pstates[plat] = {
                        "status": "scheduled_native" if res.get("scheduled_natively") else "published",
                        "url": res.get("url", ""),
                        "publish_at": res.get("publish_at", ""),
                    }
                elif plat == "kwai":
                    pstates[plat] = {"status": "ready_manual", "package_file": res.get("package_file", "")}
                else:
                    pstates[plat] = {"status": "published", "publish_id": res.get("publish_id", "")}
                changed += 1
                emit(f"🚀 [{prof.name}] Publicado em {plat.upper()}: {item.get('title')}")
            except Exception as exc:
                pstates[plat] = {"status": "error", "error": str(exc)}
                changed += 1

        item["status"] = _compute_item_status(pstates, has_video=True)
        _save_agenda_item(prof, item)
    return changed


def process_all_profiles(log: Callable[[str], None] | None = None) -> int:
    if not _is_primary_scheduler():
        return 0
    total = 0
    for prof in list_profiles():
        try:
            total += process_due_jobs_for_profile(prof.id, log=log)
        except Exception as exc:
            if log:
                log(f"⚠️ Erro no agendador ({prof.name}): {exc}")
    return total


class SchedulerWorker:
    """Thread leve que mantém o Piloto Automático rodando enquanto o painel ou daemon estiver aberto."""

    def __init__(self, interval_seconds: int = 30, log: Callable[[str], None] | None = None) -> None:
        self.interval_seconds = max(10, int(interval_seconds))
        self.log = log
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="autocorte-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                process_all_profiles(log=self.log)
            except Exception:
                pass
            self._stop_event.wait(self.interval_seconds)
