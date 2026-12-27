from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import threading
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, AppConfig
from src.pipeline import run_auto_niche_pipeline, run_url_pipeline
from src.profiles import (
    create_profile,
    delete_profile,
    get_active_profile_id,
    get_profile,
    list_niche_templates,
    list_profiles,
    set_active_profile_id,
    update_profile,
)
from src.publishers.tiktok_publisher import (
    build_tiktok_auth_url,
    complete_tiktok_oauth_from_url,
    disconnect_tiktok,
    get_tiktok_status,
)
from src.publishers.youtube_publisher import (
    authorize_youtube,
    disconnect_youtube,
    get_youtube_status,
)
from src.scheduler import (
    SchedulerWorker,
    delete_agenda_item,
    get_autopilot_config,
    list_agenda,
    publish_clip_now,
    run_weekly_batch,
    save_autopilot_config,
    schedule_existing_clip,
)


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.kind = ""
        self.started_at = ""
        self.finished_at = ""
        self.error = ""
        self.result: Any = None
        self.logs: list[str] = []

    def add_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{ts}] {msg}")
            if len(self.logs) > 250:
                self.logs = self.logs[-250:]

    def start_job(self, kind: str, fn) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.kind = kind
            self.started_at = datetime.now().isoformat(timespec="seconds")
            self.finished_at = ""
            self.error = ""
            self.result = None
            self.logs = []

        def runner() -> None:
            try:
                res = fn(self.add_log)
                with self._lock:
                    self.result = res
            except Exception as exc:
                self.add_log(f"❌ Erro: {exc}")
                with self._lock:
                    self.error = str(exc)
            finally:
                with self._lock:
                    self.running = False
                    self.finished_at = datetime.now().isoformat(timespec="seconds")

        threading.Thread(target=runner, daemon=True).start()
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "kind": self.kind,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "result": self.result,
                "logs": list(self.logs),
            }


JOBS = JobManager()


def _list_profile_clips(profile_id: str) -> list[dict[str, Any]]:
    prof = get_profile(profile_id)
    if not prof.output_dir.exists():
        return []

    clips: list[dict[str, Any]] = []
    for folder in sorted(prof.output_dir.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        mp4 = folder / "video_final.mp4"
        if not mp4.exists() or mp4.stat().st_size < 10_000:
            continue
        meta: dict[str, Any] = {
            "folder_name": folder.name,
            "title": folder.name,
            "description": "",
            "hashtags": list(prof.default_hashtags),
            "hook_headline": "",
            "viral_score": 85,
            "reason": "",
            "duration": 0.0,
            "created_at": datetime.fromtimestamp(mp4.stat().st_mtime).isoformat(timespec="seconds"),
            "source_video": {},
        }
        meta_path = folder / "clip_meta.json"
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta.update(loaded)
            except Exception:
                pass
        meta["video_url"] = f"/media/{urllib.parse.quote(prof.id)}/{urllib.parse.quote(folder.name)}/video_final.mp4"
        thumb = folder / "thumb.jpg"
        meta["thumb_url"] = (
            f"/media/{urllib.parse.quote(prof.id)}/{urllib.parse.quote(folder.name)}/thumb.jpg"
            if thumb.exists()
            else ""
        )
        kwai_file = folder / "kwai_pronto.txt"
        meta["caption_copy"] = (
            kwai_file.read_text(encoding="utf-8")
            if kwai_file.exists()
            else f"{meta['title']}\n\n{meta['description']}\n\n{' '.join(meta['hashtags'])}".strip()
        )
        clips.append(meta)
    return clips


def _update_env_file(updates: dict[str, str]) -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        example = ROOT_DIR / ".env.example"
        if example.exists():
            env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            env_path.write_text("", encoding="utf-8")

    lines = env_path.read_text(encoding="utf-8").splitlines()
    allowed_keys = {
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "LLM_PROVIDER",
        "TIKTOK_CLIENT_KEY",
        "TIKTOK_CLIENT_SECRET",
        "TIKTOK_REDIRECT_URI",
        "TIKTOK_PUBLISH_MODE",
        "YTDLP_COOKIES_FROM_BROWSER",
    }
    clean_updates = {k: str(v).strip() for k, v in updates.items() if k in allowed_keys and str(v).strip()}
    if not clean_updates:
        return

    found: set[str] = set()
    new_lines: list[str] = []
    for ln in lines:
        m = re.match(r"^\s*([A-Z0-9_]+)\s*=", ln)
        if m and m.group(1) in clean_updates:
            key = m.group(1)
            new_lines.append(f"{key}={clean_updates[key]}")
            found.add(key)
        else:
            new_lines.append(ln)

    for key, val in clean_updates.items():
        if key not in found:
            new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _get_env_status() -> dict[str, Any]:
    cfg = AppConfig.load()
    return {
        "has_gemini": bool(cfg.gemini_api_key),
        "gemini_model": cfg.gemini_model,
        "has_groq": bool(cfg.groq_api_key),
        "groq_model": cfg.groq_model,
        "llm_provider": cfg.llm_provider,
        "ytdlp_cookies_from_browser": cfg.ytdlp_cookies_from_browser,
        "has_tiktok_keys": bool(os.getenv("TIKTOK_CLIENT_KEY", "").strip() and os.getenv("TIKTOK_CLIENT_SECRET", "").strip()),
    }


WEB_DIR = ROOT_DIR / "web"
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/static/style.css": ("style.css", "text/css"),
    "/static/app.js": ("app.js", "text/javascript"),
}


class AutoCorteHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_static(self, filename: str, content_type: str) -> None:
        raw = (WEB_DIR / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def _is_local_request(self) -> bool:
        """Só aceita chamadas feitas pelo próprio painel (bloqueia outros sites abertos no navegador)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host", "") in hosts and (not origin or origin in {f"http://{h}" for h in hosts}):
            return True
        self._send_json({"error": "Origem não permitida"}, status=403)
        return False

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_media(self, path_parts: list[str]) -> None:
        if len(path_parts) != 3:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        prof_id, folder_name, filename = [urllib.parse.unquote(p) for p in path_parts]
        if ".." in folder_name or ".." in filename or "/" in filename or "\\" in filename:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        prof = get_profile(prof_id)
        target = (prof.output_dir / folder_name / filename).resolve()
        if not target.exists() or not str(target).startswith(str(prof.output_dir.resolve())):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        file_size = target.stat().st_size
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            start_str, end_str = range_header.replace("bytes=", "").split("-", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
            end = min(end, file_size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(target, "rb") as f:
                f.seek(start)
                self.wfile.write(f.read(length))
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        with open(target, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self) -> None:
        if not self._is_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        profile_id = (qs.get("profile_id") or [None])[0]

        try:
            if path in STATIC_FILES:
                self._send_static(*STATIC_FILES[path])
                return

            if path.startswith("/media/"):
                parts = [p for p in path[len("/media/") :].split("/") if p]
                self._serve_media(parts)
                return

            if path == "/api/profiles":
                self._send_json(
                    {
                        "active_profile_id": get_active_profile_id(),
                        "profiles": [p.to_dict() for p in list_profiles()],
                        "templates": list_niche_templates(),
                    }
                )
                return

            if path == "/api/clips":
                pid = profile_id or get_active_profile_id()
                self._send_json({"clips": _list_profile_clips(pid)})
                return

            if path == "/api/job/status":
                self._send_json(JOBS.status())
                return

            if path == "/api/agenda":
                pid = profile_id or get_active_profile_id()
                self._send_json(
                    {
                        "autopilot": get_autopilot_config(pid),
                        "items": list_agenda(pid),
                    }
                )
                return

            if path == "/api/accounts":
                prof = get_profile(profile_id)
                self._send_json(
                    {
                        "youtube": get_youtube_status(prof.credentials_dir),
                        "tiktok": get_tiktok_status(prof.credentials_dir),
                    }
                )
                return

            if path == "/api/accounts/tiktok/auth-url":
                prof = get_profile(profile_id)
                url = build_tiktok_auth_url(prof.credentials_dir)
                self._send_json({"url": url})
                return

            if path == "/api/settings/env":
                self._send_json(_get_env_status())
                return

            self._send_json({"error": "Rota não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        if not self._is_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()

            if path == "/api/profiles":
                prof = create_profile(body)
                self._send_json({"profile": prof.to_dict()})
                return

            if path == "/api/profiles/activate":
                prof = set_active_profile_id(str(body.get("profile_id", "")))
                self._send_json({"profile": prof.to_dict()})
                return

            if path == "/api/generate/auto":
                pid = body.get("profile_id") or get_active_profile_id()
                num = max(1, min(8, int(body.get("num_clips", 1) or 1)))
                ok = JOBS.start_job(
                    f"AutoCorte por Nicho ({num} corte(s))",
                    lambda log: [
                        c.folder_name for c in run_auto_niche_pipeline(profile_id=pid, num_clips=num, log=log)
                    ],
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/generate/url":
                pid = body.get("profile_id") or get_active_profile_id()
                url = str(body.get("url") or "").strip()
                num = max(1, min(8, int(body.get("num_clips", 2) or 2)))
                if not url:
                    self._send_json({"error": "URL do YouTube é obrigatória."}, status=400)
                    return
                ok = JOBS.start_job(
                    f"Corte por URL ({num} corte(s))",
                    lambda log: [
                        c.folder_name
                        for c in run_url_pipeline(youtube_url=url, profile_id=pid, num_clips=num, log=log)
                    ],
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/batch/week":
                pid = body.get("profile_id") or get_active_profile_id()
                days = max(1, min(21, int(body.get("days", 7) or 7)))
                times = body.get("daily_times") or ["12:00", "19:00"]
                plats = body.get("platforms") or ["youtube", "tiktok", "kwai"]
                ok = JOBS.start_job(
                    f"Lote Semanal ({days} dias)",
                    lambda log: run_weekly_batch(
                        profile_id=pid, days=days, daily_times=times, platforms=plats, log=log
                    ),
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/publish":
                pid = body.get("profile_id") or get_active_profile_id()
                folder = str(body.get("folder_name") or "")
                plats = list(body.get("platforms") or ["youtube"])
                res = publish_clip_now(folder_name=folder, platforms=plats, profile_id=pid)
                self._send_json({"results": res})
                return

            if path == "/api/agenda":
                pid = body.get("profile_id") or get_active_profile_id()
                item = schedule_existing_clip(
                    folder_name=str(body.get("folder_name") or ""),
                    scheduled_at_iso=str(body.get("scheduled_at") or ""),
                    platforms=list(body.get("platforms") or ["youtube"]),
                    profile_id=pid,
                )
                self._send_json({"item": item})
                return

            if path == "/api/autopilot":
                pid = body.get("profile_id") or get_active_profile_id()
                cfg = save_autopilot_config(body, profile_id=pid)
                self._send_json({"autopilot": cfg})
                return

            if path == "/api/accounts/youtube/connect":
                prof = get_profile(body.get("profile_id"))
                res = authorize_youtube(prof.credentials_dir)
                self._send_json(res)
                return

            if path == "/api/accounts/youtube/disconnect":
                prof = get_profile(body.get("profile_id"))
                disconnect_youtube(prof.credentials_dir)
                self._send_json({"ok": True})
                return

            if path == "/api/accounts/tiktok/complete":
                prof = get_profile(body.get("profile_id"))
                res = complete_tiktok_oauth_from_url(str(body.get("pasted_value") or ""), prof.credentials_dir)
                self._send_json({"ok": True, "display_name": res.get("display_name", "")})
                return

            if path == "/api/accounts/tiktok/disconnect":
                prof = get_profile(body.get("profile_id"))
                disconnect_tiktok(prof.credentials_dir)
                self._send_json({"ok": True})
                return

            if path == "/api/settings/env":
                _update_env_file(body)
                self._send_json(_get_env_status())
                return

            self._send_json({"error": "Rota POST não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_PUT(self) -> None:
        if not self._is_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path.startswith("/api/profiles/"):
                pid = urllib.parse.unquote(path[len("/api/profiles/") :])
                prof = update_profile(pid, body)
                self._send_json({"profile": prof.to_dict()})
                return
            self._send_json({"error": "Rota PUT não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_DELETE(self) -> None:
        if not self._is_local_request():
            return
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        profile_id = (qs.get("profile_id") or [None])[0]
        try:
            if path.startswith("/api/profiles/"):
                pid = urllib.parse.unquote(path[len("/api/profiles/") :])
                delete_profile(pid)
                self._send_json({"ok": True})
                return

            if path.startswith("/api/clips/"):
                folder = urllib.parse.unquote(path[len("/api/clips/") :])
                if folder in ("", ".", "..") or "/" in folder or "\\" in folder:
                    self._send_json({"error": "Nome de pasta inválido"}, status=400)
                    return
                prof = get_profile(profile_id)
                target = (prof.output_dir / folder).resolve()
                if target.exists() and str(target).startswith(str(prof.output_dir.resolve())):
                    shutil.rmtree(target)
                self._send_json({"ok": True})
                return

            if path.startswith("/api/agenda/"):
                item_id = urllib.parse.unquote(path[len("/api/agenda/") :])
                ok = delete_agenda_item(item_id, profile_id=profile_id)
                self._send_json({"ok": ok})
                return

            self._send_json({"error": "Rota DELETE não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def run_server(port: int | None = None, open_browser: bool = True) -> None:
    cfg = AppConfig.load()
    bind_port = int(port or cfg.web_port or 8780)
    worker = SchedulerWorker(interval_seconds=30, log=JOBS.add_log)
    worker.start()

    server = ThreadingHTTPServer(("127.0.0.1", bind_port), AutoCorteHandler)
    url = f"http://127.0.0.1:{bind_port}"
    print(f"✂️  AutoCorte IA Studio rodando em {url}", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        server.server_close()


if __name__ == "__main__":
    run_server()
