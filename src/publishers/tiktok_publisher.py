from __future__ import annotations

import json
import math
import os
import secrets
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CREDENTIALS_DIR = ROOT_DIR / "credentials"

TIKTOK_AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_INBOX_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
TIKTOK_DIRECT_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/video/init/"
TIKTOK_USER_INFO_URL = "https://open.tiktokapis.com/v2/user/info/"


def _get_tiktok_env() -> dict[str, str]:
    load_dotenv(dotenv_path=ROOT_DIR / ".env", override=True)
    return {
        "client_key": os.getenv("TIKTOK_CLIENT_KEY", "").strip(),
        "client_secret": os.getenv("TIKTOK_CLIENT_SECRET", "").strip(),
        "redirect_uri": os.getenv("TIKTOK_REDIRECT_URI", "https://example.com/oauth/tiktok/callback").strip(),
        "publish_mode": os.getenv("TIKTOK_PUBLISH_MODE", "inbox").strip().lower(),
        "privacy_level": os.getenv("TIKTOK_PRIVACY_LEVEL", "SELF_ONLY").strip().upper(),
    }


def _resolve_tt_paths(credentials_dir: Path | None = None) -> tuple[Path, Path, Path]:
    cdir = Path(credentials_dir) if credentials_dir is not None else CREDENTIALS_DIR
    return cdir, cdir / "tiktok_token.json", cdir / "tiktok_oauth_state.json"


def _load_token_data(credentials_dir: Path | None = None) -> dict[str, Any] | None:
    _cdir, token_path, _state_path = _resolve_tt_paths(credentials_dir)
    if not token_path.exists():
        return None
    try:
        return json.loads(token_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_token_data(data: dict[str, Any], credentials_dir: Path | None = None) -> None:
    cdir, token_path, _state_path = _resolve_tt_paths(credentials_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    token_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_tiktok_status(credentials_dir: Path | None = None) -> dict[str, Any]:
    env = _get_tiktok_env()
    has_keys = bool(env["client_key"] and env["client_secret"])
    token_data = _load_token_data(credentials_dir)
    connected = bool(token_data and token_data.get("access_token"))
    display_name = (token_data or {}).get("display_name", "")
    return {
        "has_keys": has_keys,
        "connected": connected,
        "display_name": display_name,
        "publish_mode": env["publish_mode"],
        "privacy_level": env["privacy_level"],
        "redirect_uri": env["redirect_uri"],
    }


def build_tiktok_auth_url(credentials_dir: Path | None = None) -> str:
    env = _get_tiktok_env()
    if not (env["client_key"] and env["client_secret"]):
        raise RuntimeError("Configure TIKTOK_CLIENT_KEY e TIKTOK_CLIENT_SECRET no arquivo .env.")
    state = secrets.token_urlsafe(24)
    cdir, _token_path, state_path = _resolve_tt_paths(credentials_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"state": state, "created_at": time.time()}), encoding="utf-8")

    scopes = "user.info.basic,video.upload,video.publish" if env["publish_mode"] == "direct" else "user.info.basic,video.upload"
    params = {
        "client_key": env["client_key"],
        "scope": scopes,
        "response_type": "code",
        "redirect_uri": env["redirect_uri"],
        "state": state,
    }
    return f"{TIKTOK_AUTH_URL}?{urllib.parse.urlencode(params)}"


def complete_tiktok_oauth(code: str, state: str, credentials_dir: Path | None = None) -> dict[str, Any]:
    env = _get_tiktok_env()
    _cdir, _token_path, state_path = _resolve_tt_paths(credentials_dir)
    if state_path.exists():
        saved_state = json.loads(state_path.read_text(encoding="utf-8")).get("state")
        if saved_state and state and state != saved_state:
            raise RuntimeError("Estado OAuth inválido (CSRF mismatch). Tente conectar novamente.")

    resp = requests.post(
        TIKTOK_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": env["client_key"],
            "client_secret": env["client_secret"],
            "code": code,
            "grant_type": "authorization_code",
            "redirect_uri": env["redirect_uri"],
        },
        timeout=30,
    )
    resp.raise_for_status()
    token_data = resp.json()
    if "access_token" not in token_data:
        raise RuntimeError(f"TikTok não retornou access_token: {token_data}")

    token_data["expires_at"] = time.time() + int(token_data.get("expires_in", 86400)) - 120
    token_data["display_name"] = _fetch_display_name(token_data["access_token"])
    _save_token_data(token_data, credentials_dir=credentials_dir)
    return token_data


def complete_tiktok_oauth_from_url(pasted_value: str, credentials_dir: Path | None = None) -> dict[str, Any]:
    raw = (pasted_value or "").strip()
    if not raw:
        raise ValueError("Cole a URL completa que abriu após autorizar no TikTok.")
    if "code=" in raw:
        parsed = urllib.parse.urlparse(raw)
        qs = urllib.parse.parse_qs(parsed.query)
        code = (qs.get("code") or [""])[0]
        state = (qs.get("state") or [""])[0]
        err = (qs.get("error_description") or qs.get("error") or [""])[0]
        if err:
            raise RuntimeError(f"TikTok retornou erro: {err}")
        if not code:
            raise ValueError("Parâmetro 'code' não encontrado na URL colada.")
        return complete_tiktok_oauth(code=code, state=state, credentials_dir=credentials_dir)
    _cdir, _token_path, state_path = _resolve_tt_paths(credentials_dir)
    saved_state = ""
    if state_path.exists():
        saved_state = json.loads(state_path.read_text(encoding="utf-8")).get("state", "")
    return complete_tiktok_oauth(code=raw, state=saved_state, credentials_dir=credentials_dir)


def _fetch_display_name(access_token: str) -> str:
    try:
        r = requests.get(
            TIKTOK_USER_INFO_URL,
            params={"fields": "display_name"},
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        if r.ok:
            return r.json().get("data", {}).get("user", {}).get("display_name", "")
    except Exception:
        pass
    return ""


def _ensure_valid_access_token(credentials_dir: Path | None = None) -> str:
    env = _get_tiktok_env()
    token_data = _load_token_data(credentials_dir)
    if not token_data or not token_data.get("access_token"):
        raise RuntimeError("Conta do TikTok não conectada. Conecte pela aba Contas Conectadas no painel.")

    if time.time() < float(token_data.get("expires_at", 0)):
        return str(token_data["access_token"])

    refresh_token = token_data.get("refresh_token")
    if not refresh_token:
        return str(token_data["access_token"])

    resp = requests.post(
        TIKTOK_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": env["client_key"],
            "client_secret": env["client_secret"],
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=30,
    )
    resp.raise_for_status()
    new_data = resp.json()
    if "access_token" not in new_data:
        raise RuntimeError(f"Falha ao renovar token do TikTok: {new_data}")
    new_data["expires_at"] = time.time() + int(new_data.get("expires_in", 86400)) - 120
    new_data["display_name"] = token_data.get("display_name") or _fetch_display_name(new_data["access_token"])
    _save_token_data(new_data, credentials_dir=credentials_dir)
    return str(new_data["access_token"])


def disconnect_tiktok(credentials_dir: Path | None = None) -> None:
    _cdir, token_path, state_path = _resolve_tt_paths(credentials_dir)
    for p in (token_path, state_path):
        if p.exists():
            p.unlink()


def upload_to_tiktok(
    video_path: Path,
    title: str,
    hashtags: list[str] | None = None,
    credentials_dir: Path | None = None,
) -> dict[str, Any]:
    """Envia o corte 9:16 para o TikTok (modo inbox/rascunhos ou direct)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

    env = _get_tiktok_env()
    access_token = _ensure_valid_access_token(credentials_dir)
    video_size = video_path.stat().st_size
    chunk_size = min(video_size, 10 * 1024 * 1024)
    total_chunks = max(1, math.ceil(video_size / chunk_size))

    hash_str = " ".join(h if h.startswith("#") else f"#{h}" for h in (hashtags or ["#cortes", "#tiktok"]))
    caption = f"{(title or 'Corte Viral').strip()} {hash_str}".strip()[:2200]

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
    }

    if env["publish_mode"] == "direct":
        init_url = TIKTOK_DIRECT_INIT_URL
        body = {
            "post_info": {
                "title": caption,
                "privacy_level": env["privacy_level"],
                "disable_duet": False,
                "disable_comment": False,
                "disable_stitch": False,
            },
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": video_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            },
        }
    else:
        init_url = TIKTOK_INBOX_INIT_URL
        body = {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": video_size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            }
        }

    init_resp = requests.post(init_url, headers=headers, json=body, timeout=30)
    init_resp.raise_for_status()
    init_data = init_resp.json()
    err = init_data.get("error") or {}
    if err.get("code") and err.get("code") != "ok":
        raise RuntimeError(f"Erro TikTok init: {err}")

    upload_url = init_data["data"]["upload_url"]
    publish_id = init_data["data"].get("publish_id", "")

    with open(video_path, "rb") as f:
        offset = 0
        while offset < video_size:
            data = f.read(chunk_size)
            if not data:
                break
            end = offset + len(data) - 1
            put_resp = requests.put(
                upload_url,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(data)),
                    "Content-Range": f"bytes {offset}-{end}/{video_size}",
                },
                data=data,
                timeout=120,
            )
            put_resp.raise_for_status()
            offset = end + 1

    return {
        "ok": True,
        "publish_id": publish_id,
        "mode": env["publish_mode"],
        "caption": caption,
    }
