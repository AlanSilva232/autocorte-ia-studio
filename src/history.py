from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


_HISTORY_LOCK = threading.Lock()


def load_history(history_path: Path) -> dict[str, Any]:
    with _HISTORY_LOCK:
        if not history_path.exists():
            return {"videos": {}}
        try:
            data = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("videos"), dict):
                return data
        except Exception:
            pass
        return {"videos": {}}


def save_history(history_path: Path, data: dict[str, Any]) -> None:
    with _HISTORY_LOCK:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_used_video_ids(history_path: Path) -> set[str]:
    data = load_history(history_path)
    return set(data.get("videos", {}).keys())


def get_used_intervals(history_path: Path, video_id: str) -> list[tuple[float, float]]:
    data = load_history(history_path)
    entry = data.get("videos", {}).get(video_id) or {}
    out: list[tuple[float, float]] = []
    for clip in entry.get("clips", []):
        try:
            out.append((float(clip["start_sec"]), float(clip["end_sec"])))
        except Exception:
            continue
    return out


def intervals_overlap(
    start_a: float,
    end_a: float,
    existing: list[tuple[float, float]],
    min_overlap_sec: float = 12.0,
) -> bool:
    for start_b, end_b in existing:
        overlap = min(end_a, end_b) - max(start_a, start_b)
        if overlap >= min_overlap_sec:
            return True
    return False


def record_generated_clip(
    history_path: Path,
    video_id: str,
    video_title: str,
    video_channel: str,
    video_url: str,
    start_sec: float,
    end_sec: float,
    folder_name: str,
    clip_title: str,
) -> None:
    with _HISTORY_LOCK:
        if history_path.exists():
            try:
                data = json.loads(history_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("videos"), dict):
                    data = {"videos": {}}
            except Exception:
                data = {"videos": {}}
        else:
            data = {"videos": {}}

        videos = data["videos"]
        entry = videos.get(video_id) or {
            "video_id": video_id,
            "title": video_title,
            "channel": video_channel,
            "url": video_url,
            "first_used_at": datetime.now().isoformat(timespec="seconds"),
            "clips": [],
        }
        entry["last_used_at"] = datetime.now().isoformat(timespec="seconds")
        entry["clips"].append(
            {
                "start_sec": round(float(start_sec), 2),
                "end_sec": round(float(end_sec), 2),
                "folder_name": folder_name,
                "clip_title": clip_title,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        videos[video_id] = entry
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
