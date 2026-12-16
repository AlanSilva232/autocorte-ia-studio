from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class WordTiming:
    word: str
    start: float
    end: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WordTiming":
        return cls(
            word=str(data.get("word", "")).strip(),
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
        )


@dataclass
class CaptionChunk:
    words: list[WordTiming]
    start: float
    end: float


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)


@dataclass
class SourceVideo:
    video_id: str
    url: str
    title: str
    channel: str = ""
    channel_url: str = ""
    duration: float = 0.0
    view_count: int = 0
    upload_date: str = ""
    thumbnail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "url": self.url,
            "title": self.title,
            "channel": self.channel,
            "channel_url": self.channel_url,
            "duration": round(float(self.duration), 2),
            "view_count": int(self.view_count),
            "upload_date": self.upload_date,
            "thumbnail": self.thumbnail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SourceVideo":
        return cls(
            video_id=str(data.get("video_id", "")),
            url=str(data.get("url", "")),
            title=str(data.get("title", "")),
            channel=str(data.get("channel", "")),
            channel_url=str(data.get("channel_url", "")),
            duration=float(data.get("duration", 0.0) or 0.0),
            view_count=int(data.get("view_count", 0) or 0),
            upload_date=str(data.get("upload_date", "")),
            thumbnail=str(data.get("thumbnail", "")),
        )


@dataclass
class ViralClipPlan:
    start_sec: float
    end_sec: float
    viral_score: int
    reason: str
    hook_headline: str
    title: str
    description: str
    hashtags: list[str] = field(default_factory=list)
    intro_hook: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end_sec) - float(self.start_sec))

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_sec": round(float(self.start_sec), 2),
            "end_sec": round(float(self.end_sec), 2),
            "duration": round(self.duration, 2),
            "viral_score": int(self.viral_score),
            "reason": self.reason,
            "hook_headline": self.hook_headline,
            "intro_hook": self.intro_hook,
            "title": self.title,
            "description": self.description,
            "hashtags": list(self.hashtags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ViralClipPlan":
        return cls(
            start_sec=float(data.get("start_sec", 0.0)),
            end_sec=float(data.get("end_sec", 65.0)),
            viral_score=int(data.get("viral_score", 80)),
            reason=str(data.get("reason", "")),
            hook_headline=str(data.get("hook_headline", "")),
            intro_hook=str(data.get("intro_hook", "")),
            title=str(data.get("title", "Corte Viral")),
            description=str(data.get("description", "")),
            hashtags=[str(h) for h in (data.get("hashtags") or []) if str(h).strip()],
        )


@dataclass
class GeneratedClip:
    folder_name: str
    folder_path: Path
    video_path: Path
    srt_path: Path
    meta_path: Path
    thumb_path: Path | None
    source_video: SourceVideo
    clip_plan: ViralClipPlan
    duration: float
