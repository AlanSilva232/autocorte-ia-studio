from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "sim", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass
class AppConfig:
    # IA / LLM
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_whisper_model: str = "whisper-large-v3-turbo"

    # Vídeo 9:16
    video_width: int = 1080
    video_height: int = 1920
    video_fps: int = 30
    clip_min_seconds: int = 40
    clip_max_seconds: int = 88
    crop_mode: str = "smart_face"  # smart_face | split_blur | center
    show_top_headline: bool = True
    audio_normalize: bool = True
    trim_silences: bool = True
    intro_enabled: bool = True
    intro_voice: str = "pt-BR-AntonioNeural"
    intro_rate: str = "+8%"

    # Legendas dinâmicas estilo TikTok
    caption_words_per_chunk: int = 3
    caption_highlight_color: str = "#FFD447"
    caption_text_color: str = "#FFFFFF"
    caption_stroke_color: str = "#000000"
    caption_font_size: int = 74

    # Identidade do canal
    channel_name: str = "AutoCorte IA"
    channel_handle: str = ""

    # YouTube / yt-dlp
    ytdlp_cookies_from_browser: str = ""
    ytdlp_cookies_file: str = ""

    # Caminhos
    output_dir: Path = ROOT_DIR / "output"
    cache_dir: Path = ROOT_DIR / "tmp"

    # Painel Web
    web_port: int = 8780

    @classmethod
    def load(cls, env_path: Path | None = None) -> "AppConfig":
        load_dotenv(dotenv_path=env_path or (ROOT_DIR / ".env"), override=True)
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip(),
            video_width=_env_int("VIDEO_WIDTH", 1080),
            video_height=_env_int("VIDEO_HEIGHT", 1920),
            video_fps=_env_int("VIDEO_FPS", 30),
            clip_min_seconds=_env_int("CLIP_MIN_SECONDS", 40),
            clip_max_seconds=_env_int("CLIP_MAX_SECONDS", 88),
            crop_mode=os.getenv("CROP_MODE", "smart_face").strip().lower() or "smart_face",
            show_top_headline=_env_bool("SHOW_TOP_HEADLINE", True),
            audio_normalize=_env_bool("AUDIO_NORMALIZE", True),
            trim_silences=_env_bool("TRIM_SILENCES", True),
            intro_enabled=_env_bool("INTRO_ENABLED", True),
            intro_voice=os.getenv("INTRO_VOICE", "pt-BR-AntonioNeural").strip() or "pt-BR-AntonioNeural",
            intro_rate=os.getenv("INTRO_RATE", "+8%").strip() or "+8%",
            caption_words_per_chunk=_env_int("CAPTION_WORDS_PER_CHUNK", 3),
            caption_highlight_color=os.getenv("CAPTION_HIGHLIGHT_COLOR", "#FFD447").strip(),
            caption_text_color=os.getenv("CAPTION_TEXT_COLOR", "#FFFFFF").strip(),
            caption_stroke_color=os.getenv("CAPTION_STROKE_COLOR", "#000000").strip(),
            caption_font_size=_env_int("CAPTION_FONT_SIZE", 74),
            ytdlp_cookies_from_browser=os.getenv("YTDLP_COOKIES_FROM_BROWSER", "").strip(),
            ytdlp_cookies_file=os.getenv("YTDLP_COOKIES_FILE", "").strip(),
            output_dir=ROOT_DIR / os.getenv("OUTPUT_DIR", "output").strip(),
            cache_dir=ROOT_DIR / "tmp",
            web_port=_env_int("WEB_PORT", 8780),
        )

    def with_profile(self, profile: Any) -> "AppConfig":
        """Retorna uma cópia de AppConfig ajustada para o perfil/canal selecionado."""
        data = dict(self.__dict__)
        data["channel_name"] = getattr(profile, "name", self.channel_name)
        data["channel_handle"] = getattr(profile, "channel_handle", self.channel_handle)
        data["clip_min_seconds"] = int(getattr(profile, "clip_min_seconds", self.clip_min_seconds))
        data["clip_max_seconds"] = int(getattr(profile, "clip_max_seconds", self.clip_max_seconds))
        data["crop_mode"] = getattr(profile, "crop_mode", self.crop_mode) or self.crop_mode
        data["show_top_headline"] = bool(getattr(profile, "show_top_headline", self.show_top_headline))
        data["intro_enabled"] = bool(getattr(profile, "intro_enabled", self.intro_enabled))
        data["intro_voice"] = getattr(profile, "intro_voice", self.intro_voice) or self.intro_voice
        data["caption_highlight_color"] = (
            getattr(profile, "caption_highlight_color", self.caption_highlight_color)
            or self.caption_highlight_color
        )
        data["output_dir"] = Path(getattr(profile, "output_dir", self.output_dir))
        data["cache_dir"] = Path(getattr(profile, "cache_dir", self.cache_dir))
        return AppConfig(**data)
