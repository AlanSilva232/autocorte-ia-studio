from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILES_DIR = ROOT_DIR / "profiles"
PROFILES_FILE = PROFILES_DIR / "profiles.json"
DEFAULT_PROFILE_ID = "podcasts_br"

_PROFILES_LOCK = threading.Lock()


NICHE_TEMPLATES: dict[str, dict[str, Any]] = {
    "podcasts": {
        "label": "Podcasts & Entrevistas BR",
        "emoji": "🎙️",
        "description": "Os momentos mais polêmicos, emocionantes e engraçados de podcasts e entrevistas brasileiras.",
        "search_queries": [
            "podcast brasil entrevista completa",
            "podcast conversa completa historia absurda",
            "entrevista podcast revelacao polemica brasil",
            "podcast bate papo completo 2025 2026",
            "podcast historias reais entrevista brasil",
        ],
        "clip_criteria": (
            "Priorize revelações surpreendentes, histórias reais envolventes, debates quentes, "
            "conselhos diretos ou momentos emocionantes/engraçados com gancho imediato nos primeiros 3 segundos."
        ),
        "caption_highlight_color": "#FFD447",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#cortes", "#podcast", "#cortesdepodcast", "#viral", "#shorts", "#tiktok"],
    },
    "financas": {
        "label": "Finanças, Negócios & Riqueza",
        "emoji": "💰",
        "description": "Cortes de alto impacto sobre dinheiro, empreendedorismo, vendas, investimentos e carreira.",
        "search_queries": [
            "podcast negocios empreendedorismo completo brasil",
            "entrevista financas investimentos riqueza podcast",
            "podcast vendas marketing digital estrategia completo",
            "como enriquecer negocios entrevista brasil",
        ],
        "clip_criteria": (
            "Priorize conselhos práticos contra-intuitivos sobre dinheiro, erros que deixam pessoas pobres, "
            "estratégias reais de negócios, bastidores de vendas e viradas de chave financeiras."
        ),
        "caption_highlight_color": "#22C55E",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#financas", "#negocios", "#empreendedorismo", "#dinheiro", "#cortes", "#shorts"],
    },
    "mentalidade": {
        "label": "Mentalidade, Psicologia & Estoicismo",
        "emoji": "🧠",
        "description": "Reflexões profundas sobre foco, disciplina, inteligência emocional, comportamento e superação.",
        "search_queries": [
            "podcast psicologia comportamento humano completo brasil",
            "entrevista disciplina foco mentalidade sucesso podcast",
            "palestra neurociencia habitos ansiedade completa",
            "podcast desenvolvimento pessoal relacionamento completo",
        ],
        "clip_criteria": (
            "Priorize verdades incômodas, explicações psicológicas que fazem o espectador se identificar na hora, "
            "lições práticas sobre disciplina/relacionamentos/ansiedade e frases marcantes."
        ),
        "caption_highlight_color": "#FACC15",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#mentalidade", "#psicologia", "#disciplina", "#desenvolvimentopessoal", "#shorts"],
    },
    "humor": {
        "label": "Humor, Stand-Up & Comédia",
        "emoji": "😂",
        "description": "Histórias hilárias, stand-up comedy, resenhas engraçadas e situações absurdas.",
        "search_queries": [
            "stand up comedy brasil show completo",
            "podcast comediantes historia engracada completo",
            "entrevista humorista resenha podcast brasil",
            "comedia stand up historias absurdas brasil",
        ],
        "clip_criteria": (
            "Priorize histórias engraçadas com começo, escalada cômica e punchline/risada forte no final. "
            "Nunca corte antes da piada principal terminar!"
        ),
        "caption_highlight_color": "#FB923C",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#humor", "#comedia", "#standup", "#engracado", "#cortes", "#shorts"],
    },
    "esportes": {
        "label": "Futebol, Esportes & Resenha",
        "emoji": "⚽",
        "description": "Resenhas de futebol, bastidores de vestiário, debates esportivos e histórias de craques.",
        "search_queries": [
            "podcast futebol resenha jogador entrevista completa",
            "debate futebol brasileiro polemica programa completo",
            "entrevista ex jogador bastidores vestiario podcast",
            "podcast esportes ufc lutas futebol brasil",
        ],
        "clip_criteria": (
            "Priorize histórias de bastidores de vestiário, opiniões fortes e polêmicas sobre clubes/jogadores, "
            "causos engraçados de atletas e análises diretas que geram debate nos comentários."
        ),
        "caption_highlight_color": "#38BDF8",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#futebol", "#esportes", "#resenha", "#cortesdefutebol", "#shorts"],
    },
    "tech": {
        "label": "Tecnologia, IA & Futuro",
        "emoji": "💻",
        "description": "Cortes sobre Inteligência Artificial, programação, startups, inovação e futuro do trabalho.",
        "search_queries": [
            "podcast inteligencia artificial tecnologia brasil completo",
            "entrevista programacao startups ia futuro trabalho",
            "podcast ciencia tecnologia inovacao brasil",
        ],
        "clip_criteria": (
            "Priorize previsões fortes sobre IA e futuro, demonstrações de impacto real na vida/trabalho, "
            "curiosidades tech impressionantes e explicações simples de temas complexos."
        ),
        "caption_highlight_color": "#60A5FA",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#tecnologia", "#inteligenciaartificial", "#ia", "#futuro", "#shorts"],
    },
    "curiosidades": {
        "label": "Curiosidades, Ciência & Mistérios",
        "emoji": "🔥",
        "description": "Fatos mente-explodindo sobre universo, história, ciência, crimes reais e mistérios.",
        "search_queries": [
            "podcast ciencia astronomia fisica universo completo brasil",
            "podcast historia misterios reais entrevista completa",
            "entrevista cientista curiosidades mundo podcast brasil",
        ],
        "clip_criteria": (
            "Priorize fatos chocantes, explicações fascinantes sobre espaço/história/corpo humano "
            "que prendem a curiosidade desde o primeiro segundo e fazem o público querer compartilhar."
        ),
        "caption_highlight_color": "#C084FC",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#curiosidades", "#ciencia", "#historia", "#misterio", "#shorts"],
    },
    "fe": {
        "label": "Fé, Reflexão & Pregações",
        "emoji": "🙏",
        "description": "Palavras fortes de fé, testemunhos impactantes, podcasts cristãos e reflexões de vida.",
        "search_queries": [
            "podcast cristao testemunho entrevista completa brasil",
            "pregacao mensagem de fe reflexao completa",
            "entrevista pastor testemunho emocionante podcast",
        ],
        "clip_criteria": (
            "Priorize testemunhos emocionantes, ensinamentos claros que tocam o coração, "
            "palavras de consolo/encorajamento e respostas sábias sobre fé e família."
        ),
        "caption_highlight_color": "#FDE047",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#fe", "#deus", "#reflexao", "#testemunho", "#shorts"],
    },
    "personalizado": {
        "label": "Personalizado / Livre",
        "emoji": "✨",
        "description": "Defina qualquer nicho que você quiser — o sistema busca e corta automaticamente.",
        "search_queries": [],
        "clip_criteria": (
            "Selecione os trechos com maior potencial viral no TikTok/Shorts: gancho imediato nos primeiros 3 segundos, "
            "ritmo dinâmico, história ou argumento completo e final marcante que estimula comentários."
        ),
        "caption_highlight_color": "#FFD447",
        "crop_mode": "smart_face",
        "show_top_headline": True,
        "default_hashtags": ["#cortes", "#viral", "#shorts", "#tiktok"],
    },
}


def slugify_profile_id(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned[:32] or "canal")


def build_auto_queries_for_custom_niche(niche_name: str, custom_description: str = "") -> list[str]:
    base = (niche_name or "").strip()
    if not base:
        return ["podcast entrevista completa brasil"]
    queries = [
        f"podcast {base} entrevista completa",
        f"{base} entrevista completa brasil",
        f"{base} debate conversa completa",
        f"melhores momentos {base} podcast",
    ]
    if custom_description.strip():
        words = [w for w in re.split(r"[\s,;]+", custom_description.strip()) if len(w) > 3][:4]
        if words:
            queries.append(f"podcast {' '.join(words)} completo")
    return queries


@dataclass
class ChannelProfile:
    id: str
    name: str
    niche_key: str = "podcasts"
    emoji: str = "🎙️"
    channel_handle: str = ""
    niche_description: str = ""
    search_queries: list[str] = field(default_factory=list)
    source_channels: list[str] = field(default_factory=list)
    clip_criteria: str = ""
    clip_min_seconds: int = 40
    clip_max_seconds: int = 88
    crop_mode: str = "smart_face"
    show_top_headline: bool = True
    intro_enabled: bool = True
    intro_voice: str = "pt-BR-AntonioNeural"
    caption_highlight_color: str = "#FFD447"
    default_hashtags: list[str] = field(default_factory=lambda: ["#cortes", "#viral", "#shorts"])
    language: str = "pt"

    @property
    def base_dir(self) -> Path:
        return PROFILES_DIR / self.id

    @property
    def output_dir(self) -> Path:
        return self.base_dir / "output"

    @property
    def cache_dir(self) -> Path:
        return self.base_dir / "cache"

    @property
    def credentials_dir(self) -> Path:
        return self.base_dir / "credentials"

    @property
    def agenda_path(self) -> Path:
        return self.output_dir / "agenda.json"

    @property
    def autopilot_path(self) -> Path:
        return self.output_dir / "piloto_config.json"

    @property
    def history_path(self) -> Path:
        return self.output_dir / "historico_videos.json"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.credentials_dir.mkdir(parents=True, exist_ok=True)

    def effective_search_queries(self) -> list[str]:
        if self.search_queries:
            return [q.strip() for q in self.search_queries if q.strip()]
        tpl = NICHE_TEMPLATES.get(self.niche_key) or {}
        tpl_queries = list(tpl.get("search_queries") or [])
        if tpl_queries:
            return tpl_queries
        return build_auto_queries_for_custom_niche(self.name, self.niche_description)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "niche_key": self.niche_key,
            "emoji": self.emoji,
            "channel_handle": self.channel_handle,
            "niche_description": self.niche_description,
            "search_queries": list(self.search_queries),
            "source_channels": list(self.source_channels),
            "clip_criteria": self.clip_criteria,
            "clip_min_seconds": int(self.clip_min_seconds),
            "clip_max_seconds": int(self.clip_max_seconds),
            "crop_mode": self.crop_mode,
            "show_top_headline": bool(self.show_top_headline),
            "intro_enabled": bool(self.intro_enabled),
            "intro_voice": self.intro_voice,
            "caption_highlight_color": self.caption_highlight_color,
            "default_hashtags": list(self.default_hashtags),
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelProfile":
        niche_key = str(data.get("niche_key") or "podcasts").strip().lower()
        tpl = NICHE_TEMPLATES.get(niche_key, NICHE_TEMPLATES["personalizado"])
        return cls(
            id=str(data.get("id") or DEFAULT_PROFILE_ID),
            name=str(data.get("name") or tpl["label"]),
            niche_key=niche_key,
            emoji=str(data.get("emoji") or tpl.get("emoji") or "🎬"),
            channel_handle=str(data.get("channel_handle") or ""),
            niche_description=str(data.get("niche_description") or tpl.get("description") or ""),
            search_queries=[str(q).strip() for q in (data.get("search_queries") or []) if str(q).strip()],
            source_channels=[str(c).strip() for c in (data.get("source_channels") or []) if str(c).strip()],
            clip_criteria=str(data.get("clip_criteria") or tpl.get("clip_criteria") or ""),
            clip_min_seconds=max(20, min(180, int(data.get("clip_min_seconds", 40) or 40))),
            clip_max_seconds=max(30, min(240, int(data.get("clip_max_seconds", 88) or 88))),
            crop_mode=str(data.get("crop_mode") or tpl.get("crop_mode") or "smart_face"),
            show_top_headline=bool(data.get("show_top_headline", tpl.get("show_top_headline", True))),
            intro_enabled=bool(data.get("intro_enabled", True)),
            intro_voice=str(data.get("intro_voice") or "pt-BR-AntonioNeural").strip(),
            caption_highlight_color=str(
                data.get("caption_highlight_color") or tpl.get("caption_highlight_color") or "#FFD447"
            ),
            default_hashtags=[
                str(h).strip()
                for h in (data.get("default_hashtags") or tpl.get("default_hashtags") or ["#cortes", "#shorts"])
                if str(h).strip()
            ],
            language=str(data.get("language") or "pt").strip().lower(),
        )


def _default_profile() -> ChannelProfile:
    tpl = NICHE_TEMPLATES["podcasts"]
    return ChannelProfile(
        id=DEFAULT_PROFILE_ID,
        name="Cortes Podcasts BR",
        niche_key="podcasts",
        emoji=tpl["emoji"],
        channel_handle="@cortespodcastsbr",
        niche_description=tpl["description"],
        search_queries=list(tpl["search_queries"]),
        source_channels=[],
        clip_criteria=tpl["clip_criteria"],
        clip_min_seconds=40,
        clip_max_seconds=88,
        crop_mode=tpl["crop_mode"],
        show_top_headline=tpl["show_top_headline"],
        caption_highlight_color=tpl["caption_highlight_color"],
        default_hashtags=list(tpl["default_hashtags"]),
        language="pt",
    )


def _load_store_unlocked() -> dict[str, Any]:
    if not PROFILES_FILE.exists():
        default_prof = _default_profile()
        default_prof.ensure_dirs()
        store = {
            "active_profile_id": default_prof.id,
            "profiles": [default_prof.to_dict()],
        }
        _save_store_unlocked(store)
        return store
    try:
        data = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not data.get("profiles"):
            raise ValueError("profiles.json inválido")
        return data
    except Exception:
        default_prof = _default_profile()
        default_prof.ensure_dirs()
        store = {
            "active_profile_id": default_prof.id,
            "profiles": [default_prof.to_dict()],
        }
        _save_store_unlocked(store)
        return store


def _save_store_unlocked(store: dict[str, Any]) -> None:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    PROFILES_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def list_profiles() -> list[ChannelProfile]:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        return [ChannelProfile.from_dict(item) for item in store.get("profiles", [])]


def get_active_profile_id() -> str:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        return str(store.get("active_profile_id") or DEFAULT_PROFILE_ID)


def set_active_profile_id(profile_id: str) -> ChannelProfile:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        for item in store.get("profiles", []):
            if item.get("id") == profile_id:
                store["active_profile_id"] = profile_id
                _save_store_unlocked(store)
                prof = ChannelProfile.from_dict(item)
                prof.ensure_dirs()
                return prof
        raise KeyError(f"Perfil não encontrado: {profile_id}")


def get_profile(profile_id: str | None = None) -> ChannelProfile:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        target = profile_id or store.get("active_profile_id") or DEFAULT_PROFILE_ID
        for item in store.get("profiles", []):
            if item.get("id") == target:
                prof = ChannelProfile.from_dict(item)
                prof.ensure_dirs()
                return prof
        # Fallback para primeiro perfil disponível
        first = ChannelProfile.from_dict(store["profiles"][0])
        first.ensure_dirs()
        return first


def create_profile(payload: dict[str, Any]) -> ChannelProfile:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        niche_key = str(payload.get("niche_key") or "podcasts").strip().lower()
        tpl = NICHE_TEMPLATES.get(niche_key, NICHE_TEMPLATES["personalizado"])

        name = str(payload.get("name") or tpl["label"]).strip()
        base_id = slugify_profile_id(payload.get("id") or name)
        existing_ids = {str(p.get("id")) for p in store.get("profiles", [])}
        final_id = base_id
        suffix = 2
        while final_id in existing_ids:
            final_id = f"{base_id}_{suffix}"
            suffix += 1

        raw_queries = payload.get("search_queries")
        if isinstance(raw_queries, str):
            queries = [q.strip() for q in raw_queries.splitlines() if q.strip()]
        elif isinstance(raw_queries, list):
            queries = [str(q).strip() for q in raw_queries if str(q).strip()]
        else:
            queries = []

        if not queries:
            queries = list(tpl.get("search_queries") or []) or build_auto_queries_for_custom_niche(
                name, str(payload.get("niche_description") or "")
            )

        raw_channels = payload.get("source_channels")
        if isinstance(raw_channels, str):
            channels = [c.strip() for c in re.split(r"[\n,]+", raw_channels) if c.strip()]
        elif isinstance(raw_channels, list):
            channels = [str(c).strip() for c in raw_channels if str(c).strip()]
        else:
            channels = []

        raw_tags = payload.get("default_hashtags")
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in re.split(r"[\s,]+", raw_tags) if t.strip()]
        elif isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        else:
            tags = list(tpl.get("default_hashtags") or ["#cortes", "#viral", "#shorts"])
        tags = [t if t.startswith("#") else f"#{t}" for t in tags]

        handle = str(payload.get("channel_handle") or "").strip()
        if handle and not handle.startswith("@"):
            handle = f"@{handle}"

        prof = ChannelProfile(
            id=final_id,
            name=name,
            niche_key=niche_key,
            emoji=str(payload.get("emoji") or tpl.get("emoji") or "🎬").strip(),
            channel_handle=handle,
            niche_description=str(payload.get("niche_description") or tpl.get("description") or "").strip(),
            search_queries=queries,
            source_channels=channels,
            clip_criteria=str(payload.get("clip_criteria") or tpl.get("clip_criteria") or "").strip(),
            clip_min_seconds=max(20, min(180, int(payload.get("clip_min_seconds", 40) or 40))),
            clip_max_seconds=max(30, min(240, int(payload.get("clip_max_seconds", 88) or 88))),
            crop_mode=str(payload.get("crop_mode") or tpl.get("crop_mode") or "smart_face").strip().lower(),
            show_top_headline=bool(payload.get("show_top_headline", tpl.get("show_top_headline", True))),
            caption_highlight_color=str(
                payload.get("caption_highlight_color") or tpl.get("caption_highlight_color") or "#FFD447"
            ).strip(),
            default_hashtags=tags,
            language=str(payload.get("language") or "pt").strip().lower(),
        )
        if prof.clip_max_seconds < prof.clip_min_seconds + 10:
            prof.clip_max_seconds = prof.clip_min_seconds + 20

        prof.ensure_dirs()
        store["profiles"].append(prof.to_dict())
        store["active_profile_id"] = prof.id
        _save_store_unlocked(store)
        return prof


def update_profile(profile_id: str, updates: dict[str, Any]) -> ChannelProfile:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        profiles = store.get("profiles", [])
        for idx, item in enumerate(profiles):
            if item.get("id") != profile_id:
                continue
            merged = dict(item)
            for key in (
                "name",
                "niche_key",
                "emoji",
                "channel_handle",
                "niche_description",
                "clip_criteria",
                "clip_min_seconds",
                "clip_max_seconds",
                "crop_mode",
                "show_top_headline",
                "intro_enabled",
                "intro_voice",
                "caption_highlight_color",
                "language",
            ):
                if key in updates and updates[key] is not None:
                    merged[key] = updates[key]

            if "search_queries" in updates:
                rq = updates["search_queries"]
                if isinstance(rq, str):
                    merged["search_queries"] = [q.strip() for q in rq.splitlines() if q.strip()]
                elif isinstance(rq, list):
                    merged["search_queries"] = [str(q).strip() for q in rq if str(q).strip()]

            if "source_channels" in updates:
                rc = updates["source_channels"]
                if isinstance(rc, str):
                    merged["source_channels"] = [c.strip() for c in re.split(r"[\n,]+", rc) if c.strip()]
                elif isinstance(rc, list):
                    merged["source_channels"] = [str(c).strip() for c in rc if str(c).strip()]

            if "default_hashtags" in updates:
                rt = updates["default_hashtags"]
                if isinstance(rt, str):
                    tags = [t.strip() for t in re.split(r"[\s,]+", rt) if t.strip()]
                elif isinstance(rt, list):
                    tags = [str(t).strip() for t in rt if str(t).strip()]
                else:
                    tags = []
                merged["default_hashtags"] = [t if t.startswith("#") else f"#{t}" for t in tags]

            prof = ChannelProfile.from_dict(merged)
            if prof.channel_handle and not prof.channel_handle.startswith("@"):
                prof.channel_handle = f"@{prof.channel_handle}"
            if prof.clip_max_seconds < prof.clip_min_seconds + 10:
                prof.clip_max_seconds = prof.clip_min_seconds + 20

            prof.ensure_dirs()
            profiles[idx] = prof.to_dict()
            _save_store_unlocked(store)
            return prof

        raise KeyError(f"Perfil não encontrado: {profile_id}")


def delete_profile(profile_id: str) -> None:
    with _PROFILES_LOCK:
        store = _load_store_unlocked()
        profiles = store.get("profiles", [])
        if len(profiles) <= 1:
            raise ValueError("Não é possível excluir o único canal existente.")
        remaining = [p for p in profiles if p.get("id") != profile_id]
        if len(remaining) == len(profiles):
            raise KeyError(f"Perfil não encontrado: {profile_id}")
        store["profiles"] = remaining
        if store.get("active_profile_id") == profile_id:
            store["active_profile_id"] = remaining[0]["id"]
        _save_store_unlocked(store)


def list_niche_templates() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for key, tpl in NICHE_TEMPLATES.items():
        out.append({"key": key, **tpl})
    return out
