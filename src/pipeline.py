from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from src.clip_selector import select_viral_clips, validate_clip_words_ending
from src.config import AppConfig
from src.generation_lock import single_generation
from src.history import get_used_intervals, record_generated_clip
from src.intro_generator import generate_intro_bundle
from src.models import GeneratedClip, SourceVideo, TranscriptSegment, ViralClipPlan
from src.profiles import ChannelProfile, get_profile
from src.publishers.kwai_packager import prepare_kwai_package
from src.transcriber import extract_clip_word_timings, get_full_transcript
from src.video_cutter import _reencode_cut, download_video_segment, render_vertical_clip, trim_long_silences
from src.video_discovery import discover_candidate_videos, get_video_info


def _slugify(text: str, max_len: int = 38) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "corte").lower()).strip("_")
    return (cleaned[:max_len] or "corte").strip("_")


def _process_single_clip(
    source_video: SourceVideo,
    plan: ViralClipPlan,
    full_segments: list[TranscriptSegment],
    profile: ChannelProfile,
    config: AppConfig,
    clip_index: int,
    total_clips: int,
    log: Callable[[str], None],
) -> GeneratedClip:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{ts}_{_slugify(plan.title)}_{clip_index}"
    folder_path = profile.output_dir / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)

    raw_clip_path = folder_path / "_raw_clip.mp4"
    final_mp4 = folder_path / "video_final.mp4"
    srt_path = folder_path / "legendas.srt"
    thumb_path = folder_path / "thumb.jpg"
    meta_path = folder_path / "clip_meta.json"

    log(
        f"✂️ Corte {clip_index}/{total_clips}: \"{plan.title}\" "
        f"({int(plan.start_sec)}s → {int(plan.end_sec)}s | Score viral {plan.viral_score}/100)"
    )

    download_video_segment(
        video_url=source_video.url,
        video_id=source_video.video_id,
        start_sec=plan.start_sec,
        end_sec=plan.end_sec,
        out_path=raw_clip_path,
        cache_dir=profile.cache_dir,
        config=config,
        log=log,
    )

    words = extract_clip_word_timings(
        clip_media_path=raw_clip_path,
        start_sec=plan.start_sec,
        end_sec=plan.end_sec,
        full_segments=full_segments,
        config=config,
        language=profile.language,
        log=log,
    )

    temp_files: list[Path] = [raw_clip_path]
    working_clip_path = raw_clip_path

    # Validação pós-seleção: garante que o corte não termine no meio de uma frase incompleta
    words, trim_end_sec = validate_clip_words_ending(
        words=words,
        clip_duration=max(1.0, plan.end_sec - plan.start_sec),
        min_keep_sec=max(25.0, float(min(profile.clip_min_seconds, 38))),
    )
    if trim_end_sec is not None and trim_end_sec < (plan.end_sec - plan.start_sec) - 0.35:
        clean_end_path = folder_path / "_raw_clip_clean_end.mp4"
        try:
            _reencode_cut(working_clip_path, clean_end_path, start_offset=0.0, duration=trim_end_sec)
            working_clip_path = clean_end_path
            temp_files.append(clean_end_path)
            plan.end_sec = round(plan.start_sec + trim_end_sec, 2)
            log(f"✂️ Fechamento ajustado automaticamente para fim de frase completa ({trim_end_sec:.1f}s).")
        except Exception as exc:
            log(f"⚠️ Não foi possível aparar o fechamento ({exc}); seguindo com o trecho original.")

    # Jump cuts suaves em pausas longas de silêncio (ritmo mais ágil)
    if config.trim_silences:
        trimmed_path, words = trim_long_silences(working_clip_path, words, log=log)
        if trimmed_path != working_clip_path:
            working_clip_path = trimmed_path
            temp_files.append(trimmed_path)

    intro_bundle = None
    if config.intro_enabled and plan.intro_hook:
        try:
            intro_bundle = generate_intro_bundle(
                intro_text=plan.intro_hook,
                work_dir=folder_path,
                config=config,
                log=log,
            )
            if intro_bundle:
                temp_files.append(intro_bundle.audio_wav_path)
        except Exception as exc:
            log(f"⚠️ Aviso ao gerar voz da intro ({exc}); seguindo sem intro.")
            intro_bundle = None

    duration = render_vertical_clip(
        raw_clip_path=working_clip_path,
        output_mp4_path=final_mp4,
        srt_path=srt_path,
        thumb_path=thumb_path,
        words=words,
        hook_headline=plan.hook_headline,
        config=config,
        intro_bundle=intro_bundle,
        log=log,
    )

    # Remove arquivos temporários para economizar disco
    for tmp_f in temp_files:
        if tmp_f and tmp_f.exists():
            try:
                tmp_f.unlink()
            except OSError:
                pass

    meta_payload: dict[str, Any] = {
        "folder_name": folder_name,
        "profile_id": profile.id,
        "profile_name": profile.name,
        "niche_key": profile.niche_key,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration": duration,
        "title": plan.title,
        "description": plan.description,
        "hashtags": plan.hashtags,
        "hook_headline": plan.hook_headline,
        "intro_hook": plan.intro_hook,
        "viral_score": plan.viral_score,
        "reason": plan.reason,
        "start_sec": plan.start_sec,
        "end_sec": plan.end_sec,
        "source_video": source_video.to_dict(),
    }
    meta_path.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Já deixa o pacote de texto pronto para Kwai / TikTok 1-clique
    try:
        prepare_kwai_package(
            video_path=final_mp4,
            title=plan.title,
            description=plan.description,
            hashtags=plan.hashtags,
        )
    except Exception:
        pass

    record_generated_clip(
        history_path=profile.history_path,
        video_id=source_video.video_id,
        video_title=source_video.title,
        video_channel=source_video.channel,
        video_url=source_video.url,
        start_sec=plan.start_sec,
        end_sec=plan.end_sec,
        folder_name=folder_name,
        clip_title=plan.title,
    )

    return GeneratedClip(
        folder_name=folder_name,
        folder_path=folder_path,
        video_path=final_mp4,
        srt_path=srt_path,
        meta_path=meta_path,
        thumb_path=thumb_path if thumb_path.exists() else None,
        source_video=source_video,
        clip_plan=plan,
        duration=duration,
    )


@single_generation
def run_url_pipeline(
    youtube_url: str,
    profile_id: str | None = None,
    num_clips: int = 1,
    config: AppConfig | None = None,
    log: Callable[[str], None] | None = None,
) -> list[GeneratedClip]:
    """Gera de 1 a N cortes 9:16 virais a partir de uma URL específica do YouTube."""
    emit = log or (lambda _m: None)
    prof = get_profile(profile_id)
    prof.ensure_dirs()
    cfg = (config or AppConfig.load()).with_profile(prof)

    emit(f"🔍 Lendo metadados do vídeo: {youtube_url}")
    source_video = get_video_info(youtube_url, cfg)
    emit(f"📺 Vídeo: {source_video.title} ({source_video.channel or 'YouTube'})")

    segments = get_full_transcript(
        video_url=source_video.url,
        video_id=source_video.video_id,
        cache_dir=prof.cache_dir,
        config=cfg,
        language=prof.language,
        log=emit,
    )
    used_intervals = get_used_intervals(prof.history_path, source_video.video_id)
    plans = select_viral_clips(
        source_video=source_video,
        profile=prof,
        segments=segments,
        config=cfg,
        num_clips=num_clips,
        used_intervals=used_intervals,
        log=emit,
    )

    results: list[GeneratedClip] = []
    for idx, plan in enumerate(plans, start=1):
        clip = _process_single_clip(
            source_video=source_video,
            plan=plan,
            full_segments=segments,
            profile=prof,
            config=cfg,
            clip_index=idx,
            total_clips=len(plans),
            log=emit,
        )
        results.append(clip)
    return results


@single_generation
def run_auto_niche_pipeline(
    profile_id: str | None = None,
    num_clips: int = 1,
    max_clips_per_video: int = 2,
    config: AppConfig | None = None,
    log: Callable[[str], None] | None = None,
    on_clip: Callable[[GeneratedClip], None] | None = None,
) -> list[GeneratedClip]:
    """
    Modo 100% Automático por Nicho:
      1) Descobre vídeos em alta do nicho do canal (pulando vídeos já cortados)
      2) Obtém transcrição + seleciona os melhores momentos virais (40s-88s) com IA
      3) Corta, faz Face Tracking 9:16, aplica legendas estilo TikTok e salva pronto para postar!
    """
    emit = log or (lambda _m: None)
    prof = get_profile(profile_id)
    prof.ensure_dirs()
    cfg = (config or AppConfig.load()).with_profile(prof)

    target_total = max(1, int(num_clips))
    emit(f"🚀 Iniciando AutoCorte por Nicho: {prof.emoji} {prof.name} (meta: {target_total} corte(s))")

    candidates = discover_candidate_videos(
        profile=prof,
        config=cfg,
        max_candidates=max(10, target_total * 3),
        log=emit,
    )
    if not candidates:
        raise RuntimeError(
            f"Nenhum vídeo inédito encontrado para o nicho '{prof.name}'. "
            "Tente adicionar novas palavras-chave ou canais favoritos nas configurações do canal."
        )

    generated: list[GeneratedClip] = []
    errors: list[str] = []

    for cand in candidates:
        if len(generated) >= target_total:
            break
        remaining = target_total - len(generated)
        clips_from_this = min(remaining, max(1, int(max_clips_per_video)))
        emit(f"🎯 Testando vídeo candidato: {cand.title} ({cand.channel or 'YouTube'})")
        try:
            full_info = cand if cand.duration > 0 else get_video_info(cand.url, cfg)
            segments = get_full_transcript(
                video_url=full_info.url,
                video_id=full_info.video_id,
                cache_dir=prof.cache_dir,
                config=cfg,
                language=prof.language,
                log=emit,
            )
            used_intervals = get_used_intervals(prof.history_path, full_info.video_id)
            plans = select_viral_clips(
                source_video=full_info,
                profile=prof,
                segments=segments,
                config=cfg,
                num_clips=clips_from_this,
                used_intervals=used_intervals,
                log=emit,
            )
            for idx, plan in enumerate(plans, start=1):
                clip = _process_single_clip(
                    source_video=full_info,
                    plan=plan,
                    full_segments=segments,
                    profile=prof,
                    config=cfg,
                    clip_index=len(generated) + 1,
                    total_clips=target_total,
                    log=emit,
                )
                generated.append(clip)
                if on_clip:
                    try:
                        on_clip(clip)
                    except Exception as exc:
                        emit(f"⚠️ Corte gerado, mas houve erro ao agendar: {exc}")
                if len(generated) >= target_total:
                    break
        except Exception as exc:
            errors.append(f"{cand.title[:45]}: {exc}")
            emit(f"⚠️ Pulando vídeo ({exc}) — tentando próximo candidato...")
            continue

    if not generated:
        detail = " | ".join(errors[:3])
        raise RuntimeError(f"Não foi possível gerar cortes dos candidatos encontrados. Detalhes: {detail}")

    emit(f"🎉 Concluído! {len(generated)} corte(s) 9:16 gerado(s) com sucesso!")
    return generated
