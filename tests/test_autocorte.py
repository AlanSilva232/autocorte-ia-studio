from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from src import profiles as profiles_mod
from src.caption_renderer import (
    build_caption_overlays,
    export_srt,
    group_words_into_chunks,
    normalize_caption_words,
)
from src.clip_selector import (
    _anchor_start_by_quote,
    _compute_pacing_adjustment,
    _extract_json_block,
    _is_disclaimer_or_outro,
    _sanitize_error,
    _snap_to_segment_boundaries,
    select_viral_clips,
    validate_clip_words_ending,
)
from src.config import AppConfig
from src.face_tracker import FaceBox, _smooth_dual_flags, deduplicate_faces
from src.history import get_used_intervals, get_used_video_ids, intervals_overlap, record_generated_clip
from src.intro_generator import IntroBundle, _synth_whoosh_impact, _write_stereo_wav
from src.models import SourceVideo, TranscriptSegment, WordTiming
from src.transcriber import get_ffmpeg_exe, parse_vtt, parse_youtube_json3
from src.video_cutter import (
    compute_split_dual_rects,
    remap_words_for_keep_intervals,
    render_vertical_clip,
)
from src.video_discovery import extract_video_id, normalize_channel_videos_url
from web_app import AutoCorteHandler


class TestAutoCorteCore(unittest.TestCase):
    def test_extract_video_id_and_channel_norm(self) -> None:
        self.assertEqual(extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=10"), "dQw4w9WgXcQ")
        self.assertEqual(normalize_channel_videos_url("@podpah"), "https://www.youtube.com/@podpah/videos")

    def test_split_dual_rules_dedup_hysteresis_and_no_overlap(self) -> None:
        # 1) Deduplicação elimina detecção duplicada / torso abaixo do rosto
        dup_faces = [
            FaceBox(cx=0.30, cy=0.32, fw=0.14, fh=0.20, score=0.04),
            FaceBox(cx=0.31, cy=0.34, fw=0.13, fh=0.19, score=0.02),  # sobreposto
            FaceBox(cx=0.31, cy=0.60, fw=0.12, fh=0.16, score=0.01),  # torso abaixo do mesmo eixo
        ]
        self.assertEqual(len(deduplicate_faces(dup_faces)), 1)

        # 2) 2 pessoas ativas em lados opostos por >= 7 amostras -> split_dual permitido
        two_active = [
            FaceBox(cx=0.24, cy=0.35, fw=0.12, fh=0.18, score=0.02, activity=0.04),
            FaceBox(cx=0.76, cy=0.36, fw=0.12, fh=0.18, score=0.02, activity=0.03),
        ]
        # 2 pessoas onde APENAS 1 fala -> deve ficar em tela cheia (False)!
        only_one_talking = [
            FaceBox(cx=0.24, cy=0.35, fw=0.12, fh=0.18, score=0.02, activity=0.05),
            FaceBox(cx=0.76, cy=0.36, fw=0.12, fh=0.18, score=0.02, activity=0.001),
        ]
        # 4 pessoas em grade -> NUNCA split_dual!
        four_people = [
            FaceBox(cx=0.20, cy=0.25, fw=0.10, fh=0.15, score=0.02, activity=0.03),
            FaceBox(cx=0.80, cy=0.25, fw=0.10, fh=0.15, score=0.02, activity=0.03),
            FaceBox(cx=0.20, cy=0.68, fw=0.10, fh=0.15, score=0.02, activity=0.03),
            FaceBox(cx=0.80, cy=0.68, fw=0.10, fh=0.15, score=0.02, activity=0.03),
        ]
        one_person_center = [
            FaceBox(cx=0.50, cy=0.36, fw=0.22, fh=0.34, score=0.07, activity=0.05),
        ]

        seq = [two_active] * 8 + [one_person_center] * 4 + [two_active] * 8
        flags = _smooth_dual_flags(seq, enable_dual_split=True, min_dual_samples=7)
        self.assertEqual(flags[:8], [True] * 8)
        self.assertEqual(flags[8:12], [False] * 4)
        self.assertEqual(flags[12:], [True] * 8)

        # Apenas 1 falando -> tudo False (tela cheia no falante)
        self.assertEqual(_smooth_dual_flags([only_one_talking] * 10, enable_dual_split=True), [False] * 10)
        # 4 pessoas -> tudo False (nunca grade 3-4 painéis!)
        self.assertEqual(_smooth_dual_flags([four_people] * 10, enable_dual_split=True), [False] * 10)
        # Trecho curto (< 7 amostras / < 1.75s) -> histerese segura em False
        self.assertEqual(_smooth_dual_flags([two_active] * 4, enable_dual_split=True, min_dual_samples=7), [False] * 4)

        # 3) Retângulos do split_dual NUNCA se sobrepõem horizontalmente (zero duplicação!)
        top_r, bot_r = compute_split_dual_rects(1280, 720, left_x_norm=0.28, right_x_norm=0.72, out_w=1080, out_h=1920)
        self.assertLessEqual(top_r[2], bot_r[0])

    def test_sentence_ending_validation_pacing_and_caption_normalization(self) -> None:
        # 1) Validação pós-seleção corrige corte terminando no meio da frase ("eu não é ingratidão,")
        words = [
            WordTiming("Foi", 0.0, 0.4),
            WordTiming("a", 0.4, 0.6),
            WordTiming("melhor", 0.6, 1.0),
            WordTiming("decisão", 1.0, 1.5),
            WordTiming("da", 1.5, 1.7),
            WordTiming("minha", 1.7, 2.0),
            WordTiming("vida.", 2.0, 31.2),
            WordTiming("Eu", 31.6, 32.0),
            WordTiming("não", 32.0, 32.3),
            WordTiming("é", 32.3, 32.5),
            WordTiming("ingratidão,", 32.5, 33.1),
        ]
        clean_words, trim_end = validate_clip_words_ending(words, clip_duration=33.2, min_keep_sec=25.0)
        self.assertIsNotNone(trim_end)
        self.assertLess(trim_end, 32.0)
        self.assertEqual(clean_words[-1].word, "vida.")

        # 2) Ritmo penaliza excesso de estatísticas na 1ª metade vs entrega direta de 48s
        segs_stats = [
            TranscriptSegment(100.0, 140.0, "temos 10 milhões de inscritos e 50 por cento de visualizações e 200 mil seguidores e 5 milhões"),
            TranscriptSegment(140.0, 182.0, "por isso eu decidi morar fora do brasil"),
        ]
        segs_direct = [
            TranscriptSegment(200.0, 224.0, "eu decidi morar fora do brasil por segurança da família"),
            TranscriptSegment(224.0, 248.0, "foi uma virada completa na nossa rotina"),
        ]
        score_stats = _compute_pacing_adjustment(segs_stats, 100.0, 182.0, "Motivo de morar fora do Brasil", "Morar fora")
        score_direct = _compute_pacing_adjustment(segs_direct, 200.0, 248.0, "Motivo de morar fora do Brasil", "Morar fora")
        self.assertGreater(score_direct, score_stats)

        # 3) Normalização de números e expressões nas legendas + limpeza de ruídos
        raw_words = [
            WordTiming(">>", 0.0, 0.1),
            WordTiming("É", 0.1, 0.3),
            WordTiming("50", 0.3, 0.5),
            WordTiming("/", 0.5, 0.6),
            WordTiming("50", 0.6, 0.8),
            WordTiming("ou", 0.8, 1.0),
            WordTiming("80", 1.0, 1.2),
            WordTiming("por", 1.2, 1.4),
            WordTiming("cento", 1.4, 1.6),
            WordTiming("de", 1.6, 1.7),
            WordTiming("R$", 1.7, 1.9),
            WordTiming("2", 1.9, 2.1),
            WordTiming("milhões", 2.1, 2.5),
            WordTiming("[Música]", 2.5, 2.8),
        ]
        norm = [w.word for w in normalize_caption_words(raw_words)]
        self.assertIn("50/50", norm)
        self.assertIn("80%", norm)
        self.assertIn("R$2", norm)
        self.assertNotIn(">>", norm)
        self.assertNotIn("[Música]", norm)

        # 4) Sanitização de erro nunca vaza chave de API
        leaked = _sanitize_error("Erro com key=AIzaSySecret1234567890 e Bearer gsk_abcdef12345678", ("AIzaSySecret1234567890",))
        self.assertNotIn("AIzaSy", leaked)
        self.assertNotIn("gsk_abcdef", leaked)

        # 5) Remapeamento de palavras após remoção de silêncio
        remapped = remap_words_for_keep_intervals(
            [WordTiming("oi", 0.5, 0.8), WordTiming("tudo", 5.2, 5.6)],
            keep_intervals=[(0.0, 2.0), (5.0, 7.0)],
        )
        self.assertAlmostEqual(remapped[0].start, 0.5, places=2)
        self.assertAlmostEqual(remapped[1].start, 2.2, places=2)

    def test_parse_youtube_json3_and_vtt(self) -> None:
        sample_json3 = json.dumps(
            {
                "events": [
                    {
                        "tStartMs": 1000,
                        "dDurationMs": 2000,
                        "segs": [
                            {"utf8": "Esse ", "tOffsetMs": 0},
                            {"utf8": "segredo ", "tOffsetMs": 600},
                            {"utf8": "muda tudo", "tOffsetMs": 1200},
                        ],
                    }
                ]
            }
        )
        segs = parse_youtube_json3(sample_json3)
        self.assertEqual(len(segs), 1)
        self.assertIn("segredo", segs[0].text)
        self.assertGreaterEqual(len(segs[0].words), 3)

        sample_vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.500\n<b>Olá mundo viral</b>\n"
        vsegs = parse_vtt(sample_vtt)
        self.assertEqual(len(vsegs), 1)
        self.assertEqual(vsegs[0].text, "Olá mundo viral")

    def test_history_anti_repetition(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hpath = Path(td) / "historico.json"
            record_generated_clip(
                history_path=hpath,
                video_id="abc12345678",
                video_title="Podcast Ep 1",
                video_channel="PodTeste",
                video_url="https://youtube.com/watch?v=abc12345678",
                start_sec=100.0,
                end_sec=175.0,
                folder_name="2026_corte_1",
                clip_title="Corte 1",
            )
            self.assertIn("abc12345678", get_used_video_ids(hpath))
            used = get_used_intervals(hpath, "abc12345678")
            self.assertTrue(intervals_overlap(120.0, 190.0, used))
            self.assertFalse(intervals_overlap(300.0, 375.0, used))

    def test_clip_selector_json_and_fallback(self) -> None:
        raw = '```json\n{"clips": [{"start_sec": 30, "end_sec": 105, "title": "Teste"}]}\n```'
        parsed = _extract_json_block(raw)
        self.assertEqual(len(parsed["clips"]), 1)

        # Testa auto-reparo quando o LLM escreve timestamp MM:SS sem aspas no JSON
        broken_ts = '{\n  "clips": [\n    {\n      "start_sec": 12:34,\n      "end_sec": 13:52,\n      "title": "Teste"\n    }\n  ]\n}'
        repaired = _extract_json_block(broken_ts)
        self.assertEqual(repaired["clips"][0]["start_sec"], "12:34")
        self.assertEqual(repaired["clips"][0]["end_sec"], "13:52")

        # Testa re-ancoragem pela fala real (`opening_quote`) quando o LLM erra o timestamp
        anchor_segs = [
            TranscriptSegment(start=100.0, end=110.0, text="introducao normal da conversa"),
            TranscriptSegment(start=1450.0, end=1460.0, text="quando eu conversei com fidel castro ele me disse algo incrivel"),
            TranscriptSegment(start=7220.0, end=7250.0, text="declaracoes feitas pelos entrevistados sao de exclusiva responsabilidade deles"),
        ]
        fixed_start = _anchor_start_by_quote(
            raw_start=7215.0,
            opening_quote="quando eu conversei com fidel castro ele me disse",
            segments=anchor_segs,
            total_dur=7278.0,
        )
        self.assertAlmostEqual(fixed_start, 1450.0, delta=1.0)
        self.assertTrue(_is_disclaimer_or_outro(anchor_segs, 7215.0, 7278.0, total_dur=7278.0))

        segs = [
            TranscriptSegment(start=float(i * 5), end=float((i + 1) * 5), text=f"Frase numero {i}.")
            for i in range(40)
        ]
        s, e = _snap_to_segment_boundaries(21.0, 94.0, segs, min_sec=62, max_sec=88, video_duration=200.0)
        self.assertGreaterEqual(e - s, 60.0)
        self.assertLessEqual(e - s, 95.0)

        sv = SourceVideo(video_id="vid12345678", url="https://youtu.be/vid12345678", title="Entrevista Completa", duration=200.0)
        prof = profiles_mod.ChannelProfile(id="t1", name="Finanças", niche_key="financas")
        cfg = AppConfig(gemini_api_key="", groq_api_key="")
        plans = select_viral_clips(sv, prof, segs, cfg, num_clips=1)
        self.assertEqual(len(plans), 1)
        self.assertGreaterEqual(plans[0].duration, 60.0)

    def test_profiles_crud_isolated(self) -> None:
        orig_dir = profiles_mod.PROFILES_DIR
        orig_file = profiles_mod.PROFILES_FILE
        try:
            with tempfile.TemporaryDirectory() as td:
                profiles_mod.PROFILES_DIR = Path(td) / "profiles"
                profiles_mod.PROFILES_FILE = profiles_mod.PROFILES_DIR / "profiles.json"

                profs = profiles_mod.list_profiles()
                self.assertEqual(len(profs), 1)

                created = profiles_mod.create_profile(
                    {"niche_key": "financas", "name": "Cortes Riqueza", "source_channels": "@primo, @jota"}
                )
                self.assertEqual(created.niche_key, "financas")
                self.assertEqual(len(created.source_channels), 2)
                self.assertGreater(len(created.effective_search_queries()), 0)

                updated = profiles_mod.update_profile(created.id, {"clip_min_seconds": 65, "clip_max_seconds": 85})
                self.assertEqual(updated.clip_min_seconds, 65)
                profiles_mod.delete_profile(created.id)
                self.assertEqual(len(profiles_mod.list_profiles()), 1)
        finally:
            profiles_mod.PROFILES_DIR = orig_dir
            profiles_mod.PROFILES_FILE = orig_file

    def test_render_vertical_9_16_end_to_end(self) -> None:
        """Cria um vídeo 16:9 real com áudio + renderiza corte 9:16 1080x1920 com legendas e valida o MP4."""
        ffmpeg = get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            raw_mp4 = tdir / "input_16_9.mp4"
            out_mp4 = tdir / "video_final.mp4"
            srt_path = tdir / "legendas.srt"
            thumb_path = tdir / "thumb.jpg"

            # Gera vídeo 16:9 (640x360, 2s @ 25fps) + tom senoidal de áudio
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=2:size=640x360:rate=25",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(raw_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            words = [
                WordTiming("ESSE", 0.0, 0.4),
                WordTiming("CORTE", 0.4, 0.8),
                WordTiming("FICOU", 0.8, 1.2),
                WordTiming("ABSURDO!", 1.2, 1.9),
            ]
            cfg = AppConfig(
                video_width=1080,
                video_height=1920,
                crop_mode="smart_face",
                show_top_headline=True,
                channel_handle="@autocorteia",
                audio_normalize=True,
            )

            dur = render_vertical_clip(
                raw_clip_path=raw_mp4,
                output_mp4_path=out_mp4,
                srt_path=srt_path,
                thumb_path=thumb_path,
                words=words,
                hook_headline="TESTE VIRAL 9:16",
                config=cfg,
            )

            self.assertGreater(dur, 1.5)
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 20_000)
            self.assertTrue(srt_path.exists())
            self.assertIn("ABSURDO!", srt_path.read_text(encoding="utf-8"))
            self.assertTrue(thumb_path.exists())

            cap = cv2.VideoCapture(str(out_mp4))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            self.assertEqual((w, h), (1080, 1920))

    def test_render_vertical_with_viral_intro_end_to_end(self) -> None:
        """Valida concatenação de Intro Viral (áudio + whoosh + zoom + legenda gigante) + corte principal."""
        ffmpeg = get_ffmpeg_exe()
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            raw_mp4 = tdir / "input_16_9.mp4"
            intro_wav = tdir / "_intro_audio.wav"
            out_mp4 = tdir / "video_final.mp4"
            srt_path = tdir / "legendas.srt"
            thumb_path = tdir / "thumb.jpg"

            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=2:size=640x360:rate=25",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(raw_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Gera WAV de intro sintética de 1.5s com whoosh no final
            sr = 48000
            intro_samples = np.zeros(int(sr * 1.5), dtype=np.float32)
            sfx = _synth_whoosh_impact(sample_rate=sr, duration=0.28)
            intro_samples[-len(sfx):] = sfx
            _write_stereo_wav(intro_wav, intro_samples, sample_rate=sr)

            intro = IntroBundle(
                text="Olha o que ele falou sobre trabalhar em navios!",
                voice="pt-BR-AntonioNeural",
                audio_wav_path=intro_wav,
                duration=1.5,
                words=[
                    WordTiming("Olha", 0.0, 0.3),
                    WordTiming("o", 0.3, 0.45),
                    WordTiming("que", 0.45, 0.65),
                    WordTiming("ele", 0.65, 0.85),
                    WordTiming("falou!", 0.85, 1.3),
                ],
            )
            clip_words = [
                WordTiming("TRABALHAR", 0.1, 0.8),
                WordTiming("EM", 0.8, 1.1),
                WordTiming("NAVIOS", 1.1, 1.9),
            ]
            cfg = AppConfig(video_width=1080, video_height=1920, intro_enabled=True, audio_normalize=True)

            dur = render_vertical_clip(
                raw_clip_path=raw_mp4,
                output_mp4_path=out_mp4,
                srt_path=srt_path,
                thumb_path=thumb_path,
                words=clip_words,
                hook_headline="TRABALHAR EM NAVIOS",
                config=cfg,
                intro_bundle=intro,
            )

            self.assertGreaterEqual(dur, 3.2)
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 30_000)
            srt_text = srt_path.read_text(encoding="utf-8")
            self.assertIn("Olha", srt_text)
            self.assertIn("NAVIOS", srt_text)

    def test_web_app_endpoints(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), AutoCorteHandler)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                body = r.read().decode("utf-8")
                self.assertIn("AutoCorte IA Studio", body)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/profiles", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
                self.assertIn("profiles", data)
                self.assertIn("templates", data)
                self.assertGreaterEqual(len(data["templates"]), 8)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/settings/env", timeout=5) as r:
                env_data = json.loads(r.read().decode("utf-8"))
                self.assertIn("has_gemini", env_data)
                self.assertIn("has_groq", env_data)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
