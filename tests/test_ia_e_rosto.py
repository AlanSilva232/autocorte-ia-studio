import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from src import clip_selector, face_tracker
from src.config import AppConfig
from src.models import SourceVideo, TranscriptSegment
from src.profiles import ChannelProfile
from src.speaker import mouth_activity, pick_speaker_targets
from src.transcriber import split_transcript_for_llm

LONGO = [TranscriptSegment(start=i * 3, end=i * 3 + 3, text=f"fala numero {i} sobre o assunto de hoje.")
         for i in range(2400)]


def rosto(x, talk):
    return face_tracker.FaceBox(cx=x, cy=0.4, fw=0.1, fh=0.2, score=0.02, talk=talk)


class LongoTests(unittest.TestCase):
    def test_blocos_cobrem_tudo(self):
        blocos = split_transcript_for_llm(LONGO, video_duration=7200)
        texto = "\n".join(blocos)
        self.assertGreater(len(blocos), 1)
        self.assertTrue(all(len(b) <= 42000 for b in blocos))
        for seg in LONGO[20:2300]:
            self.assertIn(seg.text, texto)

    def test_escolhe_o_melhor_entre_blocos(self):
        respostas = []

        def ia(*_args, **_kwargs):
            n = len(respostas)
            respostas.append(n)
            inicio = 300 + n * 2000
            return json.dumps({"clips": [{"start_sec": inicio, "end_sec": inicio + 74,
                                          "viral_score": 60 + n * 10}]})

        config = AppConfig.load()
        config.gemini_api_key, config.llm_provider = "x", "gemini"
        perfil = ChannelProfile.from_dict({"id": "t", "name": "t"})
        video = SourceVideo(video_id="v", url="u", title="t", channel="c", duration=7200)
        with mock.patch.object(clip_selector, "_call_gemini", side_effect=ia):
            plano = clip_selector.select_viral_clips(video, perfil, LONGO, config)[0]
        self.assertGreater(len(respostas), 1)
        self.assertGreater(plano.start_sec, 2000)


class FalanteTests(unittest.TestCase):
    def test_segue_quem_fala_sem_piscar(self):
        cena = [[rosto(0.3, 8), rosto(0.7, 0)]] * 20 + [[rosto(0.3, 0), rosto(0.7, 8)]] * 20
        xs = [t.cx for t in pick_speaker_targets(cena)]
        self.assertEqual((xs[0], xs[-1]), (0.3, 0.7))
        self.assertEqual(sum(a != b for a, b in zip(xs, xs[1:])), 1)

    def test_um_rosto_ou_silencio_nao_muda_nada(self):
        self.assertEqual(pick_speaker_targets([[rosto(0.5, 9)]] * 5), [None] * 5)
        self.assertEqual(pick_speaker_targets([[rosto(0.3, 0), rosto(0.7, 0)]] * 5), [None] * 5)

    def test_movimento_so_da_boca(self):
        base = np.full((200, 200), 100, np.uint8)
        aberta = base.copy()
        aberta[118:128, 90:110] = 10
        self.assertGreater(mouth_activity(base, aberta, (100, 122, 30), 80), 2.0)
        self.assertEqual(mouth_activity(base, base, (100, 122, 30), 80), 0.0)

    def test_rastreamento_completo_sem_rostos(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
            for _ in range(60):
                out.write(np.zeros((360, 640, 3), np.uint8))
            out.release()
            self.assertEqual(len(face_tracker.analyze_video_tracking(path, allow_model_download=False)), 60)
