import json
import unittest
from unittest import mock

from src import clip_selector
from src.clip_bounds import find_quote_start, find_sentence_end
from src.config import AppConfig
from src.models import SourceVideo, TranscriptSegment
from src.profiles import ChannelProfile

FRASE = "quando entrei naquele navio pela primeira vez"


def segmentos():
    segs = [TranscriptSegment(start=i * 3, end=i * 3 + 3, text=f"enchimento numero{i} sem ponto")
            for i in range(200)]
    segs[104] = TranscriptSegment(start=312, end=315, text=FRASE)
    segs[128] = TranscriptSegment(start=384, end=387, text="e foi assim que terminou.")
    return segs


class CorteTests(unittest.TestCase):
    def test_acha_inicio_exato(self):
        self.assertAlmostEqual(find_quote_start(segmentos(), FRASE, 300), 312, places=2)

    def test_frase_inexistente(self):
        self.assertIsNone(find_quote_start(segmentos(), "isto nunca foi dito por ninguem", 300))

    def test_prefere_fim_de_frase(self):
        self.assertAlmostEqual(find_sentence_end(segmentos(), 380, 374, 400), 387, places=2)

    def test_sem_pontuacao_nem_pausa(self):
        self.assertIsNone(find_sentence_end(segmentos()[:100], 100, 90, 120))

    def test_selecao_completa(self):
        resposta = json.dumps({"clips": [{"start_sec": 300, "end_sec": 374, "opening_quote": FRASE}]})
        config = AppConfig.load()
        config.gemini_api_key, config.llm_provider = "x", "gemini"
        perfil = ChannelProfile.from_dict({"id": "t", "name": "t", "clip_min_seconds": 62, "clip_max_seconds": 88})
        video = SourceVideo(video_id="v", url="u", title="t", channel="c", duration=600)
        with mock.patch.object(clip_selector, "_call_gemini", return_value=resposta):
            plano = clip_selector.select_viral_clips(video, perfil, segmentos(), config)[0]
        self.assertAlmostEqual(plano.start_sec, 311.85, places=2)
        self.assertAlmostEqual(plano.end_sec, 387.25, places=2)
