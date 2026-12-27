import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import scheduler
from src.generation_lock import GenerationBusy, single_generation
from web_app import AutoCorteHandler


class AgendadorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.prof = SimpleNamespace(id="t", name="t", agenda_path=root / "agenda.json",
                                    autopilot_path=root / "ap.json", output_dir=root)
        patcher = mock.patch.object(scheduler, "get_profile", return_value=self.prof)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _item(self, item_id, delta):
        return {"id": item_id, "mode": "auto_niche", "folder_name": "", "platforms": ["youtube"],
                "platform_states": {"youtube": {"status": "pending"}},
                "scheduled_at": (datetime.now() + delta).strftime("%Y-%m-%dT%H:%M")}

    def _run(self, items, **kwargs):
        self.prof.agenda_path.write_text(json.dumps(items))
        with mock.patch("src.pipeline.run_auto_niche_pipeline", **kwargs) as gen:
            scheduler.process_due_jobs_for_profile("t")
        return gen, json.loads(self.prof.agenda_path.read_text())

    def test_horario_antigo_nao_publica(self):
        gen, saved = self._run([self._item("a", timedelta(days=-1))])
        gen.assert_not_called()
        self.assertEqual(saved[0]["status"], "missed")

    def test_exclusao_durante_geracao_e_preservada(self):
        def gerar(**_):
            scheduler.delete_agenda_item("b", "t")
            raise RuntimeError("falhou")
        _, saved = self._run([self._item("a", timedelta(minutes=5)), self._item("b", timedelta(days=1))],
                             side_effect=gerar)
        self.assertEqual([i["id"] for i in saved], ["a"])
        self.assertEqual(saved[0]["attempts"], 1)


class LoteTests(unittest.TestCase):
    def test_segunda_geracao_e_recusada(self):
        @single_generation
        def segunda():
            return "rodou"

        @single_generation
        def primeira():
            with self.assertRaises(GenerationBusy):
                segunda()

        primeira()
        self.assertEqual(segunda(), "rodou")

    def test_lote_agenda_antes_de_falhar(self):
        prof = SimpleNamespace(id="t", name="t", emoji="", agenda_path=Path("nao_existe.json"))
        agendados = []

        def gerar(on_clip, **_):
            on_clip(SimpleNamespace(folder_name="c1", clip_plan=SimpleNamespace(title="c1")))
            raise RuntimeError("falhou no segundo corte")

        with mock.patch.object(scheduler, "get_profile", return_value=prof), \
             mock.patch.object(scheduler, "get_autopilot_config", return_value={}), \
             mock.patch.object(scheduler, "list_agenda", return_value=[]), \
             mock.patch.object(scheduler, "_remove_placeholders"), \
             mock.patch.object(scheduler, "schedule_existing_clip", side_effect=lambda **k: agendados.append(k)), \
             mock.patch("src.pipeline.run_auto_niche_pipeline", side_effect=gerar):
            with self.assertRaises(RuntimeError):
                scheduler.run_weekly_batch("t", days=1)
        self.assertEqual([a["folder_name"] for a in agendados], ["c1"])


class PainelTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), AutoCorteHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def _status(self, path, method="GET", headers=None):
        req = urllib.request.Request(self.base + path, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status
        except urllib.error.HTTPError as err:
            return err.code

    def test_arquivos_do_painel(self):
        for path in ("/", "/static/style.css", "/static/app.js"):
            self.assertEqual(self._status(path), 200)

    def test_bloqueia_outro_site(self):
        self.assertEqual(self._status("/api/settings/env", "POST", {"Origin": "https://exemplo.com"}), 403)
        self.assertEqual(self._status("/", headers={"Host": "exemplo.com"}), 403)

    def test_delete_sem_nome_nao_apaga_tudo(self):
        with mock.patch("web_app.shutil.rmtree") as rm:
            self.assertEqual(self._status("/api/clips/", "DELETE"), 400)
            self.assertEqual(self._status("/api/clips/%2E", "DELETE"), 400)
        rm.assert_not_called()
