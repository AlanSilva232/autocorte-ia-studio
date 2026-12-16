from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import threading
import urllib.parse
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, AppConfig
from src.pipeline import run_auto_niche_pipeline, run_url_pipeline
from src.profiles import (
    create_profile,
    delete_profile,
    get_active_profile_id,
    get_profile,
    list_niche_templates,
    list_profiles,
    set_active_profile_id,
    update_profile,
)
from src.publishers.tiktok_publisher import (
    build_tiktok_auth_url,
    complete_tiktok_oauth_from_url,
    disconnect_tiktok,
    get_tiktok_status,
)
from src.publishers.youtube_publisher import (
    authorize_youtube,
    disconnect_youtube,
    get_youtube_status,
)
from src.scheduler import (
    SchedulerWorker,
    delete_agenda_item,
    get_autopilot_config,
    list_agenda,
    publish_clip_now,
    run_weekly_batch,
    save_autopilot_config,
    schedule_existing_clip,
)


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.kind = ""
        self.started_at = ""
        self.finished_at = ""
        self.error = ""
        self.result: Any = None
        self.logs: list[str] = []

    def add_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{ts}] {msg}")
            if len(self.logs) > 250:
                self.logs = self.logs[-250:]

    def start_job(self, kind: str, fn) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.kind = kind
            self.started_at = datetime.now().isoformat(timespec="seconds")
            self.finished_at = ""
            self.error = ""
            self.result = None
            self.logs = []

        def runner() -> None:
            try:
                res = fn(self.add_log)
                with self._lock:
                    self.result = res
            except Exception as exc:
                self.add_log(f"❌ Erro: {exc}")
                with self._lock:
                    self.error = str(exc)
            finally:
                with self._lock:
                    self.running = False
                    self.finished_at = datetime.now().isoformat(timespec="seconds")

        threading.Thread(target=runner, daemon=True).start()
        return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "kind": self.kind,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "result": self.result,
                "logs": list(self.logs),
            }


JOBS = JobManager()


def _list_profile_clips(profile_id: str) -> list[dict[str, Any]]:
    prof = get_profile(profile_id)
    if not prof.output_dir.exists():
        return []

    clips: list[dict[str, Any]] = []
    for folder in sorted(prof.output_dir.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        mp4 = folder / "video_final.mp4"
        if not mp4.exists() or mp4.stat().st_size < 10_000:
            continue
        meta: dict[str, Any] = {
            "folder_name": folder.name,
            "title": folder.name,
            "description": "",
            "hashtags": list(prof.default_hashtags),
            "hook_headline": "",
            "viral_score": 85,
            "reason": "",
            "duration": 0.0,
            "created_at": datetime.fromtimestamp(mp4.stat().st_mtime).isoformat(timespec="seconds"),
            "source_video": {},
        }
        meta_path = folder / "clip_meta.json"
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta.update(loaded)
            except Exception:
                pass
        meta["video_url"] = f"/media/{urllib.parse.quote(prof.id)}/{urllib.parse.quote(folder.name)}/video_final.mp4"
        thumb = folder / "thumb.jpg"
        meta["thumb_url"] = (
            f"/media/{urllib.parse.quote(prof.id)}/{urllib.parse.quote(folder.name)}/thumb.jpg"
            if thumb.exists()
            else ""
        )
        kwai_file = folder / "kwai_pronto.txt"
        meta["caption_copy"] = (
            kwai_file.read_text(encoding="utf-8")
            if kwai_file.exists()
            else f"{meta['title']}\n\n{meta['description']}\n\n{' '.join(meta['hashtags'])}".strip()
        )
        clips.append(meta)
    return clips


def _update_env_file(updates: dict[str, str]) -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        example = ROOT_DIR / ".env.example"
        if example.exists():
            env_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            env_path.write_text("", encoding="utf-8")

    lines = env_path.read_text(encoding="utf-8").splitlines()
    allowed_keys = {
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "LLM_PROVIDER",
        "TIKTOK_CLIENT_KEY",
        "TIKTOK_CLIENT_SECRET",
        "TIKTOK_REDIRECT_URI",
        "TIKTOK_PUBLISH_MODE",
        "YTDLP_COOKIES_FROM_BROWSER",
    }
    clean_updates = {k: str(v).strip() for k, v in updates.items() if k in allowed_keys and str(v).strip()}
    if not clean_updates:
        return

    found: set[str] = set()
    new_lines: list[str] = []
    for ln in lines:
        m = re.match(r"^\s*([A-Z0-9_]+)\s*=", ln)
        if m and m.group(1) in clean_updates:
            key = m.group(1)
            new_lines.append(f"{key}={clean_updates[key]}")
            found.add(key)
        else:
            new_lines.append(ln)

    for key, val in clean_updates.items():
        if key not in found:
            new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _get_env_status() -> dict[str, Any]:
    cfg = AppConfig.load()
    return {
        "has_gemini": bool(cfg.gemini_api_key),
        "gemini_model": cfg.gemini_model,
        "has_groq": bool(cfg.groq_api_key),
        "groq_model": cfg.groq_model,
        "llm_provider": cfg.llm_provider,
        "ytdlp_cookies_from_browser": cfg.ytdlp_cookies_from_browser,
        "has_tiktok_keys": bool(os.getenv("TIKTOK_CLIENT_KEY", "").strip() and os.getenv("TIKTOK_CLIENT_SECRET", "").strip()),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AutoCorte IA Studio — Cortes 9:16 Automáticos por Nicho</title>
  <style>
    :root {
      --bg: #0b0e14;
      --panel: #131823;
      --panel-2: #192030;
      --border: #263147;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #facc15;
      --accent-2: #38bdf8;
      --green: #22c55e;
      --red: #ef4444;
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, #172033 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      position: sticky; top: 0; z-index: 30;
      background: rgba(11, 14, 20, 0.92);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-badge {
      width: 40px; height: 40px; border-radius: 12px;
      background: linear-gradient(135deg, #facc15, #f97316);
      display: grid; place-items: center; font-size: 20px; color: #0b0e14; font-weight: 800;
    }
    .brand h1 { margin: 0; font-size: 18px; letter-spacing: -0.2px; }
    .brand small { color: var(--muted); font-size: 12px; display: block; }
    .profile-bar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    select, input, textarea {
      background: #0e131d; color: var(--text); border: 1px solid var(--border);
      border-radius: 10px; padding: 9px 12px; font-size: 14px; outline: none;
    }
    select:focus, input:focus, textarea:focus { border-color: var(--accent); }
    button {
      cursor: pointer; border: none; border-radius: 10px; padding: 10px 16px;
      font-weight: 600; font-size: 14px; transition: transform .12s, opacity .15s, background .15s;
    }
    button:hover { opacity: 0.94; }
    button:active { transform: scale(0.98); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: linear-gradient(135deg, #facc15, #f59e0b); color: #0b0e14; }
    .btn-blue { background: linear-gradient(135deg, #38bdf8, #2563eb); color: #fff; }
    .btn-green { background: linear-gradient(135deg, #22c55e, #16a34a); color: #052e16; }
    .btn-ghost { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
    .btn-danger { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }
    .tabs {
      max-width: 1260px; margin: 18px auto 0; padding: 0 20px;
      display: flex; gap: 8px; flex-wrap: wrap;
    }
    .tab-btn {
      background: var(--panel); color: var(--muted); border: 1px solid var(--border);
      padding: 10px 16px; border-radius: 12px;
    }
    .tab-btn.active {
      background: var(--panel-2); color: var(--accent); border-color: var(--accent);
    }
    main { max-width: 1260px; margin: 16px auto 60px; padding: 0 20px; }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: var(--radius); padding: 20px; margin-bottom: 18px;
    }
    .card h2 { margin: 0 0 8px; font-size: 18px; }
    .card p.sub { margin: 0 0 16px; color: var(--muted); font-size: 14px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }
    .grid-3 { display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 18px; }
    .field { margin-bottom: 14px; }
    .field label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    .field input, .field select, .field textarea { width: 100%; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px;
      border-radius: 999px; font-size: 12px; font-weight: 600;
      background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
    }
    .pill.ok { background: rgba(34,197,94,0.14); border-color: rgba(34,197,94,0.4); color: #86efac; }
    .pill.warn { background: rgba(250,204,21,0.14); border-color: rgba(250,204,21,0.4); color: #fde047; }
    .pill.err { background: rgba(239,68,68,0.14); border-color: rgba(239,68,68,0.4); color: #fca5a5; }
    .log-box {
      background: #070a0f; border: 1px solid var(--border); border-radius: 12px;
      padding: 14px; font-family: Consolas, monospace; font-size: 13px;
      max-height: 280px; overflow-y: auto; white-space: pre-wrap; color: #cbd5e1;
      line-height: 1.5;
    }
    .clip-card {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px;
      overflow: hidden; display: flex; flex-direction: column;
    }
    .clip-video-wrap {
      background: #000; aspect-ratio: 9 / 16; max-height: 410px;
      display: flex; align-items: center; justify-content: center; overflow: hidden;
    }
    .clip-video-wrap video { width: 100%; height: 100%; object-fit: contain; }
    .clip-body { padding: 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
    .clip-title { font-weight: 700; font-size: 15px; line-height: 1.3; }
    .clip-meta { display: flex; flex-wrap: wrap; gap: 6px; font-size: 12px; color: var(--muted); }
    .clip-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: auto; padding-top: 8px; }
    .clip-actions button { padding: 7px 11px; font-size: 12px; }
    .niche-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 10px; margin-bottom: 16px; }
    .niche-card {
      background: #0f1420; border: 1px solid var(--border); border-radius: 12px;
      padding: 12px; cursor: pointer; transition: border-color .15s, background .15s;
    }
    .niche-card:hover, .niche-card.selected {
      border-color: var(--accent); background: rgba(250, 204, 21, 0.08);
    }
    .niche-card .n-emoji { font-size: 24px; }
    .niche-card .n-title { font-weight: 700; margin-top: 6px; font-size: 14px; }
    .niche-card .n-desc { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .agenda-item {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
      padding: 12px 14px; background: var(--panel-2); border: 1px solid var(--border);
      border-radius: 12px; margin-bottom: 10px;
    }
    .toast {
      position: fixed; bottom: 20px; right: 20px; z-index: 99;
      background: #1e293b; border: 1px solid var(--accent); color: #fff;
      padding: 12px 18px; border-radius: 12px; display: none; box-shadow: 0 12px 30px rgba(0,0,0,0.5);
    }
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(0,0,0,0.72); z-index: 60;
      display: none; align-items: center; justify-content: center; padding: 20px;
    }
    .modal-backdrop.open { display: flex; }
    .modal {
      background: var(--panel); border: 1px solid var(--border); border-radius: 16px;
      max-width: 780px; width: 100%; max-height: 90vh; overflow-y: auto; padding: 22px;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="brand-badge">✂️</div>
      <div>
        <h1>AutoCorte IA Studio</h1>
        <small>Cortes 9:16 estilo TikTok • Face Tracking • Piloto Automático por Nicho</small>
      </div>
    </div>
    <div class="profile-bar">
      <span style="font-size:13px;color:var(--muted)">Canal ativo:</span>
      <select id="profileSelect" onchange="switchProfile(this.value)"></select>
      <button class="btn-primary" onclick="openNewProfileModal()">➕ Novo Canal por Nicho</button>
    </div>
  </header>

  <nav class="tabs">
    <button class="tab-btn active" onclick="showTab('auto', this)">⚡ Gerar Automático</button>
    <button class="tab-btn" onclick="showTab('batch', this)">📦 Lote Semanal</button>
    <button class="tab-btn" onclick="showTab('library', this)">🎞️ Biblioteca de Cortes</button>
    <button class="tab-btn" onclick="showTab('agenda', this)">📅 Agenda & Piloto Automático</button>
    <button class="tab-btn" onclick="showTab('settings', this)">⚙️ Canal, Contas & APIs</button>
  </nav>

  <main>
    <!-- Status de IA no topo -->
    <div id="envAlert" class="card" style="display:none; border-color: rgba(250,204,21,0.5); background: rgba(250,204,21,0.06);">
      <div class="row" style="justify-content:space-between;">
        <div>
          <strong>⚠️ Configure sua chave gratuita de IA (Gemini ou Groq)</strong>
          <div style="font-size:13px;color:var(--muted);margin-top:4px;">
            Adicione <code>GEMINI_API_KEY</code> e/ou <code>GROQ_API_KEY</code> na aba <b>⚙️ Canal, Contas & APIs</b> para a IA escolher os momentos mais virais e sincronizar legendas palavra por palavra.
          </div>
        </div>
        <button class="btn-primary" onclick="document.querySelectorAll('.tab-btn')[4].click()">Configurar agora</button>
      </div>
    </div>

    <!-- ABA 1: GERAR AUTOMÁTICO -->
    <section id="tab-auto" class="tab-panel active">
      <div class="grid-2">
        <div class="card">
          <h2>⚡ Modo 100% Automático por Nicho</h2>
          <p class="sub" id="activeProfileSummary">Carregando perfil...</p>
          <div class="field">
            <label>Quantos cortes 9:16 gerar agora?</label>
            <select id="autoNumClips">
              <option value="1" selected>1 corte viral (62s–88s)</option>
              <option value="2">2 cortes virais (62s–88s)</option>
              <option value="3">3 cortes virais (62s–88s)</option>
              <option value="5">5 cortes virais (62s–88s)</option>
            </select>
          </div>
          <button id="btnRunAuto" class="btn-primary" style="width:100%;padding:14px;font-size:16px;" onclick="startAutoGenerate()">
            🎬 GERAR CORTES AUTOMATICAMENTE PELO NICHO
          </button>
          <p style="font-size:12px;color:var(--muted);margin-top:10px;">
            O sistema busca vídeos inéditos do nicho no YouTube, acha os momentos mais virais com IA, recorta com Smart Face Tracking 9:16, aplica legendas dinâmicas estilo TikTok e deixa tudo pronto pra postar.
          </p>
        </div>

        <div class="card">
          <h2>🔗 Ou corte um vídeo específico do YouTube</h2>
          <p class="sub">Quer cortar um podcast, entrevista ou vídeo específico? Cole o link abaixo.</p>
          <div class="field">
            <label>Link do vídeo do YouTube</label>
            <input id="manualYoutubeUrl" type="url" placeholder="https://www.youtube.com/watch?v=..." />
          </div>
          <div class="field">
            <label>Quantos cortes extrair deste vídeo?</label>
            <select id="manualNumClips">
              <option value="1">1 melhor corte</option>
              <option value="2" selected>2 melhores cortes</option>
              <option value="3">3 melhores cortes</option>
              <option value="5">5 melhores cortes</option>
            </select>
          </div>
          <button id="btnRunUrl" class="btn-blue" style="width:100%;padding:12px;" onclick="startUrlGenerate()">
            ✂️ Extrair Cortes deste Vídeo
          </button>
        </div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:10px;">
          <h2 style="margin:0;">📟 Log ao Vivo do Estúdio</h2>
          <span id="jobBadge" class="pill">Pronto</span>
        </div>
        <div id="liveLogs" class="log-box">Aguardando comando... Clique em "GERAR CORTES AUTOMATICAMENTE PELO NICHO" para começar!</div>
      </div>
    </section>

    <!-- ABA 2: LOTE SEMANAL -->
    <section id="tab-batch" class="tab-panel">
      <div class="card">
        <h2>📦 Lote Semanal 1-Clique (Gerar + Agendar Tudo)</h2>
        <p class="sub">
          Gera todos os cortes da semana automaticamente a partir do nicho escolhido e já agenda no YouTube Shorts (agendamento nativo, publica mesmo com o PC desligado!), TikTok e Kwai.
        </p>
        <div class="grid-2">
          <div class="field">
            <label>Quantos dias preencher na agenda?</label>
            <select id="batchDays">
              <option value="3">3 dias</option>
              <option value="5">5 dias</option>
              <option value="7" selected>7 dias (Semana inteira)</option>
              <option value="14">14 dias (Quinzena)</option>
            </select>
          </div>
          <div class="field">
            <label>Horários diários (separados por vírgula)</label>
            <input id="batchTimes" type="text" value="12:00, 19:00" placeholder="12:00, 19:00" />
          </div>
        </div>
        <div class="field">
          <label>Plataformas de destino</label>
          <div class="row">
            <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="batchYt" checked style="width:auto;" /> YouTube Shorts</label>
            <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="batchTt" checked style="width:auto;" /> TikTok</label>
            <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="batchKw" checked style="width:auto;" /> Kwai (pacote pronto)</label>
          </div>
        </div>
        <button id="btnRunBatch" class="btn-green" style="padding:14px 24px;font-size:16px;" onclick="startWeeklyBatch()">
          📦 GERAR SEMANA INTEIRA + AGENDAR TUDO
        </button>
      </div>
    </section>

    <!-- ABA 3: BIBLIOTECA -->
    <section id="tab-library" class="tab-panel">
      <div class="row" style="justify-content:space-between;margin-bottom:14px;">
        <h2 style="margin:0;">🎞️ Cortes Prontos deste Canal</h2>
        <button class="btn-ghost" onclick="loadClips()">🔄 Atualizar</button>
      </div>
      <div id="clipsGrid" class="grid-3"></div>
    </section>

    <!-- ABA 4: AGENDA & PILOTO AUTOMÁTICO -->
    <section id="tab-agenda" class="tab-panel">
      <div class="card">
        <h2>🤖 Piloto Automático 100% Autônomo</h2>
        <p class="sub">
          Quando ligado, o sistema cria novos cortes do nicho automaticamente antes de cada horário configurado e publica sozinho nas suas contas conectadas!
        </p>
        <div class="grid-2">
          <div class="field">
            <label>Status do Piloto Automático deste canal</label>
            <select id="apEnabled">
              <option value="false">Desligado</option>
              <option value="true">🟢 LIGADO (gera e publica sozinho)</option>
            </select>
          </div>
          <div class="field">
            <label>Horários diários (ex: 12:00, 19:00)</label>
            <input id="apTimes" type="text" value="12:00, 19:00" />
          </div>
          <div class="field">
            <label>Antecedência para gerar o corte (minutos antes do horário)</label>
            <input id="apLead" type="number" min="5" max="90" value="20" />
          </div>
          <div class="field">
            <label>Plataformas</label>
            <div class="row" style="margin-top:8px;">
              <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="apYt" checked style="width:auto;" /> YouTube</label>
              <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="apTt" checked style="width:auto;" /> TikTok</label>
              <label style="display:flex;align-items:center;gap:6px;margin:0;"><input type="checkbox" id="apKw" checked style="width:auto;" /> Kwai</label>
            </div>
          </div>
        </div>
        <button class="btn-primary" onclick="saveAutopilot()">💾 Salvar Piloto Automático</button>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;margin-bottom:12px;">
          <h2 style="margin:0;">📅 Fila de Publicações Agendadas</h2>
          <button class="btn-ghost" onclick="loadAgenda()">🔄 Atualizar Agenda</button>
        </div>
        <div id="agendaList"></div>
      </div>
    </section>

    <!-- ABA 5: CONFIGURAÇÕES, CONTAS & APIS -->
    <section id="tab-settings" class="tab-panel">
      <div class="grid-2">
        <div class="card">
          <h2>🎭 Configurações do Canal / Nicho Atual</h2>
          <div class="field"><label>Nome do Canal</label><input id="cfgName" type="text" /></div>
          <div class="field"><label>@Handle (marca d'água discreta)</label><input id="cfgHandle" type="text" placeholder="@seucanal" /></div>
          <div class="grid-2">
            <div class="field"><label>Duração mínima (seg)</label><input id="cfgMinSec" type="number" min="20" max="150" /></div>
            <div class="field"><label>Duração máxima (seg)</label><input id="cfgMaxSec" type="number" min="30" max="200" /></div>
          </div>
          <div class="grid-2">
            <div class="field">
              <label>Modo de Enquadramento 9:16</label>
              <select id="cfgCropMode">
                <option value="smart_face">Smart Face Tracking + Split 2 Pessoas (Recomendado)</option>
                <option value="split_blur">Tela 16:9 no Centro + Fundo Desfocado</option>
                <option value="center">Recorte Central 9:16</option>
              </select>
            </div>
            <div class="field">
              <label>Cor destaque das legendas</label>
              <input id="cfgHighlight" type="color" style="height:42px;padding:4px;" />
            </div>
          </div>
          <div class="field">
            <label><input type="checkbox" id="cfgHeadline" style="width:auto;margin-right:8px;" /> Mostrar manchete viral no topo do vídeo</label>
          </div>
          <div class="grid-2">
            <div class="field">
              <label style="margin-top:8px;"><input type="checkbox" id="cfgIntroEnabled" style="width:auto;margin-right:8px;" /> 🎙️ Intro viral única falada antes do corte</label>
            </div>
            <div class="field">
              <label>Voz da Intro (gratuita Edge-TTS)</label>
              <select id="cfgIntroVoice">
                <option value="pt-BR-AntonioNeural">Antônio (Masculina Impactante)</option>
                <option value="pt-BR-FranciscaNeural">Francisca (Feminina Dinâmica)</option>
                <option value="auto">Alternar Automaticamente</option>
              </select>
            </div>
          </div>
          <div class="field">
            <label>Canais favoritos do YouTube (opcional — 1 por linha, ex: @podpah)</label>
            <textarea id="cfgSourceChannels" rows="3" placeholder="@canal1&#10;@canal2"></textarea>
          </div>
          <div class="field">
            <label>Termos de busca automática no YouTube (1 por linha)</label>
            <textarea id="cfgSearchQueries" rows="4"></textarea>
          </div>
          <div class="field">
            <label>Hashtags padrão (separadas por espaço)</label>
            <input id="cfgHashtags" type="text" />
          </div>
          <div class="row">
            <button class="btn-primary" onclick="saveCurrentProfile()">💾 Salvar Alterações do Canal</button>
            <button class="btn-danger" onclick="deleteCurrentProfile()">🗑️ Excluir Canal</button>
          </div>
        </div>

        <div>
          <div class="card">
            <h2>🔗 Contas Conectadas (deste Canal)</h2>
            <p class="sub">Cada canal/nicho pode ter sua própria conta do YouTube e do TikTok conectada.</p>
            <div style="margin-bottom:16px;padding-bottom:16px;border-bottom:1px solid var(--border);">
              <div class="row" style="justify-content:space-between;">
                <strong>📺 YouTube Shorts</strong>
                <span id="ytBadge" class="pill">Verificando...</span>
              </div>
              <p id="ytInfo" style="font-size:13px;color:var(--muted);margin:8px 0;"></p>
              <div class="row">
                <button class="btn-blue" onclick="connectYoutube()">Conectar YouTube</button>
                <button class="btn-ghost" onclick="disconnectYoutube()">Desconectar</button>
              </div>
            </div>
            <div>
              <div class="row" style="justify-content:space-between;">
                <strong>🎵 TikTok</strong>
                <span id="ttBadge" class="pill">Verificando...</span>
              </div>
              <p id="ttInfo" style="font-size:13px;color:var(--muted);margin:8px 0;"></p>
              <div class="row" style="margin-bottom:8px;">
                <button class="btn-primary" onclick="startTiktokAuth()">Abrir Login TikTok</button>
                <button class="btn-ghost" onclick="disconnectTiktok()">Desconectar</button>
              </div>
              <div class="row">
                <input id="ttCallbackUrl" type="text" placeholder="Cole aqui a URL final após autorizar no TikTok" style="flex:1;" />
                <button class="btn-green" onclick="completeTiktokAuth()">Confirmar</button>
              </div>
            </div>
          </div>

          <div class="card">
            <h2>🔑 Chaves de IA (.env)</h2>
            <p class="sub">Salvas apenas localmente no seu PC (nunca vão pro Git).</p>
            <div class="row" style="margin-bottom:12px;">
              <span id="geminiStatusPill" class="pill">Gemini: ...</span>
              <span id="groqStatusPill" class="pill">Groq: ...</span>
            </div>
            <div class="field">
              <label>GEMINI_API_KEY (Google AI Studio — grátis)</label>
              <input id="envGeminiKey" type="password" placeholder="Cole nova chave Gemini para atualizar..." />
            </div>
            <div class="field">
              <label>GROQ_API_KEY (Groq Whisper + Llama 3.3 — grátis e ultra-rápido)</label>
              <input id="envGroqKey" type="password" placeholder="Cole nova chave Groq para atualizar..." />
            </div>
            <div class="field">
              <label>Navegador p/ cookies YouTube (opcional — deixe vazio se não precisar)</label>
              <select id="envCookiesBrowser">
                <option value="">Nenhum (padrão)</option>
                <option value="chrome">Chrome</option>
                <option value="edge">Edge</option>
                <option value="firefox">Firefox</option>
              </select>
            </div>
            <button class="btn-green" onclick="saveEnvKeys()">💾 Salvar Chaves</button>
          </div>
        </div>
      </div>
    </section>
  </main>

  <!-- MODAL NOVO CANAL POR NICHO -->
  <div id="newProfileModal" class="modal-backdrop">
    <div class="modal">
      <div class="row" style="justify-content:space-between;margin-bottom:12px;">
        <h2 style="margin:0;">➕ Criar Novo Canal Automático por Nicho</h2>
        <button class="btn-ghost" onclick="closeNewProfileModal()">✕</button>
      </div>
      <p style="color:var(--muted);font-size:14px;margin-top:0;">
        Escolha o nicho abaixo — o sistema já configura automaticamente as buscas no YouTube, critérios virais da IA, estilo de legenda e duração (62s–88s)!
      </p>
      <div id="nicheTemplatesGrid" class="niche-grid"></div>
      <div class="grid-2">
        <div class="field"><label>Nome do seu canal</label><input id="newProfName" type="text" placeholder="Ex: Cortes Finanças Milionárias" /></div>
        <div class="field"><label>@Handle (opcional)</label><input id="newProfHandle" type="text" placeholder="@cortesfinancas" /></div>
      </div>
      <div class="field">
        <label>Canais favoritos do YouTube para monitorar (opcional — deixe em branco para busca 100% automática)</label>
        <input id="newProfChannels" type="text" placeholder="Ex: @canal1, @canal2" />
      </div>
      <div class="row" style="justify-content:flex-end;">
        <button class="btn-ghost" onclick="closeNewProfileModal()">Cancelar</button>
        <button class="btn-primary" onclick="createNewProfile()">🚀 Criar Canal & Ativar</button>
      </div>
    </div>
  </div>

  <div id="toast" class="toast"></div>

  <script>
    let STATE = { profiles: [], activeId: '', templates: [], selectedNiche: 'podcasts' };
    let pollTimer = null;

    function toast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.style.display = 'block';
      clearTimeout(el._t);
      el._t = setTimeout(() => { el.style.display = 'none'; }, 4000);
    }

    async function api(path, opts = {}) {
      const res = await fetch(path, {
        headers: { 'Content-Type': 'application/json' },
        ...opts,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `Erro HTTP ${res.status}`);
      return data;
    }

    function showTab(name, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      if (btn) btn.classList.add('active');
      if (name === 'library') loadClips();
      if (name === 'agenda') loadAgenda();
      if (name === 'settings') { loadAccounts(); loadEnvStatus(); }
    }

    function activeProfile() {
      return STATE.profiles.find(p => p.id === STATE.activeId) || STATE.profiles[0];
    }

    async function loadProfiles() {
      const data = await api('/api/profiles');
      STATE.profiles = data.profiles;
      STATE.activeId = data.active_profile_id;
      STATE.templates = data.templates;

      const sel = document.getElementById('profileSelect');
      sel.innerHTML = STATE.profiles.map(p =>
        `<option value="${p.id}" ${p.id === STATE.activeId ? 'selected' : ''}>${p.emoji} ${p.name}</option>`
      ).join('');

      const prof = activeProfile();
      if (prof) {
        document.getElementById('activeProfileSummary').innerHTML =
          `Canal ativo: <b>${prof.emoji} ${prof.name}</b> • Nicho: <b>${prof.niche_key}</b> • Cortes de <b>${prof.clip_min_seconds}s–${prof.clip_max_seconds}s</b> • Enquadramento: <b>${prof.crop_mode}</b>`;
        fillProfileForm(prof);
      }
      loadClips();
      loadAgenda();
      loadAccounts();
    }

    function fillProfileForm(p) {
      document.getElementById('cfgName').value = p.name || '';
      document.getElementById('cfgHandle').value = p.channel_handle || '';
      document.getElementById('cfgMinSec').value = p.clip_min_seconds || 62;
      document.getElementById('cfgMaxSec').value = p.clip_max_seconds || 88;
      document.getElementById('cfgCropMode').value = p.crop_mode || 'smart_face';
      document.getElementById('cfgHighlight').value = p.caption_highlight_color || '#FFD447';
      document.getElementById('cfgHeadline').checked = Boolean(p.show_top_headline);
      document.getElementById('cfgIntroEnabled').checked = p.intro_enabled !== false;
      document.getElementById('cfgIntroVoice').value = p.intro_voice || 'pt-BR-AntonioNeural';
      document.getElementById('cfgSourceChannels').value = (p.source_channels || []).join('\n');
      document.getElementById('cfgSearchQueries').value = (p.search_queries || []).join('\n');
      document.getElementById('cfgHashtags').value = (p.default_hashtags || []).join(' ');
    }

    async function switchProfile(id) {
      await api('/api/profiles/activate', { method: 'POST', body: JSON.stringify({ profile_id: id }) });
      await loadProfiles();
      toast('Canal alternado!');
    }

    function openNewProfileModal() {
      const grid = document.getElementById('nicheTemplatesGrid');
      grid.innerHTML = STATE.templates.map(t => `
        <div class="niche-card ${t.key === STATE.selectedNiche ? 'selected' : ''}" onclick="selectNiche('${t.key}', '${t.label.replace(/'/g, '')}')">
          <div class="n-emoji">${t.emoji}</div>
          <div class="n-title">${t.label}</div>
          <div class="n-desc">${t.description}</div>
        </div>
      `).join('');
      document.getElementById('newProfileModal').classList.add('open');
    }
    function closeNewProfileModal() {
      document.getElementById('newProfileModal').classList.remove('open');
    }
    function selectNiche(key, label) {
      STATE.selectedNiche = key;
      const nameInput = document.getElementById('newProfName');
      if (!nameInput.value.trim()) nameInput.value = 'Cortes ' + label;
      openNewProfileModal();
    }
    async function createNewProfile() {
      const name = document.getElementById('newProfName').value.trim();
      const handle = document.getElementById('newProfHandle').value.trim();
      const channels = document.getElementById('newProfChannels').value.trim();
      await api('/api/profiles', {
        method: 'POST',
        body: JSON.stringify({
          niche_key: STATE.selectedNiche,
          name: name || undefined,
          channel_handle: handle,
          source_channels: channels,
        })
      });
      closeNewProfileModal();
      document.getElementById('newProfName').value = '';
      document.getElementById('newProfHandle').value = '';
      document.getElementById('newProfChannels').value = '';
      await loadProfiles();
      toast('Novo canal criado e ativado! Já pode gerar cortes!');
    }

    async function saveCurrentProfile() {
      const prof = activeProfile();
      await api('/api/profiles/' + encodeURIComponent(prof.id), {
        method: 'PUT',
        body: JSON.stringify({
          name: document.getElementById('cfgName').value,
          channel_handle: document.getElementById('cfgHandle').value,
          clip_min_seconds: Number(document.getElementById('cfgMinSec').value),
          clip_max_seconds: Number(document.getElementById('cfgMaxSec').value),
          crop_mode: document.getElementById('cfgCropMode').value,
          caption_highlight_color: document.getElementById('cfgHighlight').value,
          show_top_headline: document.getElementById('cfgHeadline').checked,
          intro_enabled: document.getElementById('cfgIntroEnabled').checked,
          intro_voice: document.getElementById('cfgIntroVoice').value,
          source_channels: document.getElementById('cfgSourceChannels').value,
          search_queries: document.getElementById('cfgSearchQueries').value,
          default_hashtags: document.getElementById('cfgHashtags').value,
        })
      });
      await loadProfiles();
      toast('Configurações do canal salvas!');
    }

    async function deleteCurrentProfile() {
      const prof = activeProfile();
      if (!confirm(`Excluir o canal "${prof.name}"?`)) return;
      await api('/api/profiles/' + encodeURIComponent(prof.id), { method: 'DELETE' });
      await loadProfiles();
      toast('Canal excluído.');
    }

    async function startAutoGenerate() {
      const num = Number(document.getElementById('autoNumClips').value);
      try {
        await api('/api/generate/auto', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId, num_clips: num }) });
        toast('Geração automática iniciada!');
        startPollingJob();
      } catch (e) { toast(e.message); }
    }

    async function startUrlGenerate() {
      const url = document.getElementById('manualYoutubeUrl').value.trim();
      const num = Number(document.getElementById('manualNumClips').value);
      if (!url) return toast('Cole a URL de um vídeo do YouTube.');
      try {
        await api('/api/generate/url', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId, url, num_clips: num }) });
        toast('Extração de cortes iniciada!');
        startPollingJob();
      } catch (e) { toast(e.message); }
    }

    async function startWeeklyBatch() {
      const days = Number(document.getElementById('batchDays').value);
      const times = document.getElementById('batchTimes').value.split(',').map(s => s.trim()).filter(Boolean);
      const platforms = [];
      if (document.getElementById('batchYt').checked) platforms.push('youtube');
      if (document.getElementById('batchTt').checked) platforms.push('tiktok');
      if (document.getElementById('batchKw').checked) platforms.push('kwai');
      try {
        await api('/api/batch/week', {
          method: 'POST',
          body: JSON.stringify({ profile_id: STATE.activeId, days, daily_times: times, platforms })
        });
        toast('Lote semanal iniciado! Acompanhe no Log ao Vivo.');
        document.querySelectorAll('.tab-btn')[0].click();
        startPollingJob();
      } catch (e) { toast(e.message); }
    }

    function startPollingJob() {
      clearInterval(pollTimer);
      pollJobOnce();
      pollTimer = setInterval(pollJobOnce, 1800);
    }

    async function pollJobOnce() {
      try {
        const st = await api('/api/job/status');
        const badge = document.getElementById('jobBadge');
        const box = document.getElementById('liveLogs');
        if (st.logs && st.logs.length) {
          box.textContent = st.logs.join('\n');
          box.scrollTop = box.scrollHeight;
        }
        document.getElementById('btnRunAuto').disabled = st.running;
        document.getElementById('btnRunUrl').disabled = st.running;
        document.getElementById('btnRunBatch').disabled = st.running;
        if (st.running) {
          badge.className = 'pill warn';
          badge.textContent = '⏳ Rodando: ' + st.kind;
        } else if (st.error) {
          badge.className = 'pill err';
          badge.textContent = '❌ Erro';
          clearInterval(pollTimer);
        } else if (st.finished_at) {
          badge.className = 'pill ok';
          badge.textContent = '✅ Concluído';
          clearInterval(pollTimer);
          loadClips();
          loadAgenda();
        } else {
          badge.className = 'pill';
          badge.textContent = 'Pronto';
          clearInterval(pollTimer);
        }
      } catch (e) {}
    }

    async function loadClips() {
      const data = await api('/api/clips?profile_id=' + encodeURIComponent(STATE.activeId));
      const grid = document.getElementById('clipsGrid');
      if (!data.clips.length) {
        grid.innerHTML = '<div class="card">Nenhum corte gerado ainda neste canal. Vá em <b>⚡ Gerar Automático</b> e gere o primeiro!</div>';
        return;
      }
      grid.innerHTML = data.clips.map(c => {
        const src = c.source_video || {};
        const safeFolder = encodeURIComponent(c.folder_name);
        return `
        <div class="clip-card">
          <div class="clip-video-wrap">
            <video controls preload="metadata" poster="${c.thumb_url || ''}" src="${c.video_url}"></video>
          </div>
          <div class="clip-body">
            <div class="clip-title">${escapeHtml(c.title)}</div>
            <div class="clip-meta">
              <span class="pill ok">🔥 Score ${c.viral_score || 85}/100</span>
              <span class="pill">⏱️ ${Math.round(c.duration || 0)}s</span>
              ${src.channel ? `<span class="pill">📺 ${escapeHtml(src.channel)}</span>` : ''}
            </div>
            ${c.intro_hook ? `<div style="font-size:12px;color:var(--accent);">🎙️ Intro: "${escapeHtml(c.intro_hook)}"</div>` : ''}
            <div style="font-size:12px;color:var(--muted);">${escapeHtml(c.reason || '')}</div>
            <div class="clip-actions">
              <button class="btn-ghost" onclick="copyText(${JSON.stringify(c.caption_copy || '')})">📋 Legenda</button>
              <button class="btn-blue" onclick="publishNow('${safeFolder}', ['youtube'])">📺 YouTube</button>
              <button class="btn-primary" onclick="publishNow('${safeFolder}', ['tiktok'])">🎵 TikTok</button>
              <button class="btn-green" onclick="quickSchedule('${safeFolder}')">📅 Agendar</button>
              <button class="btn-danger" onclick="deleteClip('${safeFolder}')">🗑️</button>
            </div>
          </div>
        </div>`;
      }).join('');
    }

    function escapeHtml(s) {
      return String(s || '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }

    async function copyText(txt) {
      await navigator.clipboard.writeText(txt);
      toast('Legenda + hashtags copiadas!');
    }

    async function publishNow(encodedFolder, platforms) {
      const folder = decodeURIComponent(encodedFolder);
      try {
        const res = await api('/api/publish', {
          method: 'POST',
          body: JSON.stringify({ profile_id: STATE.activeId, folder_name: folder, platforms })
        });
        const first = Object.values(res.results || {})[0] || {};
        if (first.ok) toast('Publicado com sucesso! ' + (first.url || ''));
        else toast('Erro ao publicar: ' + (first.error || 'verifique a conta conectada'));
      } catch (e) { toast(e.message); }
    }

    async function quickSchedule(encodedFolder) {
      const folder = decodeURIComponent(encodedFolder);
      const dt = prompt('Informe a data e hora para publicar (YYYY-MM-DD HH:MM):', defaultScheduleTime());
      if (!dt) return;
      try {
        await api('/api/agenda', {
          method: 'POST',
          body: JSON.stringify({
            profile_id: STATE.activeId,
            folder_name: folder,
            scheduled_at: dt.replace(' ', 'T'),
            platforms: ['youtube', 'tiktok', 'kwai']
          })
        });
        toast('Corte agendado!');
        loadAgenda();
      } catch (e) { toast(e.message); }
    }

    function defaultScheduleTime() {
      const d = new Date(Date.now() + 2 * 3600 * 1000);
      const pad = n => String(n).padStart(2, '0');
      return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())} ${pad(d.getHours())}:00`;
    }

    async function deleteClip(encodedFolder) {
      if (!confirm('Apagar este corte permanentemente?')) return;
      await api('/api/clips/' + encodedFolder + '?profile_id=' + encodeURIComponent(STATE.activeId), { method: 'DELETE' });
      loadClips();
      toast('Corte removido.');
    }

    async function loadAgenda() {
      const data = await api('/api/agenda?profile_id=' + encodeURIComponent(STATE.activeId));
      const ap = data.autopilot || {};
      document.getElementById('apEnabled').value = String(Boolean(ap.enabled));
      document.getElementById('apTimes').value = (ap.daily_times || ['12:00', '19:00']).join(', ');
      document.getElementById('apLead').value = ap.lead_minutes || 20;
      const plats = ap.platforms || ['youtube'];
      document.getElementById('apYt').checked = plats.includes('youtube');
      document.getElementById('apTt').checked = plats.includes('tiktok');
      document.getElementById('apKw').checked = plats.includes('kwai');

      const list = document.getElementById('agendaList');
      if (!data.items.length) {
        list.innerHTML = '<div style="color:var(--muted);font-size:14px;">Nenhum vídeo agendado ainda. Use o <b>Lote Semanal</b> ou ligue o <b>Piloto Automático</b>!</div>';
        return;
      }
      list.innerHTML = data.items.map(it => {
        const badges = Object.entries(it.platform_states || {}).map(([p, s]) =>
          `<span class="pill ${s.status === 'error' ? 'err' : (s.status === 'pending' ? 'warn' : 'ok')}">${p}: ${s.status}</span>`
        ).join(' ');
        return `
        <div class="agenda-item">
          <div>
            <div style="font-weight:700;">${escapeHtml(it.title)}</div>
            <div style="font-size:13px;color:var(--muted);margin-top:4px;">🕒 ${escapeHtml(it.scheduled_at.replace('T', ' '))} • ${it.mode === 'auto_niche' ? '🤖 Automático' : '🎬 Pronto'}</div>
          </div>
          <div class="row">
            ${badges}
            <button class="btn-danger" onclick="removeAgendaItem('${it.id}')">✕</button>
          </div>
        </div>`;
      }).join('');
    }

    async function saveAutopilot() {
      const platforms = [];
      if (document.getElementById('apYt').checked) platforms.push('youtube');
      if (document.getElementById('apTt').checked) platforms.push('tiktok');
      if (document.getElementById('apKw').checked) platforms.push('kwai');
      await api('/api/autopilot', {
        method: 'POST',
        body: JSON.stringify({
          profile_id: STATE.activeId,
          enabled: document.getElementById('apEnabled').value === 'true',
          daily_times: document.getElementById('apTimes').value,
          lead_minutes: Number(document.getElementById('apLead').value),
          platforms
        })
      });
      toast('Piloto Automático atualizado!');
      loadAgenda();
    }

    async function removeAgendaItem(id) {
      await api('/api/agenda/' + encodeURIComponent(id) + '?profile_id=' + encodeURIComponent(STATE.activeId), { method: 'DELETE' });
      loadAgenda();
    }

    async function loadAccounts() {
      const data = await api('/api/accounts?profile_id=' + encodeURIComponent(STATE.activeId));
      const yt = data.youtube || {};
      const ytBadge = document.getElementById('ytBadge');
      ytBadge.className = 'pill ' + (yt.connected ? 'ok' : 'warn');
      ytBadge.textContent = yt.connected ? ('Conectado: ' + (yt.channel_title || 'OK')) : 'Desconectado';
      document.getElementById('ytInfo').textContent = yt.has_client_secret
        ? (yt.connected ? 'Agendamento nativo publishAt ativo!' : 'Clique em Conectar YouTube para vincular o canal deste nicho.')
        : 'Coloque o arquivo credentials/youtube_client_secret.json para habilitar o login oficial do YouTube.';

      const tt = data.tiktok || {};
      const ttBadge = document.getElementById('ttBadge');
      ttBadge.className = 'pill ' + (tt.connected ? 'ok' : 'warn');
      ttBadge.textContent = tt.connected ? ('Conectado: ' + (tt.display_name || 'OK')) : 'Desconectado';
      document.getElementById('ttInfo').textContent = tt.has_keys
        ? `Modo: ${tt.publish_mode}`
        : 'Configure TIKTOK_CLIENT_KEY e TIKTOK_CLIENT_SECRET no .env para conectar o TikTok.';
    }

    async function connectYoutube() {
      try {
        toast('Abrindo login oficial do YouTube no navegador...');
        const res = await api('/api/accounts/youtube/connect', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId }) });
        toast('YouTube conectado: ' + (res.channel_title || 'OK'));
        loadAccounts();
      } catch (e) { toast(e.message); }
    }
    async function disconnectYoutube() {
      await api('/api/accounts/youtube/disconnect', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId }) });
      loadAccounts();
      toast('YouTube desconectado.');
    }
    async function startTiktokAuth() {
      try {
        const res = await api('/api/accounts/tiktok/auth-url?profile_id=' + encodeURIComponent(STATE.activeId));
        window.open(res.url, '_blank');
        toast('Autorize no TikTok e cole a URL final aqui.');
      } catch (e) { toast(e.message); }
    }
    async function completeTiktokAuth() {
      const val = document.getElementById('ttCallbackUrl').value.trim();
      try {
        await api('/api/accounts/tiktok/complete', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId, pasted_value: val }) });
        document.getElementById('ttCallbackUrl').value = '';
        toast('TikTok conectado com sucesso!');
        loadAccounts();
      } catch (e) { toast(e.message); }
    }
    async function disconnectTiktok() {
      await api('/api/accounts/tiktok/disconnect', { method: 'POST', body: JSON.stringify({ profile_id: STATE.activeId }) });
      loadAccounts();
      toast('TikTok desconectado.');
    }

    async function loadEnvStatus() {
      const st = await api('/api/settings/env');
      const gp = document.getElementById('geminiStatusPill');
      gp.className = 'pill ' + (st.has_gemini ? 'ok' : 'warn');
      gp.textContent = 'Gemini: ' + (st.has_gemini ? 'Configurado ✅' : 'Não configurado');

      const qp = document.getElementById('groqStatusPill');
      qp.className = 'pill ' + (st.has_groq ? 'ok' : 'warn');
      qp.textContent = 'Groq (Whisper + LLM): ' + (st.has_groq ? 'Configurado ✅' : 'Não configurado');

      document.getElementById('envCookiesBrowser').value = st.ytdlp_cookies_from_browser || '';
      document.getElementById('envAlert').style.display = (!st.has_gemini && !st.has_groq) ? 'block' : 'none';
    }

    async function saveEnvKeys() {
      const payload = {
        GEMINI_API_KEY: document.getElementById('envGeminiKey').value.trim(),
        GROQ_API_KEY: document.getElementById('envGroqKey').value.trim(),
        YTDLP_COOKIES_FROM_BROWSER: document.getElementById('envCookiesBrowser').value.trim(),
      };
      await api('/api/settings/env', { method: 'POST', body: JSON.stringify(payload) });
      document.getElementById('envGeminiKey').value = '';
      document.getElementById('envGroqKey').value = '';
      await loadEnvStatus();
      toast('Chaves salvas com segurança no .env!');
    }

    // Boot
    loadProfiles();
    loadEnvStatus();
    pollJobOnce();
  </script>
</body>
</html>
"""


class AutoCorteHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_media(self, path_parts: list[str]) -> None:
        if len(path_parts) != 3:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        prof_id, folder_name, filename = [urllib.parse.unquote(p) for p in path_parts]
        if ".." in folder_name or ".." in filename or "/" in filename or "\\" in filename:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        prof = get_profile(prof_id)
        target = (prof.output_dir / folder_name / filename).resolve()
        if not target.exists() or not str(target).startswith(str(prof.output_dir.resolve())):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        file_size = target.stat().st_size
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
            start_str, end_str = range_header.replace("bytes=", "").split("-", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
            end = min(end, file_size - 1)
            length = max(0, end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(target, "rb") as f:
                f.seek(start)
                self.wfile.write(f.read(length))
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        with open(target, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        profile_id = (qs.get("profile_id") or [None])[0]

        try:
            if path == "/" or path == "/index.html":
                self._send_html(HTML_PAGE)
                return

            if path.startswith("/media/"):
                parts = [p for p in path[len("/media/") :].split("/") if p]
                self._serve_media(parts)
                return

            if path == "/api/profiles":
                self._send_json(
                    {
                        "active_profile_id": get_active_profile_id(),
                        "profiles": [p.to_dict() for p in list_profiles()],
                        "templates": list_niche_templates(),
                    }
                )
                return

            if path == "/api/clips":
                pid = profile_id or get_active_profile_id()
                self._send_json({"clips": _list_profile_clips(pid)})
                return

            if path == "/api/job/status":
                self._send_json(JOBS.status())
                return

            if path == "/api/agenda":
                pid = profile_id or get_active_profile_id()
                self._send_json(
                    {
                        "autopilot": get_autopilot_config(pid),
                        "items": list_agenda(pid),
                    }
                )
                return

            if path == "/api/accounts":
                prof = get_profile(profile_id)
                self._send_json(
                    {
                        "youtube": get_youtube_status(prof.credentials_dir),
                        "tiktok": get_tiktok_status(prof.credentials_dir),
                    }
                )
                return

            if path == "/api/accounts/tiktok/auth-url":
                prof = get_profile(profile_id)
                url = build_tiktok_auth_url(prof.credentials_dir)
                self._send_json({"url": url})
                return

            if path == "/api/settings/env":
                self._send_json(_get_env_status())
                return

            self._send_json({"error": "Rota não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()

            if path == "/api/profiles":
                prof = create_profile(body)
                self._send_json({"profile": prof.to_dict()})
                return

            if path == "/api/profiles/activate":
                prof = set_active_profile_id(str(body.get("profile_id", "")))
                self._send_json({"profile": prof.to_dict()})
                return

            if path == "/api/generate/auto":
                pid = body.get("profile_id") or get_active_profile_id()
                num = max(1, min(8, int(body.get("num_clips", 1) or 1)))
                ok = JOBS.start_job(
                    f"AutoCorte por Nicho ({num} corte(s))",
                    lambda log: [
                        c.folder_name for c in run_auto_niche_pipeline(profile_id=pid, num_clips=num, log=log)
                    ],
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/generate/url":
                pid = body.get("profile_id") or get_active_profile_id()
                url = str(body.get("url") or "").strip()
                num = max(1, min(8, int(body.get("num_clips", 2) or 2)))
                if not url:
                    self._send_json({"error": "URL do YouTube é obrigatória."}, status=400)
                    return
                ok = JOBS.start_job(
                    f"Corte por URL ({num} corte(s))",
                    lambda log: [
                        c.folder_name
                        for c in run_url_pipeline(youtube_url=url, profile_id=pid, num_clips=num, log=log)
                    ],
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/batch/week":
                pid = body.get("profile_id") or get_active_profile_id()
                days = max(1, min(21, int(body.get("days", 7) or 7)))
                times = body.get("daily_times") or ["12:00", "19:00"]
                plats = body.get("platforms") or ["youtube", "tiktok", "kwai"]
                ok = JOBS.start_job(
                    f"Lote Semanal ({days} dias)",
                    lambda log: run_weekly_batch(
                        profile_id=pid, days=days, daily_times=times, platforms=plats, log=log
                    ),
                )
                if not ok:
                    self._send_json({"error": "Já existe uma geração em andamento."}, status=409)
                    return
                self._send_json({"ok": True})
                return

            if path == "/api/publish":
                pid = body.get("profile_id") or get_active_profile_id()
                folder = str(body.get("folder_name") or "")
                plats = list(body.get("platforms") or ["youtube"])
                res = publish_clip_now(folder_name=folder, platforms=plats, profile_id=pid)
                self._send_json({"results": res})
                return

            if path == "/api/agenda":
                pid = body.get("profile_id") or get_active_profile_id()
                item = schedule_existing_clip(
                    folder_name=str(body.get("folder_name") or ""),
                    scheduled_at_iso=str(body.get("scheduled_at") or ""),
                    platforms=list(body.get("platforms") or ["youtube"]),
                    profile_id=pid,
                )
                self._send_json({"item": item})
                return

            if path == "/api/autopilot":
                pid = body.get("profile_id") or get_active_profile_id()
                cfg = save_autopilot_config(body, profile_id=pid)
                self._send_json({"autopilot": cfg})
                return

            if path == "/api/accounts/youtube/connect":
                prof = get_profile(body.get("profile_id"))
                res = authorize_youtube(prof.credentials_dir)
                self._send_json(res)
                return

            if path == "/api/accounts/youtube/disconnect":
                prof = get_profile(body.get("profile_id"))
                disconnect_youtube(prof.credentials_dir)
                self._send_json({"ok": True})
                return

            if path == "/api/accounts/tiktok/complete":
                prof = get_profile(body.get("profile_id"))
                res = complete_tiktok_oauth_from_url(str(body.get("pasted_value") or ""), prof.credentials_dir)
                self._send_json({"ok": True, "display_name": res.get("display_name", "")})
                return

            if path == "/api/accounts/tiktok/disconnect":
                prof = get_profile(body.get("profile_id"))
                disconnect_tiktok(prof.credentials_dir)
                self._send_json({"ok": True})
                return

            if path == "/api/settings/env":
                _update_env_file(body)
                self._send_json(_get_env_status())
                return

            self._send_json({"error": "Rota POST não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_PUT(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path.startswith("/api/profiles/"):
                pid = urllib.parse.unquote(path[len("/api/profiles/") :])
                prof = update_profile(pid, body)
                self._send_json({"profile": prof.to_dict()})
                return
            self._send_json({"error": "Rota PUT não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        profile_id = (qs.get("profile_id") or [None])[0]
        try:
            if path.startswith("/api/profiles/"):
                pid = urllib.parse.unquote(path[len("/api/profiles/") :])
                delete_profile(pid)
                self._send_json({"ok": True})
                return

            if path.startswith("/api/clips/"):
                folder = urllib.parse.unquote(path[len("/api/clips/") :])
                if ".." in folder or "/" in folder or "\\" in folder:
                    self._send_json({"error": "Nome de pasta inválido"}, status=400)
                    return
                prof = get_profile(profile_id)
                target = (prof.output_dir / folder).resolve()
                if target.exists() and str(target).startswith(str(prof.output_dir.resolve())):
                    shutil.rmtree(target)
                self._send_json({"ok": True})
                return

            if path.startswith("/api/agenda/"):
                item_id = urllib.parse.unquote(path[len("/api/agenda/") :])
                ok = delete_agenda_item(item_id, profile_id=profile_id)
                self._send_json({"ok": ok})
                return

            self._send_json({"error": "Rota DELETE não encontrada"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def run_server(port: int | None = None, open_browser: bool = True) -> None:
    cfg = AppConfig.load()
    bind_port = int(port or cfg.web_port or 8780)
    worker = SchedulerWorker(interval_seconds=30, log=JOBS.add_log)
    worker.start()

    server = ThreadingHTTPServer(("127.0.0.1", bind_port), AutoCorteHandler)
    url = f"http://127.0.0.1:{bind_port}"
    print(f"✂️  AutoCorte IA Studio rodando em {url}", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        server.server_close()


if __name__ == "__main__":
    run_server()
