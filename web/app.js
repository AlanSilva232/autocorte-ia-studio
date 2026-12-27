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
      STATE.clips = data.clips;
      grid.innerHTML = data.clips.map((c, i) => {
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
              <button class="btn-ghost" onclick="copyText(STATE.clips[${i}].caption_copy || '')">📋 Legenda</button>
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
