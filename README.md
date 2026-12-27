# ✂️ AutoCorte IA Studio

> **Estúdio automatizado de cortes verticais 9:16 (TikTok, YouTube Shorts, Reels e Kwai) guiado por Nicho — com Smart Face Tracking 2D, Intro Viral narrada por IA, legendas dinâmicas palavra-por-palavra e Piloto Automático 24/7.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%202D%20Tracking-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-1080x1920%209%3A16-007808?logo=ffmpeg&logoColor=white)
![Gemini & Groq](https://img.shields.io/badge/IA-Gemini%20%2B%20Groq%20Failover-FACC15?logo=google&logoColor=black)
![Tests](https://img.shields.io/badge/Tests-28%2F28%20Passing-22C55E)

---

## 🎯 Visão Geral

O **AutoCorte IA Studio** transforma vídeos longos do YouTube (podcasts, entrevistas, palestras, stand-up, debates esportivos e mais) em **cortes verticais 9:16 (`1080×1920`, priorizando 40s–60s para ritmo ágil ou até 88s quando a história sustenta)** otimizados para **TikTok, YouTube Shorts, Reels e Kwai** — **de forma automática a partir da escolha do nicho**.

> ⚠️ **Nota sobre políticas das plataformas:** a elegibilidade a programas de monetização depende das regras vigentes de cada plataforma (originalidade, transformação editorial, direitos autorais e critérios de conta), não apenas da duração do vídeo.

```text
[Escolha do Nicho / Canal]
        │
        ▼
🔎 Descoberta Automática no YouTube (yt-dlp + anti-repetição)
        │
        ▼
📄 Transcrição Ultra-Rápida (YouTube json3/vtt ──► fallback Groq Whisper)
        │
        ▼
🧠 IA Caçadora de Momentos Virais (Gemini ↔ Groq + validação semântica pela fala)
        │
        ▼
🎙️ Intro Viral Única por Vídeo (Edge-TTS neural grátis + transição whoosh/impacto)
        │
        ▼
🎯 Smart Face Tracking 2D + Split-Screen Automático (YuNet OpenCV 5 em CPU)
        │
        ▼
✨ Render 9:16 FFmpeg (Legendas estilo TikTok + Manchete + Loudnorm)
        │
        ▼
🚀 Publicação & Agendamento (YouTube publishAt nativo • TikTok API v2 • Kwai 1-clique)
```

---

## ✨ Principais Recursos

### 🎭 100% Automático por Nicho (Multi-Canais Isolados)
- Crie quantos canais quiser em `profiles/<id>/`, cada um com **pasta de cortes, histórico anti-repetição (`historico_videos.json`), agenda, piloto automático e contas YouTube/TikTok próprias**.
- **9 templates de nicho prontos** (só escolher e rodar):
  - 🎙️ Podcasts & Entrevistas BR
  - 💰 Finanças, Negócios & Riqueza
  - 🧠 Mentalidade, Psicologia & Estoicismo
  - 😂 Humor, Stand-Up & Comédia
  - ⚽ Futebol, Esportes & Resenha
  - 💻 Tecnologia, IA & Futuro
  - 🔥 Curiosidades, Ciência & Mistérios
  - 🙏 Fé, Reflexão & Pregações
  - ✨ Personalizado / Livre
- Suporta opcionalmente **canais favoritos do YouTube** (`@handle`) ou **colar qualquer link manual**.

### 🧠 Seleção Cirúrgica de Cortes Virais com IA
- **Failover automático entre modelos ativos do Gemini** (`gemini-3.5-flash-lite → 3.1-flash-lite → 3.8-flash → 3.5-flash → 3.7-flash → 3.6-flash`, pulando modelos descontinuados automaticamente) e **Groq (`llama-3.3-70b-versatile`)**, logando claramente qual modelo respondeu e o motivo de cada falha (sem vazar chaves).
- **Schema estruturado Pydantic (`response_schema`)** garantindo JSON válido e timestamps precisos em segundos.
- **Ritmo e entrega rápida:** prioriza cortes de **40–60s** (usando até 88s apenas quando a história sustenta), penaliza enrolação/estatísticas longas entre o gancho e a resposta, e exige que a promessa do título/intro seja respondida dentro do corte.
- **Fechamento em frase completa + validação pós-seleção:** estende ou recua automaticamente para fronteiras de frase completa e apara qualquer final incompleto antes de renderizar, além de aplicar **jump cuts suaves** em pausas longas de silêncio (`>= 0,95s`).
- **Ancoragem semântica pela fala real (`opening_quote`)** e **filtro anti-vinheta / anti-encerramento** (bloqueia aberturas, avisos legais, patrocínios e telas de *"Assista Também"*).

### 🎙️ Intro Viral Única por Vídeo (Retenção nos 3 Primeiros Segundos)
- Para cada corte, a IA escreve uma frase única de abertura sobre o assunto exato do vídeo (ex: *"Olha o que ele falou sobre trabalhar em navios!"*).
- Narrada com voz neural brasileira gratuita (**Edge-TTS**: Antônio ou Francisca), acompanhada de **zoom punch-in** no frame real do corte, **legendas gigantes posicionadas na faixa inferior segura (nunca cobrindo olhos/boca)**, **whoosh + sub-impacto cinematográfico** e micro-flash na virada pro corte.

### 🎯 Smart Face Tracking 2D + Split-Screen Conservador (Roda em CPU!)
- Detecção neural **YuNet (`FaceDetectorYN` no OpenCV 5)** carregada em memória (100% compatível com caminhos acentuados no Windows) sem exigir GPU dedicada.
- **Deduplicação de rostos (NMS/IoU + proximidade)** e **trava de zero sobreposição horizontal** entre painéis: impede completamente duplicar a mesma pessoa ou gerar grades com 3–4 painéis.
- **Split-Screen máximo de 2 painéis (conservador):** só entra quando há **exatamente 2 pessoas relevantes em lados opostos E participação ativa das duas**, com **histerese temporal mínima (~1,75s)** para evitar alternância frenética. Na dúvida, mantém **tela cheia focada no falante ativo** (ou no rosto maior/mais central).
- **Recorte seguro contra QR Codes, banners de patrocinador e lower-thirds**, preservando margem limpa nas bordas.
- Também suporta modos **Split-Blur** (vídeo 16:9 centralizado sobre fundo desfocado) e **Centralizado**.

### 💬 Legendas Dinâmicas Estilo TikTok & Áudio Profissional
- Sincronização palavra-por-palavra via **Groq Whisper (`whisper-large-v3-turbo`)** ou timestamps `json3` nativos do YouTube, com **normalização de números e expressões** (`50/50`, `50%`, `R$50`, `2 milhões`) e remoção de marcadores ruidosos (`>>`, `[Música]`).
- Destaque colorido na palavra falada com posicionamento dinâmico seguro (sem cobrir o rosto do falante no split-screen), manchete compacta no topo seguro, `@handle` discreto e **normalização de áudio (`loudnorm -14 LUFS`)**.

### 📅 Lote Semanal 1-Clique & Piloto Automático 24/7
- **Lote Semanal:** gera e agenda 3, 7 ou 14 dias de cortes de uma vez só.
- **YouTube Data API v3 (`publishAt`):** sobe já agendado nativamente no YouTube (publica mesmo com o PC desligado!).
- **TikTok Content Posting API v2** (`inbox` ou `direct`) + pacote pronto **Kwai** (`kwai_pronto.txt`).
- **Piloto Automático no Windows:** `PILOTO_AUTOMATICO.bat` + `INSTALAR_INICIO_WINDOWS.bat` / `REMOVER_INICIO_WINDOWS.bat`.

---

## 🚀 Instalação Rápida (Windows / PowerShell)

### 1. Clonar e instalar dependências
```powershell
git clone https://github.com/AlanSilva232/autocorte-ia-studio.git
cd autocorte-ia-studio

python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```
> O `imageio-ffmpeg` já inclui o binário do FFmpeg automaticamente — não é necessário instalar FFmpeg manualmente no PATH do Windows.

### 2. Configurar chaves gratuitas de IA
```powershell
Copy-Item .env.example .env
```
Preencha no `.env` (ou direto pela aba **⚙️ Canal, Contas & APIs** no Painel Web):
- **`GEMINI_API_KEY`** *(gratuita)* — [Google AI Studio](https://aistudio.google.com/apikey)
- **`GROQ_API_KEY`** *(gratuita, recomendada)* — [Groq Console](https://console.groq.com/keys) (failover de LLM + Whisper ultra-rápido para legendas)

*(Opcional para publicação automática)*:
- **YouTube:** salve o OAuth JSON (App para computador) do Google Cloud Console em `credentials/youtube_client_secret.json` e conecte cada canal pelo painel.
- **TikTok:** configure `TIKTOK_CLIENT_KEY` e `TIKTOK_CLIENT_SECRET` no `.env`.

---

## 🖥️ Como Usar

### 1. Painel Web Completo (Recomendado — 1 Clique)
Dê duplo clique em **`ABRIR_AUTOCORTE.bat`** (abre automaticamente `http://127.0.0.1:8780`):
1. Clique em **➕ Novo Canal por Nicho** e escolha o nicho desejado.
2. Clique em **🎬 GERAR CORTES AUTOMATICAMENTE PELO NICHO** (ou cole qualquer link do YouTube).
3. Revise os cortes na aba **🎞️ Biblioteca de Cortes**, publique em 1 clique ou preencha a semana inteira em **📦 Lote Semanal**.
4. Para automatizar tudo todos os dias, ative o **🤖 Piloto Automático** na aba **📅 Agenda & Piloto Automático**.

### 2. Linha de Comando (CLI)
```powershell
# Listar canais/perfis configurados
.\.venv\Scripts\python.exe main.py --list-profiles

# Gerar 1 corte 9:16 automaticamente pelo nicho do canal ativo
.\.venv\Scripts\python.exe main.py

# Gerar 3 cortes de um vídeo específico do YouTube
.\.venv\Scripts\python.exe main.py --url "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3

# Gerar e agendar uma semana inteira automaticamente (2 cortes por dia)
.\.venv\Scripts\python.exe main.py --batch-week --days 7 --times 12:00,19:00
```

### 3. Piloto Automático em Segundo Plano
- **`PILOTO_AUTOMATICO.bat`** — executa o agendador contínuo monitorando todos os canais ativos.
- **`INSTALAR_INICIO_WINDOWS.bat`** / **`REMOVER_INICIO_WINDOWS.bat`** — ativa ou desativa a inicialização silenciosa junto com o Windows.

---

## 📁 Estrutura do Projeto

```text
autocorte-ia-studio/
├── web_app.py                     # Painel Web local (HTTP nativo, porta 8780)
├── main.py                        # Interface de linha de comando (CLI)
├── scheduler_daemon.py            # Daemon de Piloto Automático 24/7
├── ABRIR_AUTOCORTE.bat            # Atalho 1-clique para o Painel Web
├── PILOTO_AUTOMATICO.bat          # Atalho para o Piloto Automático
├── INSTALAR_INICIO_WINDOWS.bat    # Instala inicialização automática no Windows
├── REMOVER_INICIO_WINDOWS.bat     # Remove inicialização automática
├── assets/models/                 # Modelo neural leve YuNet (OpenCV 5)
├── src/
│   ├── config.py                  # Configurações globais e carregamento do .env
│   ├── models.py                  # Dataclasses (SourceVideo, ViralClipPlan, WordTiming...)
│   ├── profiles.py                # Multi-canais e 9 templates prontos de nicho
│   ├── history.py                 # Histórico anti-repetição de vídeos e intervalos
│   ├── video_discovery.py         # Busca automática por nicho + canais favoritos (yt-dlp)
│   ├── transcriber.py             # Transcrição YouTube json3/vtt + Groq Whisper
│   ├── clip_selector.py           # Caçador de momentos virais (Gemini/Groq + Pydantic)
│   ├── intro_generator.py         # Intro viral única (Edge-TTS + whoosh SFX + zoom)
│   ├── face_tracker.py            # Smart Face Tracking 2D + Split-Screen (YuNet)
│   ├── caption_renderer.py        # Legendas dinâmicas estilo TikTok + manchete + SRT
│   ├── video_cutter.py            # Download por seção + renderizador 9:16 FFmpeg
│   ├── pipeline.py                # Orquestração completa por nicho e por URL
│   ├── scheduler.py               # Agenda, Lote Semanal e Piloto Automático
│   └── publishers/
│       ├── youtube_publisher.py   # YouTube Data API v3 (OAuth2 + publishAt nativo)
│       ├── tiktok_publisher.py    # TikTok Content Posting API v2 (inbox/direct)
│       └── kwai_packager.py       # Pacote 1-clique para Kwai
└── tests/
    └── test_autocorte.py          # Testes unitários e end-to-end (renderização 9:16 real)
```

---

## 🧪 Testes Automatizados

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
A suíte valida parsers `json3`/`vtt`, histórico anti-repetição, CRUD multi-perfis, schema/reparo JSON + ancoragem semântica de citações, proteção de Split-Screen contra corte de 1 pessoa, renderização real `1080×1920` (com e sem Intro Viral) e endpoints do Painel Web.

---

## 🔒 Segurança & Privacidade

O [`.gitignore`](.gitignore) garante que arquivos sensíveis e mídia gerada **nunca** sejam enviados ao repositório:
- `.env` (chaves de API Gemini, Groq e TikTok)
- `credentials/` (segredos OAuth e tokens de YouTube/TikTok)
- `profiles/`, `output/`, `tmp/` e `.venv/`
