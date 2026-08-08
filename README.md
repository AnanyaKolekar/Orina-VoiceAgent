# Orina · Voice Agent

<p align="center">
  <strong>Intelligence in every breath.</strong><br/>
  A web assistant that listens, thinks with Groq, and speaks—while keeping your tasks and memories close.
</p>

<p align="center">
  <a href="https://orina-voiceagent.onrender.com" target="_blank">
    <img src="https://img.shields.io/badge/Live%20Demo-Render-blue?style=for-the-badge&logo=render" alt="Live Demo on Render" />
  </a>
</p>

> 🚀 **Live Demo:** [https://orina-voiceagent.onrender.com](https://orina-voiceagent.onrender.com)

---


## What is Orina?

**Orina** is a single-file **Flask** application that powers a dark, glassmorphic chat UI. You can type or use your microphone; the backend uses **Groq** for fast LLM replies with **tool calling**, **Whisper** for speech-to-text, and your **browser** for text-to-speech—no extra TTS service required.

| Capability | Description |
|------------|-------------|
| **Chat** | Natural conversation with a consistent persona (Orina). |
| **Voice** | Record audio in the browser → Whisper transcription → same brain as text chat. |
| **Live captions** | While recording (Chrome/Edge), Web Speech API can mirror what you say in the input field. |
| **To-do tools** | Add, list, update, and delete tasks—persisted in `tasks.json`. |
| **Memory** | Store and recall personal notes—persisted in `memory.json`. |
| **Clean replies** | Server-side sanitization avoids leaking raw tool markup into the UI. |

---

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[Orina UI]
    STT[Web Speech captions]
    TTS[Speech Synthesis]
  end
  subgraph Flask["Flask · voice.py"]
    Chat["/chat"]
    Voice["/voice"]
  end
  subgraph Groq
    LLM[Llama chat + tools]
    WSP[Whisper STT]
  end
  UI -->|JSON| Chat
  UI -->|audio + transcript hint| Voice
  Chat --> LLM
  Voice --> WSP
  WSP --> LLM
  LLM -->|text| UI
  UI --> TTS
```

---

## Tech stack

- **Python 3.12+** (3.10+ should work)
- **[Flask](https://flask.palletsprojects.com/)** — HTTP server and embedded UI
- **[Groq](https://groq.com/)** — Chat completions + function tools + Whisper transcription
- **[python-dotenv](https://pypi.org/project/python-dotenv/)** — Load `.env` beside `voice.py`

---

## Project layout

```
Voice-Agent/
├── voice.py           # App, routes, UI template, agent logic
├── requirements.txt   # Python dependencies
├── .env               # Your secrets (create locally; gitignored)
├── .gitignore
├── tasks.json         # Created at runtime — to-do list
└── memory.json        # Created at runtime — saved memories
```

---

## Quick start

### 1. Clone or copy the project

```bash
cd /path/to/Voice-Agent
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq

Create a file named **`.env`** in the **same directory as `voice.py`**:

```env
GROQ_API_KEY=gsk_your_key_here
```

Optional overrides:

```env
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_WHISPER_MODEL=whisper-large-v3
```

Get an API key from **[Groq Console](https://console.groq.com/keys)**.

> **Alternative:** export the key in your shell instead of using `.env`:
> ```bash
> export GROQ_API_KEY='gsk_...'
> ```

### 5. Run the server

```bash
python voice.py
```

Open **[http://127.0.0.1:5001](http://127.0.0.1:5001)** in your browser (Chrome or Edge recommended for voice + captions).

---

## 🚀 Deployment

The project is configured for deployment on **Render**:

- **Live URL:** [https://orina-voiceagent.onrender.com](https://orina-voiceagent.onrender.com)
- **Start Command:** `gunicorn voice:app`
- **Environment Variables Required:** `GROQ_API_KEY`

---


## Environment variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `GROQ_API_KEY` | **Yes** | — | Authenticates all Groq API calls |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Chat model (must support tool use on your account) |
| `GROQ_WHISPER_MODEL` | No | `whisper-large-v3` | Audio transcription model |

---

## HTTP API (for integrations)

| Method | Path | Body | Response |
|--------|------|------|----------|
| `GET` | `/` | — | Single-page Orina UI |
| `POST` | `/chat` | JSON `{ "message": "..." }` | JSON `{ "response": "..." }` |
| `POST` | `/voice` | `multipart/form-data`: `audio` (file), `transcript` (optional text fallback) | JSON `{ "transcription": "...", "response": "..." }` |

The server listens on **`0.0.0.0:5001`** so other devices on your LAN can reach it if your firewall allows it.

---

## Tips for the best experience

1. **Click or tap the page once** after load so the browser can unlock speech synthesis.
2. **Speak for at least a second or two** before stopping the mic so Whisper receives enough audio.
3. If Whisper hiccups, **live captions** are sent as `transcript` so Orina can still respond from what the browser heard.
4. On **Linux**, if TTS is silent, install `speech-dispatcher` / `espeak-ng` and use **Chromium** or **Chrome**.

---

## Troubleshooting

| Symptom | What to check |
|---------|----------------|
| `GROQ_API_KEY is not set` | `.env` exists next to `voice.py`, contains `GROQ_API_KEY=...`, file is saved (not 0 bytes), or export the variable in the same terminal. |
| Voice always fails | Tab microphone permission, HTTPS/localhost, terminal logs for `Whisper failed`. |
| No spoken reply | System volume, tab not muted, try Chrome; Orina still returns **text** in the chat bubble. |
| Model / tool errors | Pick a model that supports **tool use** on Groq; see [Groq models](https://console.groq.com/docs/models). |

---

## Security

- **Never commit** `.env` or real API keys.
- This demo keeps **one global conversation** in memory; a production app would isolate sessions per user.

---

## License

This project is provided as-is for learning and local use. Add a `LICENSE` file if you redistribute.

---

<p align="center">
  Built with care · <strong>Orina</strong>
</p>
