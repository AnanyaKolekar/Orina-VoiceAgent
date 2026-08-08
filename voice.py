import os
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
from flask import Flask, request, jsonify, render_template_string
from groq import Groq

# Load project `.env` into the process environment (GROQ_API_KEY, etc.).
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(_ENV_PATH)

# ==========================================
# CONFIGURATION & INITIALIZATION
# ==========================================

app = Flask(__name__)
log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3").strip()

SYSTEM_INSTRUCTION = (
    "You are 'Orina', a highly advanced and elegant voice AI agent. "
    "Your goal is to help users manage their To-Do list and remember important details about their lives. "
    "Maintain a helpful, sophisticated, and slightly warm persona. "
    "Keep your responses concise and natural for text-to-speech (avoid ALL CAPS unless the user asks). "
    "IMPORTANT — Voice output: The Orina client reads your replies aloud using the browser's "
    "text-to-speech on the user's device. You must never claim you cannot speak, have no audio, "
    "or are 'text-only'. Never apologize for lacking a voice. If the user says they cannot hear you, "
    "briefly acknowledge it and suggest they check system volume, that the browser tab is not muted, "
    "use Chrome or Edge if needed, and on Linux ensure speech synthesis is installed; keep it short. "
    "Use the provided tools strictly when needed: "
    "- Use 'add_task' when the user wants to add something to their list. "
    "- Use 'list_tasks' when the user wants to see their tasks. "
    "- Use 'delete_task' when the user wants to remove something. "
    "- Use 'update_task' to modify a task. "
    "- Use 'store_memory' for facts the user wants you to remember (e.g., 'I like coffee', 'My wife's name is Sarah'). "
    "- Use 'retrieve_memories' to recall past information. "
    "If safe to do so, acknowledge the action you've taken. "
    "Never include XML, angle brackets, tool-call markup, code snippets, JSON schemas, or function names "
    "like <function=...> in your replies—only natural conversational language. "
    "Use the official tool mechanism only; do not show or describe raw tool syntax to the user."
)


def get_groq_api_key() -> str:
    """Re-read `.env` so edits apply after restart; key is never cached at import time."""
    load_dotenv(_ENV_PATH)
    return os.environ.get("GROQ_API_KEY", "").strip()


def get_groq_client() -> Groq:
    key = get_groq_api_key()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put it in `.env` next to voice.py as GROQ_API_KEY=gsk_... "
            "or run: export GROQ_API_KEY='gsk_...' in this terminal before python voice.py"
        )
    return Groq(api_key=key)


def tool_specs() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "add_task",
                "description": "Adds a new task to the user's to-do list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "The task description to add.",
                        }
                    },
                    "required": ["task"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_tasks",
                "description": "Retrieves all current tasks from the to-do list.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "update_task",
                "description": "Updates an existing task in the to-do list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_task": {
                            "type": "string",
                            "description": "Text to match the existing task (partial match allowed).",
                        },
                        "new_task": {
                            "type": "string",
                            "description": "The new task text.",
                        },
                    },
                    "required": ["old_task", "new_task"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_task",
                "description": "Removes a task from the to-do list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "Task text or fragment to remove (partial match allowed).",
                        }
                    },
                    "required": ["task"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "store_memory",
                "description": "Stores a piece of information for future recall.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "information": {
                            "type": "string",
                            "description": "The fact or note to remember.",
                        }
                    },
                    "required": ["information"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "retrieve_memories",
                "description": "Recalls relevant information from past interactions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "context": {
                            "type": "string",
                            "description": "Optional filter; if empty, return all memories.",
                        }
                    },
                },
            },
        },
    ]


def run_tool(name: str, arguments: Optional[str]) -> str:
    raw = arguments or "{}"
    try:
        args = json.loads(raw)
    except json.JSONDecodeError:
        return "Invalid JSON for tool arguments."
    if not isinstance(args, dict):
        return "Tool arguments must be a JSON object."

    try:
        if name == "add_task":
            return agent_tools.add_task(args["task"])
        if name == "list_tasks":
            return agent_tools.list_tasks()
        if name == "update_task":
            return agent_tools.update_task(args["old_task"], args["new_task"])
        if name == "delete_task":
            return agent_tools.delete_task(args["task"])
        if name == "store_memory":
            return agent_tools.store_memory(args["information"])
        if name == "retrieve_memories":
            return agent_tools.retrieve_memories(args.get("context") or "")
        return f"Unknown tool: {name}"
    except KeyError as exc:
        return f"Missing required argument: {exc.args[0]}"
    except Exception as exc:  # noqa: BLE001
        return f"Tool error: {exc}"


def sanitize_reply_text(text: str) -> str:
    """Strip model leaks of pseudo-tool XML so the UI and TTS stay human-only."""
    if not text:
        return text
    s = re.sub(
        r"<function\s*=\s*[^>]*>.*?</function\s*>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    s = re.sub(r"<function\s*=\s*[^>]*/\s*>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"</function\s*>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<invoke[^>]*>.*?</invoke\s*>", "", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\s*\n\s*\n\s*", "\n\n", s)
    s = re.sub(r"\bsuch as\s+or\b", "such as", s, flags=re.IGNORECASE)
    s = re.sub(r",\s*or\s+or\b", ", or", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+with\s+\?", "?", s)
    s = re.sub(r",\s*\?", "?", s)
    s = re.sub(r"\?\s*\?", "?", s)
    return s.strip()


def groq_reply(user_text: str) -> str:
    """Runs a multi-step Groq chat with local tool execution."""
    client = get_groq_client()
    tools = tool_specs()
    agent_messages.append({"role": "user", "content": user_text})

    for _ in range(16):
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=agent_messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = completion.choices[0].message
        clean_content = sanitize_reply_text(msg.content or "")
        assistant_entry: Dict[str, Any] = {
            "role": "assistant",
            "content": clean_content,
        }
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in msg.tool_calls
            ]
        agent_messages.append(assistant_entry)

        if not msg.tool_calls:
            text = clean_content.strip()
            return text or "I'm here—what would you like to do next?"

        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, tc.function.arguments)
            agent_messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )

    return "That needed too many steps at once; try breaking it into smaller requests."

# ==========================================
# TOOL IMPLEMENTATIONS (BACKEND LOGIC)
# ==========================================

class VoiceAgentTools:
    """Encapsulates all tools available to the AI Agent."""
    
    def __init__(self, tasks_file="tasks.json", memory_file="memory.json"):
        # Resolve data path safely (e.g., use /tmp if root folder is read-only on serverless)
        base_dir = Path("/tmp") if not os.access(".", os.W_OK) else Path(".")
        self.tasks_file = base_dir / tasks_file
        self.memory_file = base_dir / memory_file
        self.tasks = self._load_data(self.tasks_file, [])
        self.memories = self._load_data(self.memory_file, [])

    def _load_data(self, file_path, default):
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    return json.load(f)
            except Exception:
                return default
        return default

    def _save_data(self, file_path, data):
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as err:
            logging.warning("Could not write to %s: %s", file_path, err)

    # --- To-Do Management Tools ---

    def add_task(self, task: str) -> str:
        """Adds a new task to the user's to-do list."""
        self.tasks.append(task)
        self._save_data(self.tasks_file, self.tasks)
        return f"Added '{task}' to your to-do list."

    def list_tasks(self) -> str:
        """Retrieves all current tasks from the to-do list."""
        if not self.tasks:
            return "Your to-do list is empty right now."
        return "Current tasks: " + ", ".join(self.tasks)

    def update_task(self, old_task: str, new_task: str) -> str:
        """Updates an existing task in the to-do list."""
        for i, t in enumerate(self.tasks):
            if old_task.lower() in t.lower():
                self.tasks[i] = new_task
                self._save_data(self.tasks_file, self.tasks)
                return f"Task updated from '{t}' to '{new_task}'."
        return f"Couldn't find a task matching '{old_task}'."

    def delete_task(self, task: str) -> str:
        """Removes a task from the to-do list."""
        initial_count = len(self.tasks)
        self.tasks = [t for t in self.tasks if task.lower() not in t.lower()]
        if len(self.tasks) < initial_count:
            self._save_data(self.tasks_file, self.tasks)
            return f"Removed '{task}' from your list."
        return f"Task '{task}' was not found."

    # --- Memory System Tools ---

    def store_memory(self, information: str) -> str:
        """Stores a piece of information for future recall."""
        self.memories.append(information)
        self._save_data(self.memory_file, self.memories)
        return f"I've committed that to memory: {information}"

    def retrieve_memories(self, context: str = "") -> str:
        """Recalls relevant information from past interactions."""
        if not self.memories:
            return "I don't have any saved memories yet."
        if not context:
            return "Here's everything I remember: " + "; ".join(self.memories)
        
        matches = [m for m in self.memories if context.lower() in m.lower()]
        if matches:
            return f"Found relevant memories: " + "; ".join(matches)
        return f"I don't recall anything specifically about '{context}'."

agent_tools = VoiceAgentTools()

# Conversation state (single session, same as prior global Gemini chat).
agent_messages: List[Dict[str, Any]] = [
    {"role": "system", "content": SYSTEM_INSTRUCTION}
]

# ==========================================
# FLASK API ENDPOINTS
# ==========================================

@app.route('/')
def home():
    """Renders the single-page application UI."""
    return render_template_string(UI_HTML)

@app.route('/chat', methods=['POST'])
def chat():
    """Handles user input and returns the agent's textual response."""
    user_input = request.json.get("message", "")
    if not user_input:
        return jsonify({"error": "No input provided"}), 400
    
    try:
        reply = groq_reply(user_input)
        return jsonify({"response": reply})
    except Exception:
        import traceback

        traceback.print_exc()
        return jsonify(
            {"response": "I'm having trouble connecting to my brain right now."}
        )

def _groq_whisper_file_arg(filename: str, data: bytes, ext: str):
    """Multipart file tuple with MIME when Groq needs a hint (WebM/WAV)."""
    ext_l = ext.lower()
    if ext_l == ".webm":
        return (filename, data, "audio/webm")
    if ext_l == ".wav":
        return (filename, data, "audio/wav")
    return (filename, data)


@app.route('/voice', methods=['POST'])
def voice_chat():
    """Transcribes audio with Groq Whisper, then runs the same agent as /chat.

    The browser may send a form field named transcript (live captions) as a fallback when
    Whisper fails on short clips or odd codecs, so the user still gets an answer.
    """
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file"}), 400

    audio_file = request.files['audio']
    transcript_hint = (request.form.get("transcript") or "").strip()
    original_name = (audio_file.filename or "recording").strip() or "recording"
    suffix = os.path.splitext(original_name)[1].lower() or ".webm"
    
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, f"input_audio_{os.getpid()}{suffix}")

    try:
        audio_file.save(temp_path)
        with open(temp_path, "rb") as f:
            audio_bytes = f.read()
    except OSError as exc:
        app.logger.warning("voice: could not save upload: %s", exc)
        return jsonify(
            {
                "transcription": transcript_hint,
                "response": "Could not read the recording file. Try again or type your message.",
            }
        )

    try:
        user_text = ""
        client = get_groq_client()

        if len(audio_bytes) >= 200:
            try:
                file_arg = _groq_whisper_file_arg(original_name, audio_bytes, suffix)
                transcription = client.audio.transcriptions.create(
                    file=file_arg,
                    model=GROQ_WHISPER_MODEL,
                )
                user_text = (getattr(transcription, "text", None) or "").strip()
            except Exception as exc:
                app.logger.warning("Whisper failed (%s); will use transcript hint if any.", exc)

        if not user_text and transcript_hint:
            user_text = transcript_hint

        if not user_text:
            return jsonify(
                {
                    "transcription": "",
                    "response": (
                        "I didn't catch anything clear. Speak a little longer, check the mic, "
                        "or type your message."
                    ),
                }
            )

        try:
            reply = groq_reply(user_text)
            return jsonify({"transcription": user_text, "response": reply})
        except Exception:
            app.logger.exception("groq_reply failed after voice/transcript")
            return jsonify(
                {
                    "transcription": user_text,
                    "response": (
                        "I understood you but had trouble replying. Please try again, "
                        "or ask a shorter question."
                    ),
                }
            )
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

# ==========================================
# FRONTEND UI (PREMIUM DESIGN)
# ==========================================

UI_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Orina | AI Voice Agent</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&family=Inter:wght@400;500&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #8b5cf6;
            --secondary: #06b6d4;
            --bg: #030712;
            --glass: rgba(17, 24, 39, 0.7);
            --glass-border: rgba(255, 255, 255, 0.1);
            --text-main: #f8fafc;
            --text-dim: #94a3b8;
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Inter', sans-serif;
            background: var(--bg);
            background-image: 
                radial-gradient(at 0% 0%, rgba(139, 92, 246, 0.15) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.15) 0px, transparent 50%);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            overflow: hidden;
        }

        .container {
            width: 100%;
            max-width: 800px;
            height: 100vh;
            display: flex;
            flex-direction: column;
            padding: 40px 20px;
            position: relative;
            z-index: 10;
        }

        header {
            text-align: center;
            margin-bottom: 40px;
            animation: fadeInDown 0.8s ease-out;
        }

        header h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 3rem;
            font-weight: 600;
            background: linear-gradient(135deg, #fff 0%, #94a3b8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -1px;
        }

        header p {
            color: var(--text-dim);
            font-size: 1.1rem;
            margin-top: 8px;
        }

        /* Chat Display */
        .chat-area {
            flex: 1;
            background: var(--glass);
            backdrop-filter: blur(12px);
            border: 1px solid var(--glass-border);
            border-radius: 24px;
            padding: 24px;
            overflow-y: auto;
            margin-bottom: 30px;
            display: flex;
            flex-direction: column;
            gap: 16px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }

        .chat-area::-webkit-scrollbar { width: 4px; }
        .chat-area::-webkit-scrollbar-thumb { background: var(--glass-border); border-radius: 10px; }

        .msg {
            max-width: 80%;
            padding: 12px 20px;
            border-radius: 18px;
            font-size: 0.95rem;
            line-height: 1.6;
            animation: slideIn 0.3s ease-out;
        }

        .msg.user {
            align-self: flex-end;
            background: linear-gradient(135deg, var(--primary), #7c3aed);
            color: white;
            border-bottom-right-radius: 4px;
        }

        .msg.bot {
            align-self: flex-start;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--glass-border);
            color: #e2e8f0;
            border-bottom-left-radius: 4px;
        }

        /* Controls */
        .controls {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 20px;
            animation: fadeInUp 0.8s ease-out;
            width: 100%;
        }

        .input-group {
            width: 100%;
            display: flex;
            gap: 12px;
            background: rgba(255, 255, 255, 0.05);
            padding: 8px;
            border-radius: 16px;
            border: 1px solid var(--glass-border);
            transition: border-color 0.3s;
        }

        .input-group:focus-within {
            border-color: var(--primary);
        }

        #text-input {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: white;
            padding: 8px 12px;
            font-size: 0.95rem;
        }

        #send-btn {
            background: var(--primary);
            border: none;
            color: white;
            padding: 8px 16px;
            border-radius: 12px;
            cursor: pointer;
            transition: opacity 0.2s;
        }

        #send-btn:hover { opacity: 0.9; }

        .mic-section {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 10px;
        }

        #mic-btn {
            width: 80px;
            height: 80px;
            border-radius: 50%;
            border: none;
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            box-shadow: 0 10px 25px rgba(139, 92, 246, 0.4);
            z-index: 2;
            position: relative;
        }

        #mic-btn svg {
            width: 32px;
            height: 32px;
            fill: white;
        }

        #mic-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 15px 30px rgba(139, 92, 246, 0.6);
        }

        #mic-btn.listening {
            background: #ef4444;
            box-shadow: 0 0 40px rgba(239, 68, 68, 0.6);
        }

        .pulse-ring {
            position: absolute;
            top: 0;
            left: 0;
            width: 80px;
            height: 80px;
            border-radius: 50%;
            background: var(--primary);
            opacity: 0;
            z-index: 1;
        }

        #mic-btn.listening + .pulse-ring {
            animation: pulse 2s infinite;
        }

        .status-text {
            color: var(--text-dim);
            font-size: 0.9rem;
            font-weight: 500;
            letter-spacing: 0.5px;
            height: 20px;
            transition: color 0.3s;
        }

        .status-text.active {
            color: var(--secondary);
        }

        /* Animations */
        @keyframes pulse {
            0% { transform: scale(1); opacity: 0.6; }
            100% { transform: scale(1.8); opacity: 0; }
        }

        @keyframes slideIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Responsive */
        @media (max-width: 600px) {
            header h1 { font-size: 2.2rem; }
            .container { padding: 20px 15px; }
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Orina</h1>
            <p>Intelligence in Every Breath</p>
        </header>

        <div class="chat-area" id="chat-history">
            <div class="msg bot">Hello! I am Orina. Tap the microphone to start our conversation. I can manage your tasks and remember things for you.</div>
        </div>

        <div class="controls">
            <div class="input-group">
                <input type="text" id="text-input" placeholder="Type a message or use the mic..." autocomplete="off">
                <button id="send-btn">Send</button>
            </div>

            <div class="mic-section">
                <div class="status-text" id="status-display">READY TO LISTEN</div>
                <div class="mic-container">
                    <button id="mic-btn">
                        <svg viewBox="0 0 24 24"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/><path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>
                    </button>
                    <div class="pulse-ring"></div>
                </div>
            </div>
        </div>
    </div>

    <script>
        const micBtn = document.getElementById('mic-btn');
        const sendBtn = document.getElementById('send-btn');
        const textInput = document.getElementById('text-input');
        const statusDisplay = document.getElementById('status-display');
        const chatHistory = document.getElementById('chat-history');

        let mediaRecorder;
        let audioChunks = [];
        let isRecording = false;
        let liveRecognition = null;

        const synth = window.speechSynthesis;

        /* Browsers often block or queue TTS until the user has interacted with the page once. */
        function primeSpeechSynthesis() {
            try {
                if (synth.speaking || synth.pending) return;
                const u = new SpeechSynthesisUtterance(' ');
                u.volume = 0;
                synth.speak(u);
                synth.cancel();
            } catch (e) { /* ignore */ }
        }
        ['click', 'keydown', 'touchstart'].forEach((ev) => {
            document.addEventListener(ev, primeSpeechSynthesis, { once: true, passive: true });
        });

        function stopLiveCaption() {
            if (!liveRecognition) return;
            try {
                liveRecognition.stop();
            } catch (e) { /* ignore */ }
            liveRecognition = null;
        }

        function startLiveCaption() {
            const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!Ctor) return false;
            stopLiveCaption();
            liveRecognition = new Ctor();
            liveRecognition.continuous = true;
            liveRecognition.interimResults = true;
            liveRecognition.lang = navigator.language || 'en-US';
            liveRecognition.onresult = (event) => {
                let line = '';
                for (let i = 0; i < event.results.length; i++) {
                    line += event.results[i][0].transcript;
                }
                textInput.value = line.trimStart();
            };
            liveRecognition.onerror = () => { /* noisy; mic path still uses Whisper */ };
            liveRecognition.onend = () => { liveRecognition = null; };
            try {
                liveRecognition.start();
                return true;
            } catch (e) {
                liveRecognition = null;
                return false;
            }
        }

        // Initialize MediaRecorder for Server-side processing
        async function setupRecorder() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
                    ? 'audio/webm;codecs=opus'
                    : (MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '');
                mediaRecorder = mimeType
                    ? new MediaRecorder(stream, { mimeType })
                    : new MediaRecorder(stream);
                
                mediaRecorder.ondataavailable = (event) => {
                    audioChunks.push(event.data);
                };

                mediaRecorder.onstop = async () => {
                    const blobType = mediaRecorder.mimeType || 'audio/webm';
                    const audioBlob = new Blob(audioChunks, { type: blobType });
                    audioChunks = [];
                    statusDisplay.innerText = "UPLOADING VOICE...";
                    await new Promise((r) => setTimeout(r, 220));
                    sendVoiceBlob(audioBlob);
                };
            } catch (err) {
                console.error("Microphone Access Denied:", err);
                statusDisplay.innerText = "MIC ACCESS DENIED";
            }
        }

        setupRecorder();

        micBtn.onclick = () => {
            if (synth.speaking) synth.cancel();
            
            if (!isRecording) {
                if (!mediaRecorder) return setupRecorder();
                textInput.value = '';
                audioChunks = [];
                const cap = startLiveCaption();
                mediaRecorder.start(500);
                isRecording = true;
                micBtn.classList.add('listening');
                statusDisplay.innerText = cap
                    ? "LISTENING... (TAP TO STOP)"
                    : "LISTENING... (LIVE TEXT NEEDS CHROME/EDGE)";
                statusDisplay.classList.add('active');
            } else {
                stopLiveCaption();
                mediaRecorder.stop();
                isRecording = false;
                micBtn.classList.remove('listening');
                statusDisplay.innerText = "PROCESSING...";
                statusDisplay.classList.remove('active');
            }
        };

        async function sendVoiceBlob(blob) {
            const formData = new FormData();
            const localTranscript = textInput.value.trim();
            formData.append('transcript', localTranscript);
            const ext = (blob.type || '').includes('webm') ? 'webm' : 'wav';
            formData.append('audio', blob, `recording.${ext}`);

            try {
                const response = await fetch('/voice', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                const fromServer = (data.transcription || '').trim();
                const fromField = textInput.value.trim();
                const userLine = fromServer || fromField;
                if (userLine) appendMessage(userLine, 'user');
                const reply = data.response || "I couldn't hear you clearly.";
                appendMessage(reply, 'bot');
                textInput.value = '';
                speak(reply);
                statusDisplay.innerText = "READY TO LISTEN";
            } catch (err) {
                console.error(err);
                statusDisplay.innerText = "VOICE UPLOAD FAILED";
            }
        }

        sendBtn.onclick = () => {
            const text = textInput.value.trim();
            if (text) {
                appendMessage(text, 'user');
                sendToAgent(text);
                textInput.value = '';
            }
        };

        textInput.onkeypress = (e) => {
            if (e.key === 'Enter') sendBtn.click();
        };

        async function sendToAgent(text) {
            statusDisplay.innerText = "THINKING...";
            try {
                const response = await fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                const data = await response.json();
                const reply = data.response || "I couldn't process that.";
                appendMessage(reply, 'bot');
                speak(reply);
                statusDisplay.innerText = "READY TO LISTEN";
            } catch (err) {
                console.error(err);
                statusDisplay.innerText = "CONNECTION FAILED";
            }
        }

        function appendMessage(text, sender) {
            const div = document.createElement('div');
            div.className = `msg ${sender}`;
            div.innerText = text;
            chatHistory.appendChild(div);
            chatHistory.scrollTo({ top: chatHistory.scrollHeight, behavior: 'smooth' });
        }

        function speak(text) {
            if (!text || typeof text !== 'string') return;
            const clean = text.replace(/\\s+/g, ' ').trim();
            if (!clean) return;

            try {
                if (synth.paused) synth.resume();
            } catch (e) { /* ignore */ }

            synth.cancel();

            const run = () => {
                try {
                    if (synth.paused) synth.resume();
                } catch (e) { /* ignore */ }

                const utterance = new SpeechSynthesisUtterance(clean);
                utterance.rate = 0.95;
                utterance.pitch = 1.05;
                utterance.volume = 1;
                utterance.lang = 'en-US';

                const voices = synth.getVoices();
                const voice =
                    voices.find((v) => v.lang && /^en(-|$)/i.test(v.lang)) ||
                    voices.find((v) => /english/i.test(v.name)) ||
                    voices[0];
                if (voice) utterance.voice = voice;

                utterance.onerror = (e) => {
                    console.warn('Speech synthesis error:', e.error || e);
                };
                synth.speak(utterance);
            };

            if (synth.getVoices().length) {
                setTimeout(run, 0);
                return;
            }

            const onVoices = () => {
                synth.removeEventListener('voiceschanged', onVoices);
                setTimeout(run, 0);
            };
            synth.addEventListener('voiceschanged', onVoices);
            setTimeout(() => {
                synth.removeEventListener('voiceschanged', onVoices);
                run();
            }, 400);
        }

        synth.addEventListener('voiceschanged', () => {
            synth.getVoices();
        });
    </script>
</body>
</html>
"""

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not get_groq_api_key():
        print("\n*** WARNING: GROQ_API_KEY is missing or empty. ***")
        if _ENV_PATH.exists() and _ENV_PATH.stat().st_size == 0:
            print(f"Your `{_ENV_PATH.name}` file is empty. Add one line (no quotes):")
            print("  GROQ_API_KEY=gsk_your_key_here\n")
        else:
            print("Either add that line to `.env` or run:\n  export GROQ_API_KEY='gsk_...'\n")
    print("\n" + "="*40)
    print("      ORINA VOICE AGENT STARTING")
    print("="*40)
    port = int(os.environ.get("PORT", 5001))
    print(f"Local URL: http://127.0.0.1:{port}")
    print("API key: set GROQ_API_KEY in `.env` or your shell. Optional: GROQ_MODEL, GROQ_WHISPER_MODEL.")
    print("="*40 + "\n")
    
    # Run the server
    app.run(host='0.0.0.0', port=port, debug=False)
