import asyncio
from contextlib import asynccontextmanager
from typing import Optional

import sounddevice as sd
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from tts_backends.local_xtts import get_local_xtts_backend, list_voice_files
from translator import TranslatorConfig, TranslatorSession

@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    get_local_xtts_backend().start()
    heartbeat_task = asyncio.create_task(_heartbeat())
    try:
        yield
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        get_local_xtts_backend().stop()


app = FastAPI(title="Realtime Translator", lifespan=_lifespan)

# ── State ─────────────────────────────────────────────────────────────────────

_session: Optional[TranslatorSession] = None
_clients: list[WebSocket] = []
_loop: Optional[asyncio.AbstractEventLoop] = None

# ── Broadcast ─────────────────────────────────────────────────────────────────

async def _broadcast(event: dict):
    dead = []
    for ws in _clients:
        try:
            await ws.send_json(event)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in _clients:
            _clients.remove(ws)

def _on_event(event: dict):
    if _loop:
        asyncio.run_coroutine_threadsafe(_broadcast(event), _loop)

# ── Startup ───────────────────────────────────────────────────────────────────

async def _heartbeat():
    tick = 0
    while True:
        await asyncio.sleep(0.1)
        if _session and _session.running:
            level = _session.metrics.get("input_level", 0.0)
            await _broadcast({"type": "level", "value": level})
            tick += 1
            if tick >= 10:
                tick = 0
                await _broadcast({"type": "metrics", "data": _session.snapshot()})

# ── Devices / Languages ───────────────────────────────────────────────────────

@app.get("/api/devices")
def get_devices():
    devs = sd.query_devices()
    result: dict = {"inputs": [], "outputs": []}
    for i, d in enumerate(devs):
        entry = {"id": i, "name": d["name"]}
        if d["max_input_channels"] > 0:
            result["inputs"].append(entry)
        if d["max_output_channels"] > 0:
            result["outputs"].append(entry)
    return result

LANGUAGES = {
    "af": "Afrikaans", "ar": "Arabic", "hy": "Armenian", "az": "Azerbaijani",
    "be": "Belarusian", "bs": "Bosnian", "bg": "Bulgarian", "ca": "Catalan",
    "zh": "Chinese", "hr": "Croatian", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "et": "Estonian", "fi": "Finnish",
    "fr": "French", "gl": "Galician", "de": "German", "el": "Greek",
    "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "is": "Icelandic",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese", "kn": "Kannada",
    "kk": "Kazakh", "ko": "Korean", "lv": "Latvian", "lt": "Lithuanian",
    "mk": "Macedonian", "ms": "Malay", "mr": "Marathi", "mi": "Māori",
    "ne": "Nepali", "nb": "Norwegian", "fa": "Persian", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sr": "Serbian",
    "sk": "Slovak", "sl": "Slovenian", "es": "Spanish", "sw": "Swahili",
    "sv": "Swedish", "tl": "Tagalog", "ta": "Tamil", "th": "Thai",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese",
    "cy": "Welsh",
}

@app.get("/api/languages")
def get_languages():
    return [{"code": k, "name": v} for k, v in sorted(LANGUAGES.items(), key=lambda x: x[1])]


@app.get("/api/tts/local/status")
def get_local_tts_status():
    backend = get_local_xtts_backend()
    return backend.status()


@app.get("/api/tts/local/voices")
def get_local_tts_voices():
    backend = get_local_xtts_backend()
    voices = backend.voices() or list_voice_files()
    return {"voices": voices}

# ── Session control ───────────────────────────────────────────────────────────

class StartReq(BaseModel):
    input_device: int
    output_device: int
    target_language: str = "en"
    output_sample_rate: int = 48000
    tts_provider: str = "openai"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "marin"
    save_wav: bool = True

@app.post("/api/start")
async def api_start(req: StartReq):
    global _session
    if _session and _session.running:
        return JSONResponse({"error": "Session already running"}, status_code=400)
    config = TranslatorConfig(
        input_device=req.input_device,
        output_device=req.output_device,
        target_language=req.target_language,
        output_sample_rate=req.output_sample_rate,
        tts_provider=req.tts_provider,
        tts_model=req.tts_model,
        tts_voice=req.tts_voice,
        save_wav=req.save_wav,
    )
    _session = TranslatorSession(config, _on_event)
    _session.start()
    return {"ok": True}

@app.post("/api/stop")
async def api_stop():
    global _session
    if not _session or not _session.running:
        return JSONResponse({"error": "No active session"}, status_code=400)
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _session.stop)
    return {"ok": True}

@app.get("/api/status")
def api_status():
    if not _session:
        return {"running": False, "metrics": None}
    return {"running": _session.running, "metrics": _session.snapshot()}

# ── WebSocket ─────────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.append(ws)
    if _session:
        await ws.send_json({"type": "status", "running": _session.running, "message": "Connected"})
        await ws.send_json({"type": "metrics", "data": _session.snapshot()})
    else:
        await ws.send_json({"type": "status", "running": False, "message": "Ready"})
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if ws in _clients:
            _clients.remove(ws)

# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.get("/")
async def dashboard():
    with open("static/index.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, reload=False)
