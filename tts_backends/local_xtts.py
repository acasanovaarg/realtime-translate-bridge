import argparse
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Iterator, Optional

try:
    from . import TTSBackendError, TTSChunk, TTS_SAMPLE_RATE
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tts_backends import TTSBackendError, TTSChunk, TTS_SAMPLE_RATE


MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_ENV_PYTHON = Path.home() / ".conda" / "envs" / "env-xtts" / "python.exe"
DEFAULT_VOICES_DIR = Path(__file__).resolve().parents[1] / "voices"
_LOCAL_BACKEND = None


def list_voice_files(voices_dir: Path = DEFAULT_VOICES_DIR) -> list[dict]:
    if not voices_dir.exists():
        return []
    voices = []
    for path in sorted(voices_dir.glob("*.wav")):
        voices.append({
            "id": path.stem,
            "name": path.stem.replace("_", " ").title(),
            "path": str(path),
        })
    return voices


class LocalXttsBackend:
    def __init__(
        self,
        voices_dir: Path = DEFAULT_VOICES_DIR,
        python_exe: Optional[Path] = None,
        model_name: str = MODEL_NAME,
    ):
        self.voices_dir = Path(voices_dir)
        self.python_exe = Path(
            python_exe
            or os.getenv("XTTS_PYTHON")
            or DEFAULT_ENV_PYTHON
        )
        self.model_name = model_name
        self._process: Optional[subprocess.Popen] = None
        self._reader: Optional[threading.Thread] = None
        self._stderr_reader: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 0
        self._responses: dict[int, queue.Queue] = {}
        self._stderr_tail: list[str] = []
        self._status = {
            "state": "stopped",
            "voices": list_voice_files(self.voices_dir),
            "model": self.model_name,
            "python": str(self.python_exe),
        }

    def start(self):
        with self._lock:
            if self._process and self._process.poll() is None:
                return
            if not self.python_exe.exists():
                self._status.update({
                    "state": "error",
                    "error": f"XTTS python not found: {self.python_exe}",
                })
                return

            cmd = [
                str(self.python_exe),
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                "--voices-dir",
                str(self.voices_dir),
                "--model-name",
                self.model_name,
            ]
            cache_dir = Path(__file__).resolve().parents[1] / ".xtts_cache"
            numba_cache_dir = cache_dir / "numba"
            temp_dir = cache_dir / "tmp"
            numba_cache_dir.mkdir(parents=True, exist_ok=True)
            temp_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.setdefault("NUMBA_CACHE_DIR", str(numba_cache_dir))
            env.setdefault("TMP", str(temp_dir))
            env.setdefault("TEMP", str(temp_dir))
            env.setdefault("TTS_HOME", os.getenv("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local"))
            self._status.update({"state": "starting", "error": None})
            self._process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self._reader = threading.Thread(target=self._read_stdout, daemon=True)
            self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
            self._reader.start()
            self._stderr_reader.start()

    def stop(self):
        with self._lock:
            process = self._process
            self._process = None
        if process and process.poll() is None:
            try:
                self._send_command({"type": "shutdown"}, timeout=1)
            except Exception:
                pass
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:
                process.kill()
        self._status["state"] = "stopped"

    def status(self) -> dict:
        process = self._process
        status = dict(self._status)
        if process and process.poll() is not None and status.get("state") not in {"stopped", "error"}:
            status["state"] = "error"
            status["error"] = f"XTTS worker exited with code {process.returncode}"
        status["stderr_tail"] = self._stderr_tail[-10:]
        if not status.get("voices"):
            status["voices"] = list_voice_files(self.voices_dir)
        return status

    def voices(self) -> list[dict]:
        status_voices = self._status.get("voices") or []
        return status_voices or list_voice_files(self.voices_dir)

    def synthesize(
        self,
        text: str,
        voice: str,
        language: str = "en",
        stop_event: Optional[object] = None,
    ) -> Iterator[TTSChunk]:
        self.start()
        if stop_event is not None and stop_event.is_set():
            return
        response = self._send_command({
            "type": "synthesize",
            "text": text,
            "voice": voice,
            "language": language,
        }, timeout=180)
        if not response.get("ok"):
            raise TTSBackendError(response.get("error", "Local XTTS failed"))
        if stop_event is not None and stop_event.is_set():
            return
        pcm = base64.b64decode(response["audio_b64"])
        yield TTSChunk(
            pcm=pcm,
            sample_rate=int(response.get("sample_rate") or TTS_SAMPLE_RATE),
            metadata=response.get("timings") or {},
        )

    def _send_command(self, payload: dict, timeout: float) -> dict:
        process = self._process
        if not process or process.poll() is not None or not process.stdin:
            raise TTSBackendError("Local XTTS worker is not running")
        with self._write_lock:
            self._next_id += 1
            request_id = self._next_id
            payload["id"] = request_id
            response_q: queue.Queue = queue.Queue(maxsize=1)
            self._responses[request_id] = response_q
            process.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
            process.stdin.flush()
        try:
            return response_q.get(timeout=timeout)
        except queue.Empty as e:
            raise TTSBackendError("Local XTTS timed out") from e
        finally:
            self._responses.pop(request_id, None)

    def _read_stdout(self):
        process = self._process
        if not process or not process.stdout:
            return
        for line in process.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._append_stderr(f"non-json stdout: {line.strip()}")
                continue
            request_id = msg.get("id")
            if request_id is not None:
                response_q = self._responses.get(int(request_id))
                if response_q:
                    response_q.put(msg)
                continue
            if msg.get("type") == "status":
                self._status.update(msg.get("data") or {})

    def _read_stderr(self):
        process = self._process
        if not process or not process.stderr:
            return
        for line in process.stderr:
            self._append_stderr(line.strip())

    def _append_stderr(self, line: str):
        if not line:
            return
        self._stderr_tail.append(line)
        if len(self._stderr_tail) > 40:
            del self._stderr_tail[:-40]


def get_local_xtts_backend() -> LocalXttsBackend:
    global _LOCAL_BACKEND
    if _LOCAL_BACKEND is None:
        _LOCAL_BACKEND = LocalXttsBackend()
    return _LOCAL_BACKEND


def _worker_status(write_json, **data):
    write_json({"type": "status", "data": data})


def _worker_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--voices-dir", required=True)
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args()

    protocol_out = sys.stdout
    sys.stdout = sys.stderr

    def write_json(payload: dict):
        protocol_out.write(json.dumps(payload, ensure_ascii=True) + "\n")
        protocol_out.flush()

    voices_dir = Path(args.voices_dir)
    voices = list_voice_files(voices_dir)
    _worker_status(
        write_json,
        state="loading",
        model=args.model_name,
        voices=voices,
        started_at=time.time(),
    )

    try:
        import numpy as np
        import torch
        from TTS.api import TTS

        load_started = time.perf_counter()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tts = TTS(args.model_name).to(device)
        model = tts.synthesizer.tts_model
        load_ms = (time.perf_counter() - load_started) * 1000.0

        voice_cache = {}
        voice_started = time.perf_counter()
        for voice in voices:
            gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
                audio_path=voice["path"],
                gpt_cond_len=tts.synthesizer.tts_config.gpt_cond_len,
                gpt_cond_chunk_len=tts.synthesizer.tts_config.gpt_cond_chunk_len,
                max_ref_length=tts.synthesizer.tts_config.max_ref_len,
                sound_norm_refs=tts.synthesizer.tts_config.sound_norm_refs,
            )
            voice_cache[voice["id"]] = {
                "gpt_cond_latent": gpt_cond_latent,
                "speaker_embedding": speaker_embedding,
            }
        voice_cache_ms = (time.perf_counter() - voice_started) * 1000.0

        _worker_status(
            write_json,
            state="ready",
            device=device,
            model=args.model_name,
            sample_rate=TTS_SAMPLE_RATE,
            voices=voices,
            model_load_ms=round(load_ms, 1),
            voice_cache_ms=round(voice_cache_ms, 1),
            voices_loaded=len(voice_cache),
        )

        for line in sys.stdin:
            try:
                msg = json.loads(line)
                request_id = msg.get("id")
                if msg.get("type") == "shutdown":
                    write_json({"id": request_id, "ok": True})
                    break
                if msg.get("type") != "synthesize":
                    write_json({"id": request_id, "ok": False, "error": "Unknown command"})
                    continue

                voice_id = msg.get("voice")
                if voice_id not in voice_cache:
                    write_json({
                        "id": request_id,
                        "ok": False,
                        "error": f"Unknown local voice: {voice_id}",
                    })
                    continue

                text = (msg.get("text") or "").strip()
                language = (msg.get("language") or "en").split("-")[0]
                if not text:
                    write_json({
                        "id": request_id,
                        "ok": True,
                        "sample_rate": TTS_SAMPLE_RATE,
                        "audio_b64": "",
                        "timings": {"synthesize_ms": 0.0, "audio_ms": 0.0, "rtf": 0.0},
                    })
                    continue

                cached = voice_cache[voice_id]
                synth_started = time.perf_counter()
                with torch.inference_mode():
                    outputs = model.inference(
                        text,
                        language,
                        cached["gpt_cond_latent"],
                        cached["speaker_embedding"],
                        temperature=tts.synthesizer.tts_config.temperature,
                        length_penalty=tts.synthesizer.tts_config.length_penalty,
                        repetition_penalty=tts.synthesizer.tts_config.repetition_penalty,
                        top_k=tts.synthesizer.tts_config.top_k,
                        top_p=tts.synthesizer.tts_config.top_p,
                    )
                wav = outputs["wav"]
                if torch.is_tensor(wav):
                    wav = wav.detach().cpu().numpy()
                wav = np.asarray(wav, dtype=np.float32).squeeze()
                pcm = np.clip(wav, -1.0, 1.0)
                pcm = (pcm * 32767.0).astype(np.int16).tobytes()
                synth_ms = (time.perf_counter() - synth_started) * 1000.0
                audio_ms = (len(pcm) / 2 / TTS_SAMPLE_RATE) * 1000.0
                write_json({
                    "id": request_id,
                    "ok": True,
                    "sample_rate": TTS_SAMPLE_RATE,
                    "audio_b64": base64.b64encode(pcm).decode("ascii"),
                    "timings": {
                        "synthesize_ms": round(synth_ms, 1),
                        "audio_ms": round(audio_ms, 1),
                        "rtf": round(synth_ms / audio_ms, 3) if audio_ms else 0.0,
                    },
                })
            except Exception as e:
                write_json({
                    "id": locals().get("request_id"),
                    "ok": False,
                    "error": str(e),
                })
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        _worker_status(
            write_json,
            state="error",
            error=str(e),
            traceback=traceback.format_exc(),
            voices=voices,
        )
        for line in sys.stdin:
            try:
                msg = json.loads(line)
                write_json({"id": msg.get("id"), "ok": False, "error": str(e)})
            except Exception:
                pass


if __name__ == "__main__":
    _worker_main()
