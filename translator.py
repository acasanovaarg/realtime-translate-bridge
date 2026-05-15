import os
import json
import base64
import wave
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from math import gcd
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import websocket
from scipy.signal import resample_poly
from dotenv import load_dotenv
from tts_backends.local_xtts import get_local_xtts_backend
from tts_backends.openai_speech import OpenAISpeechBackend

load_dotenv()

MODEL = "gpt-realtime-translate"
WS_URL = f"wss://api.openai.com/v1/realtime/translations?model={MODEL}"
API_KEY = os.getenv("OPENAI_API_KEY")


@dataclass
class TranslatorConfig:
    input_device: int
    output_device: int
    target_language: str = "en"
    input_sample_rate: int = 24000
    output_sample_rate: int = 48000
    chunk_ms: int = 200
    output_prebuffer_ms: int = 500
    soft_flush_idle_ms: int = 700
    soft_flush_max_wait_ms: int = 1400
    soft_flush_max_chars: int = 120
    soft_flush_min_chars: int = 36
    tts_provider: str = "openai"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "marin"
    save_wav: bool = True
    wav_path: str = "translated_output.wav"


class TranslatorSession:
    def __init__(self, config: TranslatorConfig, on_event: Callable[[dict], None]):
        self.config = config
        self._on_event = on_event
        self._stop = threading.Event()
        self._draining = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ws: Optional[websocket.WebSocket] = None
        self._audio_q: queue.Queue = queue.Queue()
        self._tts_q: queue.Queue = queue.Queue()
        self._playback_q: queue.Queue = queue.Queue()
        self._latency_lock = threading.Lock()
        self._playback_lock = threading.Lock()
        self._timing_lock = threading.Lock()
        self._tts_buffer_lock = threading.Lock()
        self._pending_input = deque()
        self._tts_text_buffer = ""
        self._tts_text_started_at = None
        self._tts_last_delta_at = None
        self._segment_seq = 0
        self._segment_timings = {}
        self.running = False
        self.metrics = self._blank_metrics()

        g = gcd(config.output_sample_rate, config.input_sample_rate)
        self._up = config.output_sample_rate // g
        self._down = config.input_sample_rate // g

    @staticmethod
    def _blank_metrics() -> dict:
        return {
            "start": None,
            "connected_at": None,
            "tts_provider": None,
            "tts_model": None,
            "tts_voice": None,
            "first_input_sent": None,
            "first_transcript": None,
            "first_tts_audio": None,
            "first_playback": None,
            "last_input_sent": None,
            "last_tts_audio": None,
            "last_transcript": None,
            "input_chunks_sent": 0,
            "input_audio_ms_sent": 0.0,
            "audio_chunks": 0,
            "output_audio_bytes": 0,
            "input_level": 0.0,
            "last_output_write_ms": None,
            "playback_buffer_ms": 0.0,
            "playback_started": False,
            "playback_start_delay_ms": None,
            "playback_chunks_written": 0,
            "playback_underruns": 0,
            "playback_last_starve_ms": None,
            "tts_segments_queued": 0,
            "tts_segments_completed": 0,
            "tts_pending_segments": 0,
            "tts_last_segment_chars": 0,
            "tts_last_flush_reason": None,
            "tts_flush_punctuation": 0,
            "tts_flush_phrase": 0,
            "tts_flush_idle": 0,
            "tts_flush_max_wait": 0,
            "tts_flush_max_chars": 0,
            "tts_flush_final": 0,
            "tts_last_queue_wait_ms": None,
            "tts_avg_queue_wait_ms": None,
            "tts_last_request_ms": None,
            "tts_avg_request_ms": None,
            "tts_last_audio_ms": None,
            "tts_avg_audio_ms": None,
            "tts_last_rtf": None,
            "tts_avg_rtf": None,
            "tts_last_segment_end_to_end_ms": None,
            "tts_avg_segment_end_to_end_ms": None,
            "tts_metric_samples": 0,
            "tts_last_text_wait_ms": None,
            "tts_avg_text_wait_ms": None,
            "tts_text_wait_metric_samples": 0,
            "tts_last_punctuation_to_queue_ms": None,
            "tts_avg_punctuation_to_queue_ms": None,
            "tts_punctuation_queue_metric_samples": 0,
            "tts_last_time_to_first_byte_ms": None,
            "tts_avg_time_to_first_byte_ms": None,
            "tts_time_to_first_byte_metric_samples": 0,
            "tts_last_punctuation_to_first_audio_ms": None,
            "tts_avg_punctuation_to_first_audio_ms": None,
            "tts_punctuation_audio_metric_samples": 0,
            "tts_last_punctuation_to_playback_ms": None,
            "tts_avg_punctuation_to_playback_ms": None,
            "tts_playback_metric_samples": 0,
        }

    def start(self):
        if self.running or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._draining.clear()
        self._audio_q = queue.Queue()
        self._tts_q = queue.Queue()
        self._playback_q = queue.Queue()
        with self._latency_lock:
            self._pending_input.clear()
        with self._playback_lock:
            self.metrics = self._blank_metrics()
        with self._timing_lock:
            self._segment_seq = 0
            self._segment_timings = {}
        self._tts_text_buffer = ""
        self._tts_text_started_at = None
        self._tts_last_delta_at = None
        self.metrics["start"] = time.perf_counter()
        self.metrics["tts_provider"] = self.config.tts_provider
        self.metrics["tts_model"] = self.config.tts_model
        self.metrics["tts_voice"] = self.config.tts_voice
        self.running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._draining.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=20)
        self._stop.set()

    def snapshot(self) -> dict:
        m = self.metrics
        now = time.perf_counter()
        start = m["start"]
        metric_start = m["connected_at"] or start
        with self._playback_lock:
            playback_buffer_ms = self.metrics["playback_buffer_ms"]
        return {
            "metric_schema": 8,
            "running": self.running,
            "runtime_s": round(now - metric_start, 1) if metric_start else 0.0,
            "connect_time_ms": round((m["connected_at"] - start) * 1000, 1)
                if m["connected_at"] and start else None,
            "tts_provider": m["tts_provider"],
            "tts_model": m["tts_model"],
            "tts_voice": m["tts_voice"],
            "input_chunks_sent": m["input_chunks_sent"],
            "input_audio_ms_sent": round(m["input_audio_ms_sent"], 1),
            "audio_chunks": m["audio_chunks"],
            "output_audio_bytes": m["output_audio_bytes"],
            "input_level": round(m["input_level"], 3),
            "last_output_write_ms": round(m["last_output_write_ms"], 1)
                if m["last_output_write_ms"] is not None else None,
            "playback_buffer_ms": round(playback_buffer_ms, 1),
            "playback_started": m["playback_started"],
            "playback_start_delay_ms": round(m["playback_start_delay_ms"], 1)
                if m["playback_start_delay_ms"] is not None else None,
            "playback_chunks_written": m["playback_chunks_written"],
            "playback_underruns": m["playback_underruns"],
            "playback_last_starve_ms": round(m["playback_last_starve_ms"], 1)
                if m["playback_last_starve_ms"] is not None else None,
            "tts_segments_queued": m["tts_segments_queued"],
            "tts_segments_completed": m["tts_segments_completed"],
            "tts_pending_segments": m["tts_pending_segments"],
            "tts_last_segment_chars": m["tts_last_segment_chars"],
            "tts_last_flush_reason": m["tts_last_flush_reason"],
            "tts_flush_punctuation": m["tts_flush_punctuation"],
            "tts_flush_phrase": m["tts_flush_phrase"],
            "tts_flush_idle": m["tts_flush_idle"],
            "tts_flush_max_wait": m["tts_flush_max_wait"],
            "tts_flush_max_chars": m["tts_flush_max_chars"],
            "tts_flush_final": m["tts_flush_final"],
            "tts_last_queue_wait_ms": round(m["tts_last_queue_wait_ms"], 1)
                if m["tts_last_queue_wait_ms"] is not None else None,
            "tts_avg_queue_wait_ms": round(m["tts_avg_queue_wait_ms"], 1)
                if m["tts_avg_queue_wait_ms"] is not None else None,
            "tts_last_request_ms": round(m["tts_last_request_ms"], 1)
                if m["tts_last_request_ms"] is not None else None,
            "tts_avg_request_ms": round(m["tts_avg_request_ms"], 1)
                if m["tts_avg_request_ms"] is not None else None,
            "tts_last_audio_ms": round(m["tts_last_audio_ms"], 1)
                if m["tts_last_audio_ms"] is not None else None,
            "tts_avg_audio_ms": round(m["tts_avg_audio_ms"], 1)
                if m["tts_avg_audio_ms"] is not None else None,
            "tts_last_rtf": round(m["tts_last_rtf"], 3)
                if m["tts_last_rtf"] is not None else None,
            "tts_avg_rtf": round(m["tts_avg_rtf"], 3)
                if m["tts_avg_rtf"] is not None else None,
            "tts_last_segment_end_to_end_ms": round(m["tts_last_segment_end_to_end_ms"], 1)
                if m["tts_last_segment_end_to_end_ms"] is not None else None,
            "tts_avg_segment_end_to_end_ms": round(m["tts_avg_segment_end_to_end_ms"], 1)
                if m["tts_avg_segment_end_to_end_ms"] is not None else None,
            "tts_last_text_wait_ms": round(m["tts_last_text_wait_ms"], 1)
                if m["tts_last_text_wait_ms"] is not None else None,
            "tts_avg_text_wait_ms": round(m["tts_avg_text_wait_ms"], 1)
                if m["tts_avg_text_wait_ms"] is not None else None,
            "tts_last_punctuation_to_queue_ms": round(m["tts_last_punctuation_to_queue_ms"], 1)
                if m["tts_last_punctuation_to_queue_ms"] is not None else None,
            "tts_avg_punctuation_to_queue_ms": round(m["tts_avg_punctuation_to_queue_ms"], 1)
                if m["tts_avg_punctuation_to_queue_ms"] is not None else None,
            "tts_last_time_to_first_byte_ms": round(m["tts_last_time_to_first_byte_ms"], 1)
                if m["tts_last_time_to_first_byte_ms"] is not None else None,
            "tts_avg_time_to_first_byte_ms": round(m["tts_avg_time_to_first_byte_ms"], 1)
                if m["tts_avg_time_to_first_byte_ms"] is not None else None,
            "tts_last_punctuation_to_first_audio_ms": round(m["tts_last_punctuation_to_first_audio_ms"], 1)
                if m["tts_last_punctuation_to_first_audio_ms"] is not None else None,
            "tts_avg_punctuation_to_first_audio_ms": round(m["tts_avg_punctuation_to_first_audio_ms"], 1)
                if m["tts_avg_punctuation_to_first_audio_ms"] is not None else None,
            "tts_last_punctuation_to_playback_ms": round(m["tts_last_punctuation_to_playback_ms"], 1)
                if m["tts_last_punctuation_to_playback_ms"] is not None else None,
            "tts_avg_punctuation_to_playback_ms": round(m["tts_avg_punctuation_to_playback_ms"], 1)
                if m["tts_avg_punctuation_to_playback_ms"] is not None else None,
            "first_tts_audio_ms": round((m["first_tts_audio"] - metric_start) * 1000, 1)
                if m["first_tts_audio"] and metric_start else None,
            "first_playback_ms": round((m["first_playback"] - metric_start) * 1000, 1)
                if m["first_playback"] and metric_start else None,
            "first_transcript_ms": round((m["first_transcript"] - metric_start) * 1000, 1)
                if m["first_transcript"] and metric_start else None,
        }

    def _emit(self, event: dict):
        try:
            self._on_event(event)
        except Exception:
            pass

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            self._emit({"type": "log", "message": f"Audio status: {status}"})
        buf = indata.copy()
        rms = float(np.sqrt(np.mean(buf.astype(np.float32) ** 2))) / 32768.0
        self.metrics["input_level"] = min(rms * 10.0, 1.0)
        captured_at = time.perf_counter()
        duration_s = frames / self.config.input_sample_rate
        self._audio_q.put((buf.tobytes(), captured_at, duration_s))

    def _sender(self):
        while not self._stop.is_set() and not self._draining.is_set():
            try:
                pcm, captured_at, duration_s = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            b64 = base64.b64encode(pcm).decode("ascii")
            try:
                self._ws.send(json.dumps({
                    "type": "session.input_audio_buffer.append",
                    "audio": b64,
                }))
            except Exception:
                break
            sent_at = time.perf_counter()
            if self.metrics["first_input_sent"] is None:
                self.metrics["first_input_sent"] = sent_at
            self.metrics["last_input_sent"] = sent_at
            self.metrics["input_chunks_sent"] += 1
            self.metrics["input_audio_ms_sent"] += duration_s * 1000.0
            with self._latency_lock:
                self._pending_input.append({
                    "captured_at": captured_at,
                    "sent_at": sent_at,
                    "duration_s": duration_s,
                })

    def _record_average(self, last_key: str, avg_key: str, samples_key: str, value: float):
        samples = self.metrics[samples_key] + 1
        self.metrics[last_key] = value
        self.metrics[avg_key] = (
            value
            if self.metrics[avg_key] is None
            else self.metrics[avg_key] + ((value - self.metrics[avg_key]) / samples)
        )
        self.metrics[samples_key] = samples

    def _tts_backend(self):
        if self.config.tts_provider == "local_xtts":
            return get_local_xtts_backend()
        return OpenAISpeechBackend(
            api_key=API_KEY,
            model=self.config.tts_model,
            voice=self.config.tts_voice,
        )

    def _segmentation_limits(self) -> dict:
        with self._playback_lock:
            playback_buffer_ms = self.metrics["playback_buffer_ms"]
        pending = self.metrics["tts_pending_segments"]
        if pending > 0 or playback_buffer_ms > 1200:
            return {
                "idle_ms": max(self.config.soft_flush_idle_ms, 1000),
                "max_wait_ms": max(self.config.soft_flush_max_wait_ms, 2200),
                "max_chars": max(self.config.soft_flush_max_chars, 180),
                "min_chars": max(self.config.soft_flush_min_chars, 55),
            }
        if playback_buffer_ms < 400:
            return {
                "idle_ms": min(self.config.soft_flush_idle_ms, 650),
                "max_wait_ms": min(self.config.soft_flush_max_wait_ms, 1200),
                "max_chars": min(self.config.soft_flush_max_chars, 90),
                "min_chars": min(self.config.soft_flush_min_chars, 30),
            }
        return {
            "idle_ms": self.config.soft_flush_idle_ms,
            "max_wait_ms": self.config.soft_flush_max_wait_ms,
            "max_chars": self.config.soft_flush_max_chars,
            "min_chars": self.config.soft_flush_min_chars,
        }

    @staticmethod
    def _looks_speakable(text: str) -> bool:
        words = text.strip().split()
        if len(words) < 3:
            return False
        dangling = {
            "a", "an", "and", "are", "as", "at", "be", "because", "been",
            "being", "but", "by", "for", "from", "if", "in", "is", "of",
            "on", "or", "that", "the", "to", "was", "were", "when",
            "where", "which", "who", "with",
        }
        return words[-1].strip(" ,;:").lower() not in dangling

    @staticmethod
    def _last_index_of_any(text: str, marks: str, limit: Optional[int] = None) -> int:
        search = text if limit is None else text[:limit]
        idx = -1
        for mark in marks:
            idx = max(idx, search.rfind(mark))
        return idx

    def _choose_soft_split(self, text: str, target: Optional[int] = None) -> int:
        limit = min(target or len(text), len(text))
        split_at = self._last_index_of_any(text, ",;:", limit)
        if split_at >= self.config.soft_flush_min_chars:
            return split_at + 1
        split_at = text.rfind(" ", 0, limit)
        if split_at >= self.config.soft_flush_min_chars:
            return split_at
        return len(text)

    def _extract_tts_segment(
        self,
        now: float,
        final: bool = False,
        monitor_only: bool = False,
    ) -> Optional[tuple[str, Optional[float], float, str]]:
        text = self._tts_text_buffer
        if not text.strip():
            return None

        text_started_at = self._tts_text_started_at
        last_delta_at = self._tts_last_delta_at or now
        limits = self._segmentation_limits()

        flush_upto = self._last_index_of_any(text, ".!?")
        reason = None
        split_pos = None

        if final:
            split_pos = len(text)
            reason = "final"
        elif flush_upto >= 0:
            split_pos = flush_upto + 1
            reason = "punctuation"
        else:
            age_ms = (now - text_started_at) * 1000.0 if text_started_at is not None else 0.0
            idle_ms = (now - last_delta_at) * 1000.0
            stripped = text.strip()
            if len(stripped) >= limits["min_chars"]:
                phrase_upto = self._last_index_of_any(text, ",;:")
                if phrase_upto >= limits["min_chars"] and len(text[phrase_upto + 1:].strip()) <= 24:
                    candidate = text[:phrase_upto + 1].strip()
                    if self._looks_speakable(candidate):
                        split_pos = phrase_upto + 1
                        reason = "phrase"
                if reason is None and len(stripped) >= limits["max_chars"]:
                    split_pos = self._choose_soft_split(text, limits["max_chars"])
                    reason = "max_chars"
                if reason is None and age_ms >= limits["max_wait_ms"] and self._looks_speakable(stripped):
                    split_pos = self._choose_soft_split(text)
                    reason = "max_wait"
                if (
                    reason is None
                    and monitor_only
                    and idle_ms >= limits["idle_ms"]
                    and self._looks_speakable(stripped)
                ):
                    split_pos = self._choose_soft_split(text)
                    reason = "idle"

        if reason is None or split_pos is None:
            return None

        segment = text[:split_pos].strip()
        remainder = text[split_pos:].lstrip()
        self._tts_text_buffer = remainder
        self._tts_text_started_at = now if remainder.strip() else None
        self._tts_last_delta_at = now if remainder.strip() else None
        return segment, text_started_at, now, reason

    def _enqueue_tts_segment(
        self,
        segment: str,
        text_started_at: Optional[float],
        boundary_detected_at: float,
        reason: str,
    ):
        segment = segment.strip()
        if not segment:
            return

        metric_key = f"tts_flush_{reason}"
        if metric_key in self.metrics:
            self.metrics[metric_key] += 1
        self.metrics["tts_last_flush_reason"] = reason

        while segment:
            if len(segment) <= 3800:
                part = segment
                segment = ""
            else:
                split_at = segment.rfind(" ", 0, 3800)
                if split_at <= 0:
                    split_at = 3800
                part = segment[:split_at].strip()
                segment = segment[split_at:].lstrip()

            if not part:
                continue

            queued_at = time.perf_counter()
            with self._timing_lock:
                self._segment_seq += 1
                segment_id = self._segment_seq
                self._segment_timings[segment_id] = {
                    "text_started_at": text_started_at,
                    "punctuation_detected_at": boundary_detected_at,
                    "queued_at": queued_at,
                    "first_audio_at": None,
                    "first_playback_at": None,
                }
            if text_started_at is not None:
                self._record_average(
                    "tts_last_text_wait_ms",
                    "tts_avg_text_wait_ms",
                    "tts_text_wait_metric_samples",
                    (queued_at - text_started_at) * 1000.0,
                )
            self._record_average(
                "tts_last_punctuation_to_queue_ms",
                "tts_avg_punctuation_to_queue_ms",
                "tts_punctuation_queue_metric_samples",
                (queued_at - boundary_detected_at) * 1000.0,
            )
            self._tts_q.put({
                "id": segment_id,
                "text": part,
                "queued_at": queued_at,
                "punctuation_detected_at": boundary_detected_at,
            })
            self.metrics["tts_segments_queued"] += 1
            self.metrics["tts_pending_segments"] += 1
            self.metrics["tts_last_segment_chars"] = len(part)

    def _queue_tts_text(self, delta: str = "", final: bool = False, received_at: Optional[float] = None):
        now = received_at if received_at is not None else time.perf_counter()
        with self._tts_buffer_lock:
            if delta:
                if not self._tts_text_buffer.strip() and delta.strip():
                    self._tts_text_started_at = now
                if delta.strip():
                    self._tts_last_delta_at = now
                self._tts_text_buffer += delta
            extracted = self._extract_tts_segment(now, final=final)
        if not extracted:
            return
        self._enqueue_tts_segment(*extracted)

    def _tts_flush_monitor(self):
        while not self._stop.is_set() and not self._draining.is_set():
            time.sleep(0.1)
            now = time.perf_counter()
            with self._tts_buffer_lock:
                extracted = self._extract_tts_segment(now, monitor_only=True)
            if extracted:
                self._enqueue_tts_segment(*extracted)

    def _tts_worker(self):
        previous_chunk_at = None
        backend = self._tts_backend()
        while not self._stop.is_set():
            try:
                segment_item = self._tts_q.get(timeout=0.1)
            except queue.Empty:
                if self._draining.is_set() and self.metrics["tts_pending_segments"] == 0:
                    break
                continue

            try:
                segment_id = segment_item["id"]
                segment = segment_item["text"]
                queued_at = segment_item["queued_at"]
                punctuation_detected_at = segment_item["punctuation_detected_at"]
                request_started_at = time.perf_counter()
                queue_wait_ms = (request_started_at - queued_at) * 1000.0
                first_audio_at = None
                segment_audio_ms = 0.0
                local_rtf = None
                for chunk in backend.synthesize(
                    segment,
                    voice=self.config.tts_voice,
                    language=self.config.target_language,
                    stop_event=self._stop,
                ):
                    pcm_bytes = chunk.pcm
                    if not pcm_bytes:
                        continue

                    now = time.perf_counter()
                    if first_audio_at is None:
                        first_audio_at = now
                        time_to_first_byte_ms = (first_audio_at - request_started_at) * 1000.0
                        punctuation_to_first_audio_ms = (
                            first_audio_at - punctuation_detected_at
                        ) * 1000.0
                        self._record_average(
                            "tts_last_time_to_first_byte_ms",
                            "tts_avg_time_to_first_byte_ms",
                            "tts_time_to_first_byte_metric_samples",
                            time_to_first_byte_ms,
                        )
                        self._record_average(
                            "tts_last_punctuation_to_first_audio_ms",
                            "tts_avg_punctuation_to_first_audio_ms",
                            "tts_punctuation_audio_metric_samples",
                            punctuation_to_first_audio_ms,
                        )
                        with self._timing_lock:
                            if segment_id in self._segment_timings:
                                self._segment_timings[segment_id]["first_audio_at"] = first_audio_at
                        if self.metrics["first_tts_audio"] is None:
                            self.metrics["first_tts_audio"] = now
                    previous_chunk_at = now
                    self.metrics["last_tts_audio"] = now

                    source_rate = chunk.sample_rate or self.config.input_sample_rate
                    output_duration_s = len(pcm_bytes) / 2 / source_rate
                    segment_audio_ms += output_duration_s * 1000.0
                    if "rtf" in chunk.metadata:
                        local_rtf = chunk.metadata["rtf"]
                    self.metrics["audio_chunks"] += 1
                    self.metrics["output_audio_bytes"] += len(pcm_bytes)
                    pcm = self._resample(np.frombuffer(pcm_bytes, dtype=np.int16), source_rate)
                    self._enqueue_playback(pcm, segment_id)
                request_finished_at = time.perf_counter()
                request_ms = (request_finished_at - request_started_at) * 1000.0
                end_to_end_ms = (
                    (first_audio_at - queued_at) * 1000.0
                    if first_audio_at is not None else request_ms + queue_wait_ms
                )
                samples = self.metrics["tts_metric_samples"] + 1
                self.metrics["tts_last_queue_wait_ms"] = queue_wait_ms
                self.metrics["tts_avg_queue_wait_ms"] = (
                    queue_wait_ms
                    if self.metrics["tts_avg_queue_wait_ms"] is None
                    else self.metrics["tts_avg_queue_wait_ms"]
                    + ((queue_wait_ms - self.metrics["tts_avg_queue_wait_ms"]) / samples)
                )
                self.metrics["tts_last_request_ms"] = request_ms
                self.metrics["tts_avg_request_ms"] = (
                    request_ms
                    if self.metrics["tts_avg_request_ms"] is None
                    else self.metrics["tts_avg_request_ms"]
                    + ((request_ms - self.metrics["tts_avg_request_ms"]) / samples)
                )
                self.metrics["tts_last_audio_ms"] = segment_audio_ms
                self.metrics["tts_avg_audio_ms"] = (
                    segment_audio_ms
                    if self.metrics["tts_avg_audio_ms"] is None
                    else self.metrics["tts_avg_audio_ms"]
                    + ((segment_audio_ms - self.metrics["tts_avg_audio_ms"]) / samples)
                )
                rtf = local_rtf if local_rtf is not None else (
                    request_ms / segment_audio_ms if segment_audio_ms > 0 else None
                )
                if rtf is not None:
                    self.metrics["tts_last_rtf"] = rtf
                    self.metrics["tts_avg_rtf"] = (
                        rtf
                        if self.metrics["tts_avg_rtf"] is None
                        else self.metrics["tts_avg_rtf"] + ((rtf - self.metrics["tts_avg_rtf"]) / samples)
                    )
                self.metrics["tts_last_segment_end_to_end_ms"] = end_to_end_ms
                self.metrics["tts_avg_segment_end_to_end_ms"] = (
                    end_to_end_ms
                    if self.metrics["tts_avg_segment_end_to_end_ms"] is None
                    else self.metrics["tts_avg_segment_end_to_end_ms"]
                    + ((end_to_end_ms - self.metrics["tts_avg_segment_end_to_end_ms"]) / samples)
                )
                self.metrics["tts_metric_samples"] = samples
            except Exception as e:
                self._emit({"type": "error", "message": f"TTS failed: {e}"})
            finally:
                self.metrics["tts_segments_completed"] += 1
                self.metrics["tts_pending_segments"] = max(
                    self.metrics["tts_pending_segments"] - 1,
                    0,
                )

    def _resample(self, pcm: np.ndarray, source_sample_rate: Optional[int] = None) -> np.ndarray:
        if len(pcm) == 0:
            return pcm
        source_sample_rate = source_sample_rate or self.config.input_sample_rate
        if source_sample_rate == self.config.output_sample_rate:
            return pcm
        g = gcd(self.config.output_sample_rate, source_sample_rate)
        up = self.config.output_sample_rate // g
        down = source_sample_rate // g
        f = pcm.astype(np.float32) / 32768.0
        f = resample_poly(f, up, down)
        return np.clip(f * 32767.0, -32768, 32767).astype(np.int16)

    def _enqueue_playback(self, pcm: np.ndarray, segment_id: Optional[int] = None):
        if len(pcm) == 0:
            return
        duration_ms = len(pcm) / self.config.output_sample_rate * 1000.0
        self._playback_q.put((pcm, duration_ms, segment_id))
        with self._playback_lock:
            self.metrics["playback_buffer_ms"] += duration_ms

    def _player(self, out, wav):
        buffered_audio = deque()
        buffered_ms = 0.0
        first_buffer_at = None
        while not self._stop.is_set():
            try:
                pcm, duration_ms, segment_id = self._playback_q.get(timeout=0.1)
            except queue.Empty:
                if (
                    self._draining.is_set()
                    and self.metrics["tts_pending_segments"] == 0
                    and self.metrics["playback_buffer_ms"] <= 0.0
                ):
                    break
                if self.metrics["playback_started"]:
                    starve_started = time.perf_counter()
                    try:
                        pcm, duration_ms, segment_id = self._playback_q.get(timeout=0.5)
                    except queue.Empty:
                        starve_ms = (time.perf_counter() - starve_started) * 1000.0
                        with self._playback_lock:
                            self.metrics["playback_underruns"] += 1
                            self.metrics["playback_last_starve_ms"] = starve_ms
                        continue
                    starve_ms = (time.perf_counter() - starve_started) * 1000.0
                    with self._playback_lock:
                        self.metrics["playback_underruns"] += 1
                        self.metrics["playback_last_starve_ms"] = starve_ms
                else:
                    continue

            if first_buffer_at is None:
                first_buffer_at = time.perf_counter()
            buffered_audio.append((pcm, duration_ms, segment_id))
            buffered_ms += duration_ms
            if not self.metrics["playback_started"] and buffered_ms < self.config.output_prebuffer_ms:
                continue

            if not self.metrics["playback_started"]:
                with self._playback_lock:
                    self.metrics["playback_started"] = True
                    if self.metrics["first_playback"] is None:
                        self.metrics["first_playback"] = time.perf_counter()
                    self.metrics["playback_start_delay_ms"] = (
                        time.perf_counter() - first_buffer_at
                    ) * 1000.0 if first_buffer_at is not None else 0.0

            while buffered_audio and not self._stop.is_set():
                next_pcm, next_duration_ms, next_segment_id = buffered_audio.popleft()
                write_start = time.perf_counter()
                if next_segment_id is not None:
                    with self._timing_lock:
                        timing = self._segment_timings.get(next_segment_id)
                        if timing and timing["first_playback_at"] is None:
                            timing["first_playback_at"] = write_start
                            punctuation_to_playback_ms = (
                                write_start - timing["punctuation_detected_at"]
                            ) * 1000.0
                            self._record_average(
                                "tts_last_punctuation_to_playback_ms",
                                "tts_avg_punctuation_to_playback_ms",
                                "tts_playback_metric_samples",
                                punctuation_to_playback_ms,
                            )
                            self._segment_timings.pop(next_segment_id, None)
                if wav:
                    wav.writeframes(next_pcm.tobytes())
                out.write(next_pcm)
                with self._playback_lock:
                    self.metrics["last_output_write_ms"] = (
                        time.perf_counter() - write_start
                    ) * 1000.0
                    self.metrics["playback_buffer_ms"] = max(
                        self.metrics["playback_buffer_ms"] - next_duration_ms,
                        0.0,
                    )
                    self.metrics["playback_chunks_written"] += 1
                buffered_ms = max(buffered_ms - next_duration_ms, 0.0)

    def _run(self):
        cfg = self.config
        self._emit({"type": "status", "running": True, "message": "Connecting…"})
        try:
            if not API_KEY:
                raise RuntimeError("OPENAI_API_KEY not set in .env")

            self._ws = websocket.WebSocket()
            self._ws.connect(
                WS_URL,
                header=[
                    f"Authorization: Bearer {API_KEY}",
                    "OpenAI-Safety-Identifier: local-dev-user",
                ],
            )
            self._ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "audio": {
                        "output": {
                            "language": cfg.target_language,                            
                        }
                    }
                },
            }))
            self.metrics["connected_at"] = time.perf_counter()
            self._emit({"type": "status", "running": True, "message": "Connected"})

            wav = None
            if cfg.save_wav:
                wav = wave.open(cfg.wav_path, "wb")
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(cfg.output_sample_rate)

            frames_per_chunk = int(cfg.input_sample_rate * cfg.chunk_ms / 1000)
            sender = threading.Thread(target=self._sender, daemon=True)
            tts_worker = threading.Thread(target=self._tts_worker, daemon=True)
            flush_monitor = threading.Thread(target=self._tts_flush_monitor, daemon=True)
            sender.start()
            tts_worker.start()
            flush_monitor.start()

            player = None
            try:
                with sd.InputStream(
                    device=cfg.input_device,
                    samplerate=cfg.input_sample_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=frames_per_chunk,
                    callback=self._audio_callback,
                ):
                    with sd.OutputStream(
                        device=cfg.output_device,
                        samplerate=cfg.output_sample_rate,
                        channels=1,
                        dtype="int16",
                    ) as out:
                        player = threading.Thread(target=self._player, args=(out, wav), daemon=True)
                        player.start()
                        while not self._stop.is_set() and not self._draining.is_set():
                            try:
                                raw = self._ws.recv()
                            except Exception:
                                break
                            if not raw:
                                break
                            try:
                                ev = json.loads(raw)
                            except json.JSONDecodeError:
                                self._emit({"type": "log", "message": "Ignored non-JSON websocket payload during shutdown"})
                                break
                            etype = ev.get("type")

                            if etype == "session.output_audio.delta":
                                continue

                            elif etype == "session.output_transcript.delta":
                                now = time.perf_counter()
                                if self.metrics["first_transcript"] is None:
                                    self.metrics["first_transcript"] = now
                                self.metrics["last_transcript"] = now
                                self._queue_tts_text(ev["delta"], received_at=now)
                                self._emit({"type": "transcript", "delta": ev["delta"]})

                            elif etype == "session.output_transcript.done":
                                self._queue_tts_text(final=True)
                                self._emit({"type": "transcript_end"})

                            elif etype == "error":
                                self._emit({"type": "error", "message": json.dumps(ev, indent=2)})
                                break
                        self._queue_tts_text(final=True)
                        self._draining.set()
                        tts_worker.join(timeout=20)
                        if player:
                            player.join(timeout=20)
            finally:
                sender.join(timeout=2)
                flush_monitor.join(timeout=2)
                if wav:
                    wav.close()
                self._stop.set()

        except Exception as e:
            self._emit({"type": "error", "message": str(e)})
        finally:
            self.running = False
            self._emit({
                "type": "status",
                "running": False,
                "message": "Stopped",
                "final_metrics": self.snapshot(),
            })
