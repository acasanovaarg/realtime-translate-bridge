import json
import urllib.error
import urllib.request
from typing import Iterator, Optional

from . import TTSBackendError, TTSChunk, TTS_SAMPLE_RATE


TTS_URL = "https://api.openai.com/v1/audio/speech"


class OpenAISpeechBackend:
    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str,
        url: str = TTS_URL,
        read_size: int = 19200,
    ):
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.url = url
        self.read_size = read_size

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        language: Optional[str] = None,
        stop_event: Optional[object] = None,
    ) -> Iterator[TTSChunk]:
        payload = json.dumps({
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "response_format": "pcm",
        }).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        break
                    pcm_bytes = response.read(self.read_size)
                    if not pcm_bytes:
                        break
                    yield TTSChunk(pcm=pcm_bytes, sample_rate=TTS_SAMPLE_RATE)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise TTSBackendError(f"TTS HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise TTSBackendError(f"TTS failed: {e}") from e
