from dataclasses import dataclass, field
from typing import Any


TTS_SAMPLE_RATE = 24000


@dataclass
class TTSChunk:
    pcm: bytes
    sample_rate: int = TTS_SAMPLE_RATE
    metadata: dict[str, Any] = field(default_factory=dict)


class TTSBackendError(RuntimeError):
    pass
