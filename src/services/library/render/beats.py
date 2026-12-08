"""Beat, downbeat, tempo and loudness of a music file, found once per track.

FFmpeg decodes the file (any format it reads, under the one hardened runner of the product,
``src/services/library/video/ffmpeg.py``) to mono 32-bit float PCM at the sample rate Beat This! works at;
numpy gives the loudness per second; Beat This! (https://github.com/CPJKU/beat_this, MIT) finds the beats.

``Audio2Beats`` takes a signal and its sample rate, so no audio file is opened by PyTorch's loaders
(``torchaudio.load`` needs TorchCodec from torchaudio 2.9). Its ``checkpoint_path`` falls back to a
download when the local file is missing (``beat_this/inference.py``, ``load_checkpoint``), so the file is
checked here first: the worker never reaches the network.
"""

from __future__ import annotations

import statistics
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.services.library.video import ffmpeg


if TYPE_CHECKING:
    from collections.abc import Sequence

CHECKPOINT: Final = Path('/opt/beat_this/final0.ckpt')
SAMPLE_RATE: Final = 22050
"""Beat This! resamples to this rate (``Audio2Frames.signal2spect``); decoding to it skips that step."""
MAX_TRACK_S: Final = 20 * 60
"""Audio past this is not decoded: a render never plays that much of one track."""
DECODE_TIMEOUT_S: Final = 300.0
BEATS_FILE_VERSION: Final = 1


class AnalysisError(RuntimeError):
    """The file cannot be decoded or analysed; ``reason`` is a closed word for the job's failure."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


Tracker = Callable[[Any, int], tuple[Any, Any]]
"""``Audio2Beats`` of Beat This!: ``(signal, sample_rate) -> (beats, downbeats)`` in seconds."""


@dataclass(frozen=True)
class Analysis:
    beats: tuple[float, ...]
    downbeats: tuple[float, ...]
    bpm: float | None
    duration_s: float
    rms_per_s: tuple[float, ...]

    def document(self) -> dict[str, Any]:
        """The JSON the beats file holds (``music_tracks.beats_key``)."""
        return {
            'version': BEATS_FILE_VERSION,
            'bpm': self.bpm,
            'duration_s': self.duration_s,
            'beats': list(self.beats),
            'downbeats': list(self.downbeats),
            'rms_per_s': list(self.rms_per_s),
        }


def decode_pcm(path: Path, folder: Path, *, timeout_s: float = DECODE_TIMEOUT_S) -> np.ndarray:
    """The mono float32 signal of ``path`` at :data:`SAMPLE_RATE`, at most :data:`MAX_TRACK_S` long.

    Raises:
        AnalysisError: ffmpeg cannot read the file (``unsupported_audio``), is missing, or timed out.
    """
    out = folder / 'decoded.f32'
    argv = [
        '-y',
        '-protocol_whitelist',
        'file',
        '-i',
        str(path),
        '-vn',
        '-t',
        str(MAX_TRACK_S),
        '-ac',
        '1',
        '-ar',
        str(SAMPLE_RATE),
        '-f',
        'f32le',
        str(out),
    ]
    try:
        result = ffmpeg.run(argv, timeout_s=timeout_s)
    except ffmpeg.FfmpegUnavailableError as exc:
        raise AnalysisError('encoder_unavailable', str(exc)) from exc
    if not result.ok or not out.is_file():
        reason = 'timeout' if result.timed_out else 'unsupported_audio'
        raise AnalysisError(reason, result.stderr_tail[-300:])
    signal = np.fromfile(out, dtype='<f4')
    if signal.size < SAMPLE_RATE:
        raise AnalysisError('unsupported_audio', 'less than a second of audio')
    return signal


def rms_per_second(signal: np.ndarray) -> tuple[float, ...]:
    """The root-mean-square of each whole second of ``signal`` (the last partial second is kept)."""
    seconds = []
    for start in range(0, signal.size, SAMPLE_RATE):
        window = signal[start : start + SAMPLE_RATE].astype(np.float64)
        seconds.append(round(float(np.sqrt(np.mean(window * window))), 5))
    return tuple(seconds)


def bpm_of(beats: Sequence[float]) -> float | None:
    """The tempo of a beat list: 60 over the median gap; ``None`` for fewer than two beats."""
    if len(beats) < 2:
        return None
    return round(60.0 / statistics.median(b - a for a, b in pairwise(beats)), 1)


def beat_this_tracker(checkpoint: Path = CHECKPOINT) -> Tracker:
    """Beat This! on the CPU with a local checkpoint.

    Raises:
        AnalysisError: ``checkpoint`` is missing (``model_unavailable``).
    """
    if not checkpoint.is_file():
        raise AnalysisError('model_unavailable', f'the beat model file {checkpoint} is missing')
    from beat_this.inference import Audio2Beats  # the render image only

    tracker: Tracker = Audio2Beats(checkpoint_path=str(checkpoint), device='cpu', dbn=False)
    return tracker


def analyse(path: Path, tracker: Tracker) -> Analysis:
    """Decode ``path`` and find its beats with ``tracker`` (blocking: run it in a thread)."""
    with tempfile.TemporaryDirectory(prefix='op-beats-') as folder:
        signal = decode_pcm(path, Path(folder))
    beats, downbeats = tracker(signal, SAMPLE_RATE)
    beat_list = tuple(round(float(b), 4) for b in beats)
    return Analysis(
        beats=beat_list,
        downbeats=tuple(round(float(b), 4) for b in downbeats),
        bpm=bpm_of(beat_list),
        duration_s=round(signal.size / SAMPLE_RATE, 3),
        rms_per_s=rms_per_second(signal),
    )
