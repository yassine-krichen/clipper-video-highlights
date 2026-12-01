"""sound effects synthesized in numpy, and the speech/sfx/music mix.

no audio assets are bundled or downloaded: every effect is generated from
noise and sine partials with a fixed seed, so the same clip always gets the
same sound. effects sit under speech: a sidechain-style envelope follower on
the speech track turns the effect bus down while someone talks.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
_SEED = 1709


@dataclass(frozen=True)
class SfxEvent:
    kind: str  # whoosh | pop | riser | beep
    at_ms: int  # where the effect's loudest point lands
    gain_db: float = 0.0
    length_ms: int = 0  # beep only


def _db(value: float) -> float:
    return float(10 ** (value / 20))


def _peak_normalize(signal: np.ndarray, peak_db: float) -> np.ndarray:
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak == 0.0:
        return signal
    return signal * (_db(peak_db) / peak)


def _smooth(signal: np.ndarray, taps: int) -> np.ndarray:
    kernel = np.ones(taps) / taps
    return np.convolve(signal, kernel, mode="same")


def whoosh(duration_ms: int = 420, seed: int = _SEED) -> np.ndarray:
    """filtered noise whose brightness rises then falls: an air swish, not a
    cinematic hit. peak at about 60% of its length."""
    n = int(SAMPLE_RATE * duration_ms / 1000)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    dark = _smooth(_smooth(noise, 48), 48)
    bright = _smooth(noise, 6) - _smooth(noise, 60)
    t = np.linspace(0.0, 1.0, n)
    sweep = np.sin(np.pi * np.clip(t / 0.6, 0, 1) / 2) ** 2
    mix = dark / (np.max(np.abs(dark)) or 1) * (1 - 0.7 * sweep)
    mix += bright / (np.max(np.abs(bright)) or 1) * 0.55 * sweep
    peak_at = 0.6
    env = np.where(t < peak_at, (t / peak_at) ** 2.2, ((1 - t) / (1 - peak_at)) ** 1.6)
    return _peak_normalize(mix * env, -1.0)


def pop(duration_ms: int = 90) -> np.ndarray:
    """soft rounded pop: a sine dropping from 700 to 260 hz with a fast decay."""
    n = int(SAMPLE_RATE * duration_ms / 1000)
    t = np.arange(n) / SAMPLE_RATE
    freq = 260 + 440 * np.exp(-t / 0.018)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    env = np.exp(-t / 0.022) * np.minimum(1.0, t / 0.002)
    return _peak_normalize(np.sin(phase) * env, -1.0)


def riser(duration_ms: int = 1400, seed: int = _SEED + 1) -> np.ndarray:
    """rising tone plus noise that ends at its loudest point."""
    n = int(SAMPLE_RATE * duration_ms / 1000)
    t = np.linspace(0.0, 1.0, n)
    freq = 180 + 900 * t**2
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    air = _smooth(rng.standard_normal(n), 8)
    air /= np.max(np.abs(air)) or 1
    signal = 0.6 * np.sin(phase) + 0.4 * air * t
    env = t**2.5
    env[-int(SAMPLE_RATE * 0.03) :] *= np.linspace(1, 0, int(SAMPLE_RATE * 0.03))
    return _peak_normalize(signal * env, -1.0)


def beep(duration_ms: int) -> np.ndarray:
    """1 khz censor tone with 5 ms edges so it does not click."""
    n = max(1, int(SAMPLE_RATE * duration_ms / 1000))
    t = np.arange(n) / SAMPLE_RATE
    edge = min(n // 2, int(SAMPLE_RATE * 0.005))
    env = np.ones(n)
    if edge:
        env[:edge] = np.linspace(0, 1, edge)
        env[-edge:] = np.linspace(1, 0, edge)
    return _peak_normalize(np.sin(2 * np.pi * 1000 * t) * env, -1.0)


def _effect(event: SfxEvent) -> tuple[np.ndarray, int]:
    """(samples, index of the loudest point inside them)."""
    if event.kind == "whoosh":
        sound = whoosh()
        return sound, int(len(sound) * 0.6)
    if event.kind == "pop":
        return pop(), 0
    if event.kind == "riser":
        sound = riser()
        return sound, len(sound) - 1
    if event.kind == "beep":
        return beep(event.length_ms), 0
    raise ValueError(f"unknown sfx kind {event.kind!r}")


def render_sfx_bus(events: list[SfxEvent], total_ms: int) -> np.ndarray:
    """all effects placed on one mono bus, each at its own relative gain."""
    total = int(SAMPLE_RATE * total_ms / 1000)
    bus = np.zeros(total)
    for event in events:
        sound, peak_index = _effect(event)
        start = int(SAMPLE_RATE * event.at_ms / 1000) - peak_index
        lo, hi = max(0, start), min(total, start + len(sound))
        if hi > lo:
            bus[lo:hi] += sound[lo - start : hi - start] * _db(event.gain_db)
    return bus


def envelope(signal: np.ndarray, attack_ms: float = 5.0, release_ms: float = 250.0) -> np.ndarray:
    """peak envelope follower (fast attack, slow release) on a mono signal,
    computed on 1 ms blocks to keep it cheap, then upsampled."""
    block = SAMPLE_RATE // 1000
    blocks = max(1, len(signal) // block)
    peaks = np.abs(signal[: blocks * block]).reshape(blocks, block).max(axis=1)
    att = np.exp(-1.0 / max(attack_ms, 1e-3))
    rel = np.exp(-1.0 / max(release_ms, 1e-3))
    env = np.empty_like(peaks)
    level = 0.0
    for i, value in enumerate(peaks):
        coeff = att if value > level else rel
        level = coeff * level + (1 - coeff) * value
        env[i] = level
    out = np.repeat(env, block)
    if len(out) < len(signal):
        out = np.pad(out, (0, len(signal) - len(out)), mode="edge")
    return out[: len(signal)]


def duck_gain(
    speech_mono: np.ndarray, depth_db: float = 6.0, threshold: float = 0.02
) -> np.ndarray:
    """gain curve for the effect bus: 1.0 in silence, down by `depth_db`
    while speech is above `threshold` (linear amplitude)."""
    env = envelope(speech_mono)
    amount = np.clip((env - threshold) / (threshold * 3), 0.0, 1.0)
    return 1.0 - amount * (1.0 - _db(-depth_db))


def rms_db(signal: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(signal)))) if signal.size else 0.0
    return 20 * np.log10(rms) if rms > 0 else -120.0


def mix(
    speech: np.ndarray,
    sfx_bus: np.ndarray | None,
    music: np.ndarray | None = None,
    sfx_offset_db: float = 0.0,
    music_db: float = -24.0,
    mute_spans_ms: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """speech (n, 2) + ducked effects + ducked music -> (n, 2) float, peak
    kept at or below -1 dbfs so nothing clips before loudness normalization.

    effect level is set relative to the speech rms, so a quiet podcast and a
    loud stream get the same balance. `mute_spans_ms` silences speech (bleep)."""
    speech = speech.copy()
    for start_ms, end_ms in mute_spans_ms or []:
        lo = int(SAMPLE_RATE * start_ms / 1000)
        hi = int(SAMPLE_RATE * end_ms / 1000)
        speech[lo:hi] *= 0.0
    mono = speech.mean(axis=1)
    reference_db = rms_db(mono[np.abs(mono) > 1e-4]) if np.any(np.abs(mono) > 1e-4) else -30.0
    out = speech
    gain = duck_gain(mono)
    if sfx_bus is not None and sfx_bus.size:
        bus = _fit(sfx_bus, len(out)) * gain * _db(reference_db + sfx_offset_db)
        out = out + bus[:, None]
    if music is not None and music.size:
        bed = _fit(music, len(out)) * gain[:, None] * _db(reference_db + music_db + 3)
        out = out + bed
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > _db(-1.0):
        out = out * (_db(-1.0) / peak)
    return out


def _fit(signal: np.ndarray, length: int) -> np.ndarray:
    if len(signal) >= length:
        return signal[:length]
    pad = [(0, length - len(signal))] + [(0, 0)] * (signal.ndim - 1)
    return np.pad(signal, pad)


def loop_to(signal: np.ndarray, length: int) -> np.ndarray:
    """repeat a music bed to cover `length` samples, 2 s fade out at the end."""
    if not signal.size:
        return signal
    reps = int(np.ceil(length / len(signal)))
    looped = np.concatenate([signal] * reps, axis=0)[:length]
    fade = min(length, SAMPLE_RATE * 2)
    ramp = np.linspace(1, 0, fade)
    looped[-fade:] *= ramp[:, None] if looped.ndim == 2 else ramp
    return looped


def read_wav(path: Path) -> np.ndarray:
    """16-bit pcm wav -> float (n, channels) in [-1, 1]."""
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit pcm")
        channels = handle.getnchannels()
        data = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    return data.reshape(-1, channels).astype(np.float64) / 32768.0


def write_wav(path: Path, samples: np.ndarray) -> None:
    """float (n,) or (n, channels) -> 16-bit pcm wav at SAMPLE_RATE."""
    if samples.ndim == 1:
        samples = samples[:, None]
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(samples.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def word_rms_db(speech_mono: np.ndarray, spans_ms: list[tuple[int, int]]) -> list[float]:
    """loudness of each word span, used to find emphasised words."""
    values = []
    for start_ms, end_ms in spans_ms:
        lo = int(SAMPLE_RATE * start_ms / 1000)
        hi = max(lo + 1, int(SAMPLE_RATE * end_ms / 1000))
        values.append(rms_db(speech_mono[lo:hi]))
    return values
