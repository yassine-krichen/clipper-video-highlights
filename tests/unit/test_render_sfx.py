import numpy as np
import pytest

from clipper.render import sfx


def _peak_db(signal: np.ndarray) -> float:
    return 20 * np.log10(np.max(np.abs(signal)))


@pytest.mark.parametrize("make", [sfx.whoosh, sfx.pop, sfx.riser, lambda: sfx.beep(300)])
def test_every_effect_peaks_at_or_below_minus_one_dbfs(make):
    sound = make()
    assert sound.size > 0
    assert _peak_db(sound) <= -0.99
    assert np.all(np.isfinite(sound))


def test_effects_are_deterministic():
    assert np.array_equal(sfx.whoosh(), sfx.whoosh())
    assert np.array_equal(sfx.riser(), sfx.riser())
    events = [sfx.SfxEvent("whoosh", 200), sfx.SfxEvent("pop", 900, -6)]
    assert np.array_equal(sfx.render_sfx_bus(events, 2000), sfx.render_sfx_bus(events, 2000))


def test_effects_fade_in_and_out_without_clicks():
    sound = sfx.whoosh()
    edge = int(sfx.SAMPLE_RATE * 0.002)
    assert np.max(np.abs(sound[:edge])) < 0.01
    assert np.max(np.abs(sound[-edge:])) < 0.05


def test_bus_places_whoosh_peak_at_requested_time():
    bus = sfx.render_sfx_bus([sfx.SfxEvent("whoosh", 1000)], 2000)
    peak_ms = np.argmax(np.abs(bus)) / sfx.SAMPLE_RATE * 1000
    assert abs(peak_ms - 1000) < 120


def test_effects_are_ducked_while_speech_is_present():
    n = sfx.SAMPLE_RATE * 2
    speech = np.zeros(n)
    speech[n // 2 :] = 0.3 * np.sin(np.arange(n // 2) * 2 * np.pi * 200 / sfx.SAMPLE_RATE)
    gain = sfx.duck_gain(speech)
    assert gain[: n // 4].mean() == pytest.approx(1.0)
    assert gain[-n // 4 :].mean() < 0.6


def test_mix_never_exceeds_minus_one_dbfs_even_with_hot_speech():
    n = sfx.SAMPLE_RATE * 2
    tone = 0.99 * np.sin(np.arange(n) * 2 * np.pi * 220 / sfx.SAMPLE_RATE)
    speech = np.stack([tone, tone], axis=1)
    bus = sfx.render_sfx_bus([sfx.SfxEvent("whoosh", 500, 6.0)], 2000)
    mixed = sfx.mix(speech, bus)
    assert _peak_db(mixed) <= -0.99


def test_bleep_spans_mute_speech():
    n = sfx.SAMPLE_RATE
    speech = np.full((n, 2), 0.2)
    mixed = sfx.mix(speech, None, mute_spans_ms=[(200, 400)])
    lo, hi = int(0.25 * sfx.SAMPLE_RATE), int(0.35 * sfx.SAMPLE_RATE)
    assert np.all(mixed[lo:hi] == 0)
    assert np.all(mixed[: lo // 2] > 0)


def test_wav_roundtrip(tmp_path):
    signal = np.stack([np.linspace(-0.5, 0.5, 4800)] * 2, axis=1)
    sfx.write_wav(tmp_path / "x.wav", signal)
    back = sfx.read_wav(tmp_path / "x.wav")
    assert back.shape == signal.shape
    assert np.max(np.abs(back - signal)) < 1e-4
