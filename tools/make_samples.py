"""Generate royalty-free sample songs (synthetic music) into samples/.
Run:  python tools/make_samples.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stego.wavio import write_wav  # noqa: E402

FS = 44100


def note(freq, dur, fs=FS, harmonics=(1.0, 0.5, 0.3, 0.15, 0.08), decay=3.0):
    t = np.arange(int(dur * fs)) / fs
    tone = sum(a * np.sin(2 * np.pi * freq * (i + 1) * t) for i, a in enumerate(harmonics))
    env = np.minimum(1, t / 0.01) * np.exp(-decay * t)
    return tone * env


def kick(fs=FS):
    t = np.arange(int(0.25 * fs)) / fs
    f = 50 + 100 * np.exp(-30 * t)
    return np.sin(2 * np.pi * np.cumsum(f) / fs) * np.exp(-12 * t)


def noise_hit(dur, bright, seed, fs=FS):
    rng = np.random.default_rng(seed)       # only for test material, not for the hiding algorithm
    n = rng.standard_normal(int(dur * fs))
    if bright:                               # hi-hat: high frequencies
        n = np.diff(np.concatenate([[0], n]))
    t = np.arange(len(n)) / fs
    return n * np.exp(-(60 if bright else 20) * t)


def song(seconds, bpm, chords, seed, stereo=True):
    n = int(seconds * FS)
    left, right = np.zeros(n + 6 * FS), np.zeros(n + 6 * FS)
    beat = 60 / bpm
    bar = 4 * beat
    melody_scale = [0, 2, 4, 7, 9, 12]
    rng = np.random.default_rng(seed)
    t0, b = 0.0, 0
    while t0 < seconds:
        root = chords[b % len(chords)]
        for semis in (0, 4, 7) if root > 0 else (0, 3, 7):
            f = 220 * 2 ** ((abs(root) + semis - 12) / 12)
            s = int(t0 * FS)
            pad = 0.12 * note(f, bar, decay=0.8)
            left[s:s + len(pad)] += pad
            right[s:s + len(pad)] += pad * 0.8
        bass = 0.35 * note(55 * 2 ** (abs(root) / 12), bar, harmonics=(1, 0.3), decay=1.5)
        s = int(t0 * FS)
        left[s:s + len(bass)] += bass
        right[s:s + len(bass)] += bass
        for q in range(8):
            s = int((t0 + q * beat / 2) * FS)
            if q % 2 == 0:
                k = 0.5 * kick()
                left[s:s + len(k)] += k
                right[s:s + len(k)] += k
            if q in (2, 6):
                sn = 0.15 * noise_hit(0.2, False, seed + b * 8 + q)
                left[s:s + len(sn)] += sn
                right[s:s + len(sn)] += sn
            hh = 0.05 * noise_hit(0.05, True, seed + 1000 + b * 8 + q)
            left[s:s + len(hh)] += hh * 0.7
            right[s:s + len(hh)] += hh
            f = 440 * 2 ** ((abs(root) + melody_scale[rng.integers(len(melody_scale))]) / 12)
            m = 0.12 * note(f, beat, decay=4)
            left[s:s + len(m)] += m * 0.6
            right[s:s + len(m)] += m
        t0 += bar
        b += 1
    mix = np.stack([left[:n], right[:n]], axis=1)
    fade = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (FS * 1.0))
    mix *= fade[:, None]
    mix = mix / np.max(np.abs(mix)) * 0.8 * 32767
    mix = np.round(mix).astype(np.int16)
    return mix if stereo else np.round(mix.mean(axis=1)).astype(np.int16)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "samples")
    os.makedirs(out, exist_ok=True)
    write_wav(os.path.join(out, "song1_stereo_150s.wav"), song(150, 100, [0, 5, -9, 7], 1), FS)
    write_wav(os.path.join(out, "song2_mono_30s.wav"), song(30, 120, [-2, 3, 10, 5], 2, stereo=False), FS)
    print("samples written to", os.path.abspath(out))
