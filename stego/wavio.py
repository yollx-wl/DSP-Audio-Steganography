"""Basic audio loading / saving (allowed library use: Python's built-in `wave`,
plus `miniaudio` only to *read* MP3 files for the robustness demo)."""
import os
import wave

import numpy as np


def read_wav(path: str):
    """Read a 16-bit PCM WAV. Returns (samples int16 [n, channels], fs)."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("Input must be a 16-bit PCM WAV file "
                             f"(this file is {8 * w.getsampwidth()}-bit).")
        fs, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype="<i2").reshape(-1, ch)
    return data.copy(), fs


def write_wav(path: str, samples: np.ndarray, fs: int):
    samples = np.asarray(samples)
    if samples.ndim == 1:
        samples = samples[:, None]
    with wave.open(path, "wb") as w:
        w.setnchannels(samples.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(fs))
        w.writeframes(samples.astype("<i2").tobytes())


def read_audio(path: str):
    """WAV or MP3 -> (int16 [n, ch], fs)."""
    if os.path.splitext(path)[1].lower() == ".mp3":
        import miniaudio
        dec = miniaudio.decode_file(path, output_format=miniaudio.SampleFormat.SIGNED16)
        data = np.frombuffer(dec.samples, dtype=np.int16).reshape(-1, dec.nchannels)
        return data.copy(), dec.sample_rate
    return read_wav(path)
