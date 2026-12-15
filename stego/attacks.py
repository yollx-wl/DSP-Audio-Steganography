"""
Robustness attacks used for the evaluation report.

  * lowpass_fir      : 15 kHz low-pass, windowed-sinc FIR + own convolution (written from scratch)
  * mp3_roundtrip    : MP3 128 kbps encode + decode (lameenc / miniaudio are only codecs,
                       they are the "attack", not part of the hiding algorithm)
"""
import numpy as np


def fir_lowpass_taps(fs: int, cutoff: float, n_taps: int = 255) -> np.ndarray:
    """Windowed-sinc low-pass design with a Hamming window."""
    m = np.arange(n_taps) - (n_taps - 1) / 2
    fc = cutoff / fs
    h = np.where(m == 0, 2 * fc, np.sin(2 * np.pi * fc * m) / (np.pi * np.where(m == 0, 1, m)))
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n_taps) / (n_taps - 1))
    h = h * window
    return h / np.sum(h)


def convolve_same(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """y[n] = sum_k h[k] x[n - k + D], D = group delay -> output aligned with input."""
    n, k = len(x), len(h)
    d = (k - 1) // 2
    xp = np.concatenate([np.zeros(k - 1 - d), x, np.zeros(d)])
    y = np.zeros(n)
    for i in range(k):                       # loop over taps, vectorised over samples
        y += h[k - 1 - i] * xp[i:i + n]
    return y


def lowpass_fir(samples: np.ndarray, fs: int, cutoff: float = 15000.0) -> np.ndarray:
    h = fir_lowpass_taps(fs, cutoff)
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        y = convolve_same(x, h)
    else:
        y = np.stack([convolve_same(x[:, c], h) for c in range(x.shape[1])], axis=1)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def mp3_roundtrip(samples: np.ndarray, fs: int, kbps: int = 128) -> np.ndarray:
    import lameenc
    import miniaudio
    x = np.asarray(samples, dtype=np.int16)
    ch = 1 if x.ndim == 1 else x.shape[1]
    enc = lameenc.Encoder()
    enc.set_bit_rate(kbps)
    enc.set_in_sample_rate(fs)
    enc.set_channels(ch)
    enc.set_quality(2)
    mp3 = enc.encode(np.ascontiguousarray(x).tobytes()) + enc.flush()
    dec = miniaudio.decode(bytes(mp3), output_format=miniaudio.SampleFormat.SIGNED16,
                           nchannels=ch, sample_rate=fs)
    y = np.frombuffer(dec.samples, dtype=np.int16).reshape(-1, ch).copy()
    return y[:, 0] if x.ndim == 1 else y


def mp3_bytes(samples: np.ndarray, fs: int, kbps: int = 128) -> bytes:
    import lameenc
    x = np.asarray(samples, dtype=np.int16)
    enc = lameenc.Encoder()
    enc.set_bit_rate(kbps)
    enc.set_in_sample_rate(fs)
    enc.set_channels(1 if x.ndim == 1 else x.shape[1])
    enc.set_quality(2)
    return bytes(enc.encode(np.ascontiguousarray(x).tobytes()) + enc.flush())
