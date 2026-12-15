"""
VERIFICATION ONLY  (allowed by the "from-scratch rule": library functions may be used
to *verify* results, not inside the solution).

  1. PRNG: reproducible, balanced, low autocorrelation, different keys -> different sequences
  2. Our cross_correlation  vs  numpy.correlate
  3. Our FIR convolution    vs  numpy.convolve
  4. Plots -> verify_plots.png  (spectrum of song vs watermark, sync search, soft bits)

Run:  python verify.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stego import codec
from stego.attacks import convolve_same, fir_lowpass_taps, lowpass_fir, mp3_roundtrip
from stego.prng import XorShift32, fnv1a32, pn_sequence
from stego.wavio import read_wav
from stego.xcorr import cross_correlation

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


# 1) PRNG ---------------------------------------------------------------------
a = pn_sequence("key", "data", 100000)
check("same key -> same sequence", np.array_equal(a, pn_sequence("key", "data", 100000)))
check("different key -> different sequence", np.mean(a == pn_sequence("key2", "data", 100000)) < 0.52)
check(f"balanced (mean = {a.mean():+.4f})", abs(a.mean()) < 0.01)
ac = [np.mean(a[:-k] * a[k:]) for k in range(1, 50)]
check(f"autocorrelation at lags 1..49 small (max |r| = {max(map(abs, ac)):.4f})", max(map(abs, ac)) < 0.02)
g = XorShift32(1)
check("xorshift32 known first outputs (seed=1 -> 270369, 67634689)", [g.next_u32(), g.next_u32()] == [270369, 67634689])
check("FNV-1a test vectors: '' -> 0x811C9DC5, 'a' -> 0xE40C292C", fnv1a32(b"") == 0x811C9DC5 and fnv1a32(b"a") == 0xE40C292C)

# 2) cross-correlation vs numpy ----------------------------------------------
rng = np.random.default_rng(0)
x, y = rng.standard_normal(3000), rng.standard_normal(200)
lags = np.arange(-150, 2900)
ours = cross_correlation(x, y, lags)
ref_full = np.correlate(x, y, mode="full")            # index j  <->  lag j - (len(y)-1)
ref = ref_full[lags + len(y) - 1]
check(f"cross_correlation == numpy.correlate (max err {np.max(np.abs(ours - ref)):.2e})", np.allclose(ours, ref))

# 3) FIR convolution vs numpy -------------------------------------------------
h = fir_lowpass_taps(44100, 15000)
ours = convolve_same(x, h)
d = (len(h) - 1) // 2
ref = np.convolve(x, h)[d:d + len(x)]
check(f"convolve_same == numpy.convolve (max err {np.max(np.abs(ours - ref)):.2e})", np.allclose(ours, ref))
H = np.abs(np.fft.rfft(h, 8192))
f = np.fft.rfftfreq(8192, 1 / 44100)
check(f"LPF: gain at 10 kHz {20*np.log10(H[np.argmin(abs(f-10000))]):.2f} dB, at 17 kHz "
      f"{20*np.log10(H[np.argmin(abs(f-17000))]):.1f} dB", H[np.argmin(abs(f - 17000))] < 0.01)

# 3b) Error-correcting code + interleaver ----------------------------------------
from stego.fec import conv_encode, viterbi_decode  # noqa: E402
from stego.prng import permutation  # noqa: E402
info_bits = rng.integers(0, 2, 1040)
coded = conv_encode(info_bits)
noisy = (2.0 * coded - 1) + 0.6 * rng.standard_normal(len(coded))      # ~5 % raw bit errors
raw_err = np.mean((noisy > 0) != coded)
dec = viterbi_decode(noisy, len(info_bits))
check(f"Viterbi corrects {100 * raw_err:.1f}% raw errors -> {int(np.sum(dec != info_bits))} errors",
      np.array_equal(dec, info_bits))
p = permutation("key", "interleave", 5000)
check("interleaver is a valid permutation", np.array_equal(np.sort(p), np.arange(5000)))

# 4) End-to-end + plots ---------------------------------------------------------
song, fs = read_wav("samples/song1_stereo_150s.wav")
msg = "Verification message"
stego, info = codec.embed(song, fs, msg, "verify-key")
attacked = lowpass_fir(mp3_roundtrip(stego, fs), fs)
res = codec.extract(attacked, fs, "verify-key")
check(f"SNR {info['snr_db']:.2f} dB > 35 dB", info["snr_db"] > 35)
check(f"recovered after MP3+LPF: {res['message']!r}", res["crc_ok"] and res["message"] == msg)

fig, ax = plt.subplots(3, 1, figsize=(11, 10))
xm = song.astype(float).mean(1)
wm = stego.astype(float).mean(1) - xm
seg = slice(fs * 10, fs * 10 + 65536)
F = np.fft.rfftfreq(65536, 1 / fs)
ax[0].plot(F, 20 * np.log10(np.abs(np.fft.rfft(xm[seg] * np.hanning(65536))) + 1e-9), lw=0.5, label="song")
ax[0].plot(F, 20 * np.log10(np.abs(np.fft.rfft(wm[seg] * np.hanning(65536))) + 1e-9), lw=0.5, label="hidden watermark")
ax[0].axvline(15000, color="k", ls="--", lw=0.8, label="15 kHz LPF")
ax[0].set(title=f"Spectrum (numpy.fft used for plotting only)   SNR = {info['snr_db']:.1f} dB",
          xlabel="Hz", ylabel="dB"); ax[0].legend()
lags, sc = res["sync_scores"]
ax[1].plot(lags, sc, lw=0.6)
ax[1].set(title=f"Synchronisation by cross-correlation after MP3+LPF: peak at lag {res['offset']} samples",
          xlabel="lag (samples)", ylabel="t-score")
ax[2].stem(res["soft"], markerfmt=" ", basefmt="k-")
ax[2].set(title="Despread soft bit values after MP3+LPF (sign = decided bit)", xlabel="bit index")
fig.tight_layout()
fig.savefig("verify_plots.png", dpi=110)
print("plots saved to verify_plots.png")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
