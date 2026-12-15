# Hide a Message Inside a Song — Spread Spectrum Audio Steganography
DSP Class Project 1 — Milestone 1

Hides a short text message (up to 128 bytes, UTF-8, so Arabic works too) inside a 16-bit PCM WAV song,
and recovers it **blindly** (only the stego audio + the secret key are needed, not the original song).
The message survives **MP3 128 kbps** compression and a **15 kHz low-pass filter**, with **SNR ≈ 38 dB** (> 35 dB).

## How to run (one double-click)
1. Open `dist\AudioStego\` and double-click **`AudioStego.exe`** (no Python needed).
2. Tab **1. Hide message**: the sample song is already selected → type a message and key → **Hide message**.
3. Tab **2. Recover message**: the stego file and key are filled in → **Recover message**.
   You can also pick the MP3 copy (button *Also save MP3 copy* in tab 1) to show recovery after compression.
4. Tab **3. Quality & robustness report**: one click → SNR + BER after MP3 128k, LPF 15 kHz, and both together.

### From source (Python 3.10+)
```powershell
pip install -r requirements.txt
python app.py                                   # GUI
python cli.py evaluate samples\song1_stereo_60s.wav --key "my key" --msg "Hello DSP"
python cli.py embed   samples\song1_stereo_60s.wav out\stego.wav --key "my key" --msg "Hello DSP"
python cli.py extract out\stego.wav --key "my key"
python verify.py                                # checks our blocks against numpy + plots
```
Build the executable: `build_exe.bat` (PyInstaller) → `dist\AudioStego\AudioStego.exe`.

## Sample inputs
`samples/song1_stereo_60s.wav` (stereo, 60 s) and `samples/song2_mono_30s.wav` (mono, 30 s),
44.1 kHz 16-bit, synthetic royalty-free music made by `tools/make_samples.py`.
Any 16-bit WAV song works; a 128-byte message needs ≈ 58 s of audio, a 30-byte message ≈ 14 s.
Longer songs hold several copies of the message, which the decoder combines → more robust.

## Example results (song1, 34-byte message, `python cli.py evaluate ...`)
| Condition | sync offset | raw BER | final BER | message |
|---|---|---|---|---|
| No attack | 0 | 0.00 % | 0.00 % | recovered exactly (CRC OK) |
| Low-pass 15 kHz | 0 | 0.00 % | 0.00 % | recovered exactly |
| MP3 128 kbps | 1105 | 0.00 % | 0.00 % | recovered exactly |
| MP3 128k + LPF 15 kHz | 1105 | 0.00 % | 0.00 % | recovered exactly |

SNR = 38.0 dB. Wrong key → no valid message (CRC fails).

## How it works
```
key ──FNV-1a──> seed ──xorshift32──> ±1 chips ──× chip shape [1 1 1 -1 -1 -1]──> u[n]
message ─UTF-8─> bits + length + CRC-16 ─> frame: | SYNC 32 bits | LENGTH 8 bits | DATA | CRC |
stego  s[n] = x[n] + ( a·b − λ·<x,u>/N ) · u[n]         (one bit b = ±1 per N = 2304 samples)
```
1. **PRNG (from scratch, `stego/prng.py`)** — the key is hashed with FNV-1a to a 32-bit seed, which drives a
   Marsaglia xorshift32 generator. Every 32-bit word gives 32 chips (±1). Same key → same sequence at the receiver.
2. **Spreading** — each chip is sent as the zero-mean shape `[1,1,1,-1,-1,-1]`, which puts the watermark in the
   ~2–12 kHz band: away from the loud bass of the song, and below the 15 kHz cut-off and MP3's dropped top band.
3. **Embedding (Improved Spread Spectrum)** — besides adding `a·b·u`, we subtract the part of the song that
   correlates with `u` (`λ·<x,u>/N`). So at the decoder the song hardly interferes with the correlation.
   `a` follows the local loudness of the song (louder parts hide more), and the total watermark power is set so
   that SNR = 38 dB.
4. **Synchronisation (cross-correlation, `stego/xcorr.py`)** — MP3 delays the audio (~1105 samples). The decoder
   cross-correlates the received audio with the known sync sequence at every lag from −2048 to +4096 and picks
   the peak (see `verify_plots.png`).
5. **Despreading (cross-correlation)** — for each bit, `corr = Σ r[n]·u[n] / N`; sign → bit. All copies of the
   frame in the song are soft-combined (weighted by 1/local RMS). CRC-16 confirms the message is exact.
6. **Reports** — SNR = 10·log10(Σx² / Σ(y−x)²); BER = wrong bits / total bits, measured on single copies (raw)
   and after combining (final), after each attack.

## Code map and what the team wrote
| File | Content | Written by team? |
|---|---|---|
| `stego/prng.py` | FNV-1a hash, xorshift32 PRNG, chip waveform | **Yes — core block, from scratch** |
| `stego/xcorr.py` | cross-correlation, block correlation, sync search | **Yes — core block, from scratch** |
| `stego/codec.py` | framing, ISS embedding, blind extraction, SNR, BER | **Yes** |
| `stego/crc.py` | CRC-16/CCITT | **Yes** |
| `stego/attacks.py` | windowed-sinc FIR low-pass + convolution (ours); MP3 via `lameenc`/`miniaudio` | FIR: **yes**; MP3 codec: library (attack only) |
| `stego/wavio.py` | WAV read/write with Python's `wave` module | thin wrapper over standard library |
| `app.py`, `cli.py` | GUI (Tkinter) and command line | **Yes** |
| `verify.py` | compares our blocks with `numpy.correlate` / `numpy.convolve`, plots with `numpy.fft` | **Yes** (numpy used only to verify) |
| `tools/make_samples.py` | generates the sample songs | **Yes** |

Libraries: `numpy` (array arithmetic only — no `numpy.fft`, `numpy.correlate`, `numpy.random` in the solution),
`lameenc` + `miniaudio` (MP3 encode/decode for the robustness test), `matplotlib` (verification plots only).

**Team members:** _add names and who did which part here._

## Parameters (shared by encoder and decoder)
`CHIP_SHAPE=(1,1,1,-1,-1,-1)`, `CHIPS_PER_BIT=384` (N = 2304 samples/bit), `SYNC_BITS=32`, `HEADER_BITS=8` (×4 long),
`CRC=16 bits`, `START=4096`, `TARGET_SNR=38 dB`, sync search lags −2048…4096.
