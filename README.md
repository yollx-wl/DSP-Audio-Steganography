# Hide a Message Inside a Song — Spread Spectrum Audio Steganography
DSP Class Project 1 — Milestone 1

Hides a short text message (up to 128 bytes, UTF-8, so Arabic works too) inside a 16-bit PCM WAV song,
and recovers it **blindly** (only the stego audio + the secret key are needed, not the original song).
The message survives **MP3 128 kbps** compression and a **15 kHz low-pass filter**, with **SNR ≈ 38 dB** (> 35 dB).

**Input and output files are WAV only** (16-bit PCM), as the project asks. MP3 compression is used only inside the
robustness report, as the attack the stego WAV must survive (encoded and decoded in memory, no MP3 file is made).

## How to run (one double-click)
1. Download **`AudioStego_Windows.zip`** from the **Releases** section of this repository (right side of the page),
   unzip it and double-click **`AudioStego.exe`** (no Python needed).
2. Tab **1. Hide message**: the sample song is already selected → type a message and key → **Hide message**.
3. Tab **2. Recover message**: the stego WAV and key are filled in → **Recover message**.
4. Tab **3. Quality & robustness report**: one click → SNR + BER after MP3 128k, LPF 15 kHz, and both together.

### From source (Python 3.10+)
```powershell
pip install -r requirements.txt
python app.py                                   # GUI
python cli.py evaluate samples\song1_stereo_150s.wav --key "my key" --msg "Hello DSP"
python cli.py embed   samples\song1_stereo_150s.wav out\stego.wav --key "my key" --msg "Hello DSP"
python cli.py extract out\stego.wav --key "my key"
python verify.py                                # checks our blocks against numpy + plots
```
Build the executable: `build_exe.bat` (PyInstaller) → `dist\AudioStego\AudioStego.exe`.

## Sample inputs
`samples/song1_stereo_150s.wav` (stereo, 150 s) and `samples/song2_mono_30s.wav` (mono, 30 s),
44.1 kHz 16-bit, synthetic royalty-free music made by `tools/make_samples.py`.
Any 16-bit WAV song works. Minimum audio length for one copy of the message:

| message | 6 B | 12 B | 30 B | 64 B | 128 B (max) |
|---|---|---|---|---|---|
| audio needed | 11 s | 16 s | 31 s | 59 s | 113 s |

Longer songs hold several copies of the message, which the decoder combines → more robust.
Put your own songs in `samples/` (they are git-ignored, so copyrighted songs are never uploaded).

## Example results (song1, 123-byte message, `python cli.py evaluate ...`)
| Condition | sync offset | raw BER | final BER | message |
|---|---|---|---|---|
| No attack | 0 | 0.00 % | 0.00 % | recovered exactly (CRC OK) |
| Low-pass 15 kHz | 0 | 0.00 % | 0.00 % | recovered exactly |
| MP3 128 kbps | 1105 | 0.00 % | 0.00 % | recovered exactly |
| MP3 128k + LPF 15 kHz | 1105 | 0.00 % | 0.00 % | recovered exactly |

SNR = 38.0 dB. Wrong key → no valid message (CRC fails).

Also tested on a real 3.8-minute commercial pop song (loud, heavily mastered) — not included for copyright reasons:
128-byte messages with 3 different keys, after **MP3 128k + LPF 15 kHz**: raw channel BER ≈ 7 %,
**final BER 0.00 %**, message recovered exactly every time. Regression: 40/40 decodes on the samples
(20 keys × clean / MP3+LPF, including 128-byte messages).

## How it works
```
key ──FNV-1a──> seed ──xorshift32──> ±1 chips ──× chip shape [1 1 -1 -1]──> u[n]
message ─UTF-8─> bits + CRC-16 ─> conv. code (K=7, r=1/2) ─> interleaver ─> frame: | SYNC 32 | LENGTH 8 | CODED DATA |
stego  s[n] = x[n] + ( a·b − λ·<x,u>/N ) · u[n]         (one bit b = ±1 per N = 2304 samples)
```
1. **PRNG (from scratch, `stego/prng.py`)** — the key is hashed with FNV-1a to a 32-bit seed, which drives a
   Marsaglia xorshift32 generator. Every 32-bit word gives 32 chips (±1). Same key → same sequence at the receiver.
2. **Spreading** — each chip is sent as the zero-mean shape `[1,1,-1,-1]`, which centres the watermark around
   ~11 kHz (44.1 kHz audio). Real songs are much quieter there than in the bass/mids, so the encoder can afford
   to cancel the song completely (λ = 1, step 3). We measured this on a real song: chip centred at 11 kHz →
   7 % raw BER after MP3; 7 kHz → 16 %; 5.5 kHz → 23 %.
3. **Embedding (Improved Spread Spectrum)** — besides adding `a·b·u`, we subtract the part of the song that
   correlates with `u` (`λ·<x,u>/N`). So at the decoder the song hardly interferes with the correlation.
   `a` follows the local loudness of the song (louder parts hide more), and the total watermark power is set so
   that SNR = 38 dB.
4. **Synchronisation (cross-correlation, `stego/xcorr.py`)** — MP3 delays the audio (~1105 samples). The decoder
   cross-correlates the received audio with the known sync sequence at every lag from −2048 to +4096 and picks
   the peak (see `verify_plots.png`).
5. **Despreading (cross-correlation)** — for each bit, `corr = Σ r[n]·u[n] / N`. All copies of the frame in the
   song are soft-combined (weighted by 1/local RMS). The length is found by testing every length 1…128 and
   keeping the one whose header copies agree best.
6. **Error correction (from scratch, `stego/fec.py`)** — MP3 still flips some bits (≈ 7 % on a loud real song),
   and they come in bursts (loud passages). So payload + CRC are protected by a K = 7, rate-1/2 convolutional
   code (generators 171/133), shuffled by a key-dependent interleaver (Fisher–Yates with our xorshift32), and
   decoded with a soft-decision **Viterbi** decoder. CRC-16 then confirms the message is exact.
7. **Reports** — SNR = 10·log10(Σx² / Σ(y−x)²); BER = wrong bits / total bits, measured on single copies (raw)
   and after combining (final), after each attack.

## Code map and what the team wrote
| File | Content | Written by team? |
|---|---|---|
| `stego/prng.py` | FNV-1a hash, xorshift32 PRNG, chip waveform, interleaver permutation | **Yes — core block, from scratch** |
| `stego/xcorr.py` | cross-correlation, block correlation, sync search | **Yes — core block, from scratch** |
| `stego/codec.py` | framing, ISS embedding, blind extraction, SNR, BER | **Yes** |
| `stego/crc.py` | CRC-16/CCITT | **Yes** |
| `stego/fec.py` | convolutional encoder + soft Viterbi decoder | **Yes** |
| `stego/codec_v1.py` | old format (first release), used only to still decode old stego files | **Yes** |
| `stego/attacks.py` | windowed-sinc FIR low-pass + convolution (ours); MP3 via `lameenc`/`miniaudio` | FIR: **yes**; MP3 codec: library (attack only) |
| `stego/wavio.py` | WAV read/write with Python's `wave` module | thin wrapper over standard library |
| `app.py`, `cli.py` | GUI (Tkinter) and command line | **Yes** |
| `verify.py` | compares our blocks with `numpy.correlate` / `numpy.convolve`, plots with `numpy.fft` | **Yes** (numpy used only to verify) |
| `tools/make_samples.py` | generates the sample songs | **Yes** |

Libraries: `numpy` (array arithmetic only — no `numpy.fft`, `numpy.correlate`, `numpy.random` in the solution),
`lameenc` + `miniaudio` (MP3 encode/decode for the robustness test), `matplotlib` (verification plots only).

**Team members and parts:**

| Member | Part | Files |
|---|---|---|
| يوسف محمد عبد المنعم محمد | PRNG (key → seed → ±1 chips, interleaver) | `stego/prng.py` |
| يوسف محمد وائل طه | Cross-correlation and synchronisation | `stego/xcorr.py`, sync part of `stego/codec.py` |
| جنى محمد هاني حمدي | Embedding (spread spectrum, CRC) | `embed` in `stego/codec.py`, `stego/crc.py` |
| عبدالرحمن تامر نصر سالم | Extraction and error correction (Viterbi) | `extract` in `stego/codec.py`, `stego/fec.py` |
| معاذ احمد محمد عزمي | Evaluation, attacks (FIR LPF, MP3), GUI and executable | `stego/attacks.py`, `verify.py`, `app.py`, `cli.py`, `build_exe.bat` |

## Parameters (shared by encoder and decoder)
`CHIP_SHAPE=(1,1,-1,-1)`, `CHIPS_PER_BIT=576` (N = 2304 samples/bit), `SYNC_BITS=32`, `HEADER_BITS=8` (×4 long),
`CRC=16 bits`, convolutional code K=7 r=1/2 (171/133), `START=4096`, `TARGET_SNR=38 dB`, sync search lags −2048…4096.
