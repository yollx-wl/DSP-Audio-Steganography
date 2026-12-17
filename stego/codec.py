"""
Spread-spectrum embedding and blind extraction  (CORE - written from scratch)

Idea (Direct-Sequence Spread Spectrum + host-interference cancellation):

  * Every (coded) message bit b in {-1,+1} is spread over BIT_LEN audio samples by
    multiplying it with a key-dependent pseudo-random waveform u[n].
  * A plain additive watermark  s = x + a*b*u  is hard to decode blindly because
    the song x itself "leaks" into the correlation  <s,u>.  So we use the
    Improved Spread Spectrum rule (Malvar & Florencio, 2003):

        s = x + (a*b - lam * <x,u>/N) * u

    i.e. we also subtract the part of the song that looks like u. At the decoder
    <s,u>/N = a*b (+ attack noise), so the song barely disturbs the decision.
  * a is scaled with the local loudness of the song (louder part -> stronger
    watermark, quiet part -> weaker) and the total watermark power is fixed so
    the SNR is TARGET_SNR_DB.
  * The payload + CRC is protected by a K=7 rate-1/2 convolutional code
    (stego/fec.py) and decoded with a soft-decision Viterbi decoder, so the
    message survives MP3 even on loud real songs.

Frame layout (repeated until the song ends; decoder soft-combines all copies):

    | SYNC (32 known bits) | LENGTH (8 bits, 4x longer) | CODED( PAYLOAD 8*L bits + CRC-16 ) |

Blind decoding needs only: stego audio + secret key + the constants below.
"""
import numpy as np

from . import codec_v1  # old format, only for decoding old files
from .crc import crc16
from .fec import coded_length, conv_encode, viterbi_decode
from .prng import permutation, pn_samples, pn_sequence
from .xcorr import block_correlation, sync_search

# ---- predefined system parameters (shared by encoder and decoder) ----------
CHIP_SHAPE = (1, 1, -1, -1)   # zero-mean chip waveform, energy centred ~11 kHz @ 44.1 kHz (above the loud part of real songs)
CHIP_LEN = len(CHIP_SHAPE)     # samples per chip
CHIPS_PER_BIT = 576            # chips per bit  (processing gain) -> 2304 samples/bit
BIT_LEN = CHIP_LEN * CHIPS_PER_BIT   # samples per bit
SYNC_BITS = 32
HEADER_BITS = 8
HEADER_SPREAD = 4        # header bits are 4x longer (more robust)
CRC_BITS = 16
START = 4096             # first frame starts here (room for codec delay)
MAX_PAYLOAD = 128        # bytes
TARGET_SNR_DB = 38.0     # requirement is > 35 dB, keep a margin
LAMBDA = 1.0             # host-interference cancellation strength
LAG_MIN, LAG_MAX = -2048, 4096   # sync search range (samples)


# ---- small helpers ---------------------------------------------------------
def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.array([(byte >> (7 - i)) & 1 for byte in data for i in range(8)], dtype=np.int8)


def bits_to_bytes(bits) -> bytes:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        v = 0
        for b in bits[i:i + 8]:
            v = (v << 1) | int(b)
        out.append(v)
    return bytes(out)


def int_to_bits(value: int, n: int) -> np.ndarray:
    return np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.int8)


def sync_pattern(key: str) -> np.ndarray:
    return pn_sequence(key, "sync", SYNC_BITS).astype(np.float64)


def n_info_bits(payload_len: int) -> int:
    return 8 * payload_len + CRC_BITS


def frame_layout(payload_len: int):
    """List of (offset, length, field, index) inside one frame, and frame length."""
    segs, pos = [], 0
    for i in range(SYNC_BITS):
        segs.append((pos, BIT_LEN, "sync", i)); pos += BIT_LEN
    for i in range(HEADER_BITS):
        segs.append((pos, BIT_LEN * HEADER_SPREAD, "hdr", i)); pos += BIT_LEN * HEADER_SPREAD
    for i in range(coded_length(n_info_bits(payload_len))):
        segs.append((pos, BIT_LEN, "data", i)); pos += BIT_LEN
    return segs, pos


def frame_seconds(payload_len: int, fs: int) -> float:
    return frame_layout(payload_len)[1] / fs


def _to_mono(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    return x if x.ndim == 1 else x.mean(axis=1)


def _all_segments(payload_len: int, n: int):
    """Absolute segments of every (complete or partial) frame copy that fit in n samples."""
    segs, flen = frame_layout(payload_len)
    out, k = [], 0
    while START + k * flen < n:
        base = START + k * flen
        for off, ln, field, idx in segs:
            if base + off + ln <= n:
                out.append((base + off, ln, field, idx, k))
        k += 1
    return out, flen


def _payload_info_bits(payload: bytes) -> np.ndarray:
    return np.concatenate([bytes_to_bits(payload),
                           int_to_bits(crc16(bytes([len(payload)]) + payload), CRC_BITS)])


# ---- encoder ----------------------------------------------------------------
def embed(samples: np.ndarray, fs: int, message: str, key: str,
          target_snr_db: float = TARGET_SNR_DB):
    """Hide `message` (UTF-8, <= 128 bytes) in int16 audio. Returns (stego int16, info)."""
    payload = message.encode("utf-8")
    if not 1 <= len(payload) <= MAX_PAYLOAD:
        raise ValueError(f"Message must be 1..{MAX_PAYLOAD} bytes (UTF-8); got {len(payload)}.")
    if not key:
        raise ValueError("Secret key must not be empty.")

    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    mono = x.mean(axis=1)
    n = len(mono)

    segs, flen = _all_segments(len(payload), n)
    if START + flen > n:
        need = (START + flen) / fs
        raise ValueError(f"Audio too short: a {len(payload)}-byte message needs at least "
                         f"{need:.1f} s, the file has {n / fs:.1f} s. "
                         f"Use a longer song or a shorter message.")

    info_bits = _payload_info_bits(payload)
    coded = conv_encode(info_bits)
    # interleave: transmitted bit i is coded bit perm[i] (bursts -> scattered errors)
    coded = coded[permutation(key, "interleave", len(coded))]
    # bits of each field in {-1,+1}
    field_bits = {
        "sync": sync_pattern(key),
        "hdr": 2.0 * int_to_bits(len(payload), HEADER_BITS) - 1,
        "data": 2.0 * coded - 1,
    }
    u = pn_samples(key, n, CHIP_SHAPE)

    # per segment: host projection onto u, and local loudness
    g_rms = np.sqrt(np.mean(mono ** 2)) + 1e-9
    starts, lens, bvals, projs, rmss = [], [], [], [], []
    for s, ln, field, idx, _ in segs:
        xs, us = mono[s:s + ln], u[s:s + ln]
        starts.append(s); lens.append(ln)
        bvals.append(field_bits[field][idx])
        projs.append(np.sum(xs * us) / ln)                 # <x,u>/N  (zero-lag correlation)
        rmss.append(max(np.sqrt(np.mean(xs ** 2)), 0.1 * g_rms, 4.0))
    lens, bvals, projs, rmss = map(np.array, (lens, bvals, projs, rmss))

    # watermark energy budget for the target SNR (per channel)
    budget = np.sum(x ** 2) / x.shape[1] / (10 ** (target_snr_db / 10))
    lam = LAMBDA
    cancel_energy = np.sum(lens * projs ** 2)
    if lam ** 2 * cancel_energy > 0.5 * budget:            # keep half the budget for the bits
        lam = np.sqrt(0.5 * budget / cancel_energy)
    # solve  sum len*(c*rms*b - lam*proj)^2 = budget  for the gain c
    qa = np.sum(lens * rmss ** 2)
    qb = -2 * lam * np.sum(lens * rmss * bvals * projs)
    qc = lam ** 2 * cancel_energy - budget
    c = (-qb + np.sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)

    w = np.zeros(n)
    for s, ln, b, p, r in zip(starts, lens, bvals, projs, rmss):
        w[s:s + ln] = (c * r * b - lam * p) * u[s:s + ln]

    y = np.clip(np.round(x + w[:, None]), -32768, 32767).astype(np.int16)
    if np.asarray(samples).ndim == 1:
        y = y[:, 0]
    copies = sum(1 for seg in segs if seg[2] == "data" and seg[3] == len(coded) - 1)
    info = {
        "payload_bytes": len(payload),
        "frame_seconds": flen / fs,
        "copies": copies,
        "gain": c,
        "lambda": lam,
        "snr_db": snr_db(samples, y),
        "data_bits": info_bits > 0,        # payload + CRC (what the user gets back)
        "coded_bits": coded > 0,           # what is actually transmitted (interleaved order)
    }
    return y, info


# ---- decoder (blind: stego + key only) --------------------------------------
def extract(samples: np.ndarray, fs: int, key: str):
    """Recover the message (current format v2; falls back to the old v1 format so
    stego files made with the first release still decode)."""
    res = _extract_v2(samples, fs, key)
    res["format"] = 2
    if not res["crc_ok"]:
        old = codec_v1.extract(samples, fs, key)
        if old["crc_ok"]:
            old["format"] = 1
            return old
    return res


def _extract_v2(samples: np.ndarray, fs: int, key: str):
    """Recover a v2 message. Returns a dict (message, crc_ok, offset, soft values ...)."""
    mono = _to_mono(samples)
    n = len(mono)
    u = pn_samples(key, n + LAG_MAX + BIT_LEN, CHIP_SHAPE)
    pattern = sync_pattern(key)

    # 1) coarse synchronisation by cross-correlation with the known sync sequence
    sync_ref = u[START:START + SYNC_BITS * BIT_LEN] * np.repeat(pattern, BIT_LEN)
    lags = np.arange(LAG_MIN, LAG_MAX + 1)
    offset, scores = sync_search(mono, sync_ref, START, lags, BIT_LEN)
    sync_t = float(scores.max())

    # 2) fine alignment: the t-score peak can be a sample or two off after MP3/LPF.
    #    At the exact lag the host was cancelled, so the mean sync correlation is
    #    largest there. Try the neighbours in that order until the CRC checks.
    def sync_mean(d):
        return float(np.mean(block_correlation(mono, sync_ref, START + d, BIT_LEN)))
    cands = sorted(range(offset - 3, offset + 4), key=sync_mean, reverse=True)

    best = None
    for d in cands[:4]:
        res = _decode_at(mono, u, d, key)
        if res["crc_ok"]:
            best = res
            break
        if best is None:
            best = res
    best.update({"sync_t": sync_t, "sync_scores": (lags, scores), "coarse_offset": offset})
    return best


def _decode_at(mono: np.ndarray, u: np.ndarray, offset: int, key: str):
    """Despread length + data assuming the stego signal is shifted by `offset` samples."""
    n = len(mono)
    r = np.zeros(n)                       # aligned signal: r[n] = mono[n + offset]
    if offset >= 0:
        r[:n - offset] = mono[offset:]
    else:
        r[-offset:] = mono[:n + offset]
    usable = n - max(offset, 0)
    # same loudness floor as the encoder, so near-silent parts (intro / fade-out)
    # cannot blow up the 1/rms weights
    rms_floor = max(0.1 * np.sqrt(np.mean(mono ** 2)), 4.0)

    def despread(s, ln):
        seg = r[s:s + ln]
        corr = np.sum(seg * u[s:s + ln]) / ln        # despreading = zero-lag correlation
        rms = max(np.sqrt(np.mean(seg ** 2)), rms_floor)
        return corr, corr / rms                      # raw value, value weighted by 1/rms

    # 2a) length field: frame copies sit at different places for every possible length,
    #     so test every length 1..128 and keep the ones whose header copies agree best.
    hdr_len = BIT_LEN * HEADER_SPREAD
    hdr_cache = {}

    def header_soft(L):
        segs, _ = _all_segments(L, usable)
        h = np.zeros(HEADER_BITS)
        k_copies = 0
        for s, ln, field, idx, k in segs:
            if field == "hdr":
                if s not in hdr_cache:
                    hdr_cache[s] = despread(s, ln)[1]
                h[idx] += hdr_cache[s]
                k_copies += idx == 0
        return h, max(k_copies, 1)

    scored = []
    for L in range(1, MAX_PAYLOAD + 1):
        if START + frame_layout(L)[1] > usable:
            break
        h, kc = header_soft(L)
        sign = 2.0 * int_to_bits(L, HEADER_BITS) - 1
        scored.append((float(np.sum(h * sign)) / np.sqrt(kc), L))
    scored.sort(reverse=True)
    if not scored:
        scored = [(0.0, 1)]

    # 2b) data: despread, soft-combine copies, Viterbi decode, check CRC
    result = None
    for _, L in scored[:3]:
        segs, _ = _all_segments(L, usable)
        n_coded = coded_length(n_info_bits(L))
        soft = np.zeros(n_coded)
        raw = []
        for s, ln, field, idx, k in segs:
            if field != "data":
                continue
            corr, wcorr = despread(s, ln)
            soft[idx] += wcorr
            raw.append((idx, corr))
        deint = np.zeros(n_coded)
        deint[permutation(key, "interleave", n_coded)] = soft      # undo the interleaver
        bits = viterbi_decode(deint, n_info_bits(L))
        payload = bits_to_bytes(bits[:8 * L])
        crc_rx = int("".join(str(b) for b in bits[8 * L:]), 2)
        crc_ok = crc_rx == crc16(bytes([L]) + payload)
        res = {
            "message": payload.decode("utf-8", errors="replace"),
            "crc_ok": bool(crc_ok),
            "length": L,
            "offset": offset,
            "soft": soft,          # combined soft values of the coded bits (plotted in the GUI)
            "bits": bits,          # decoded payload + CRC bits
            "raw": raw,            # (coded index, single-copy value) for the raw BER
        }
        if crc_ok:
            return res
        if result is None:
            result = res
    return result


# ---- metrics ----------------------------------------------------------------
def snr_db(original: np.ndarray, modified: np.ndarray) -> float:
    """SNR = 10 log10( sum x^2 / sum (y - x)^2 )."""
    x = np.asarray(original, dtype=np.float64)
    y = np.asarray(modified, dtype=np.float64)
    m = min(len(x), len(y))
    noise = np.sum((y[:m] - x[:m]) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(np.sum(x[:m] ** 2) / noise))


def ber(info: dict, result: dict) -> dict:
    """final BER: decoded payload+CRC bits vs the truth (after combining + Viterbi).
    raw BER: single-copy hard decisions of the transmitted (coded) bits, before any
    combining or error correction - this is the 'channel' error rate."""
    t = np.asarray(info["data_bits"], dtype=bool)
    got = np.asarray(result["bits"]) > 0
    m = min(len(t), len(got))
    final_err = int(np.sum(t[:m] != got[:m])) + abs(len(t) - len(got))
    ct = np.asarray(info["coded_bits"], dtype=bool)
    raw_err = raw_n = 0
    if len(ct) == len(result["soft"]):
        for idx, v in result["raw"]:
            raw_n += 1
            raw_err += int((v > 0) != ct[idx])
    else:                                   # wrong length decoded -> every bit counts as wrong
        raw_err = raw_n = max(len(result["raw"]), 1)
    return {
        "final_ber": final_err / len(t),
        "final_errors": final_err,
        "bits": len(t),
        "raw_ber": raw_err / max(raw_n, 1),
        "raw_bits": raw_n,
    }
