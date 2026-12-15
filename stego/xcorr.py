"""
Cross-correlation  (CORE BLOCK - written from scratch)

Only element-wise multiply and sum are used. No numpy.correlate / scipy.signal
inside the solution (verify.py uses numpy.correlate only to check these results).

    r_xy[k] = sum_n  x[n + k] * y[n]
"""
import numpy as np


def _segment(x: np.ndarray, start: int, length: int) -> np.ndarray:
    """x[start : start+length], zero-padded if it runs outside the signal."""
    out = np.zeros(length, dtype=np.float64)
    lo, hi = max(start, 0), min(start + length, len(x))
    if hi > lo:
        out[lo - start:hi - start] = x[lo:hi]
    return out


def cross_correlation(x: np.ndarray, y: np.ndarray, lags) -> np.ndarray:
    """r[k] = sum_n x[n+k] * y[n]  for every k in `lags`."""
    y = np.asarray(y, dtype=np.float64)
    m = len(y)
    out = np.empty(len(lags), dtype=np.float64)
    for i, k in enumerate(lags):
        out[i] = np.sum(_segment(x, int(k), m) * y)
    return out


def correlate_at(x: np.ndarray, y: np.ndarray, start: int) -> float:
    """Zero-lag correlation of y with the piece of x that starts at `start`."""
    return float(np.sum(_segment(x, start, len(y)) * y))


def block_correlation(x: np.ndarray, y: np.ndarray, start: int, block: int) -> np.ndarray:
    """Split y into equal blocks and correlate each block with x (at offset `start`).

    Returns one correlation value per block. Used for the per-bit despreading
    and for the synchronisation search.
    """
    n_blocks = len(y) // block
    seg = _segment(x, start, n_blocks * block)
    prod = seg * y[:n_blocks * block]
    return prod.reshape(n_blocks, block).sum(axis=1)


def sync_search(x: np.ndarray, ref: np.ndarray, start: int, lags, block: int):
    """Find the time offset of the stego signal (e.g. MP3 encoder delay).

    For every candidate lag k we correlate x[start+k : ...] with the known sync
    reference, block by block (one block = one sync bit). At the correct lag every
    block gives the same positive value (host interference was cancelled at the
    encoder), so the t-statistic  mean / (std / sqrt(K))  peaks sharply.
    Returns (best_lag, t_scores).
    """
    k_blocks = len(ref) // block
    scores = np.empty(len(lags), dtype=np.float64)
    for i, k in enumerate(lags):
        c = block_correlation(x, ref, start + int(k), block)
        mean = np.sum(c) / k_blocks
        var = np.sum((c - mean) ** 2) / (k_blocks - 1)
        scores[i] = mean / (np.sqrt(var / k_blocks) + 1e-12)
    best = int(lags[int(np.argmax(scores))])
    return best, scores
