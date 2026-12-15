"""
Pseudo-random sequence generator seeded by the secret key  (CORE BLOCK - written from scratch)

    secret key --FNV-1a hash--> 32-bit seed --Xorshift32--> +1/-1 chip sequence

Pure Python: no `random`, no `numpy.random`, no `hashlib`.
The same key always gives the same sequence, so the receiver can rebuild
the exact spreading code that the sender used (blind extraction).
"""
import numpy as np

MASK32 = 0xFFFFFFFF          # keeps numbers inside 32 bits
FNV_OFFSET = 0x811C9DC5      # FNV-1a offset basis
FNV_PRIME = 0x01000193       # FNV-1a prime
NONZERO_SEED = 0x9E3779B9    # xorshift must never start at 0


def fnv1a32(data: bytes) -> int:
    """FNV-1a 32-bit hash: for every byte, h ^= byte; h *= prime (mod 2^32)."""
    h = FNV_OFFSET
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & MASK32
    return h


def key_to_seed(key: str, salt: str = "") -> int:
    """32-bit seed = FNV-1a(salt | key).

    Different salts give independent sequences from the same key
    (one for synchronisation, one for the data spreading code).
    Works on the UTF-8 bytes, so Arabic keys are fine too.
    """
    h = fnv1a32((salt + "|" + key).encode("utf-8"))
    return h if h != 0 else NONZERO_SEED


class XorShift32:
    """Marsaglia xorshift32 generator, period 2^32 - 1."""

    def __init__(self, seed: int):
        self.state = (seed & MASK32) or NONZERO_SEED

    def next_u32(self) -> int:
        x = self.state
        x ^= (x << 13) & MASK32
        x ^= x >> 17
        x ^= (x << 5) & MASK32
        self.state = x
        return x

    def chips(self, n: int) -> np.ndarray:
        """Return n chips in {-1, +1}. Each 32-bit word gives 32 chips (one per bit)."""
        n_words = (n + 31) // 32
        words = [self.next_u32() for _ in range(n_words)]
        w = np.array(words, dtype=np.uint64)
        bits = (w[:, None] >> np.arange(32, dtype=np.uint64)) & 1      # unpack bits LSB first
        bits = bits.reshape(-1)[:n].astype(np.int8)
        return (2 * bits - 1).astype(np.int8)                          # 0/1 -> -1/+1


def permutation(key: str, salt: str, n: int) -> np.ndarray:
    """Key-dependent random permutation of 0..n-1 (Fisher-Yates shuffle with xorshift32).
    Used as an interleaver: spreads bursts of MP3 errors over the whole frame."""
    g = XorShift32(key_to_seed(key, salt))
    p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = g.next_u32() % (i + 1)
        p[i], p[j] = p[j], p[i]
    return np.array(p, dtype=np.int64)


def pn_sequence(key: str, salt: str, n_chips: int) -> np.ndarray:
    """+/-1 chip sequence of length n_chips for (key, salt)."""
    return XorShift32(key_to_seed(key, salt)).chips(n_chips)


def pn_samples(key: str, n_samples: int, chip_shape) -> np.ndarray:
    """Spreading waveform at the audio sample rate.

    Every chip c in {-1,+1} is sent as c * chip_shape (e.g. [1,1,1,-1,-1,-1]).
    A zero-mean (Manchester-like) shape has no energy at DC / low frequencies,
    where the song is loudest, and little energy above ~fs/len(shape)*1.5, so
    the watermark sits in the mid band: it does not fight the bass and it
    survives the 15 kHz low-pass and MP3.
    """
    shape = np.asarray(chip_shape, dtype=np.float64)
    L = len(shape)
    n_chips = (n_samples + L - 1) // L
    chips = pn_sequence(key, "data", n_chips).astype(np.float64)
    return (chips[:, None] * shape[None, :]).reshape(-1)[:n_samples]
