"""
Forward error correction  (written from scratch)

Convolutional code, constraint length K = 7, rate 1/2, generators 171/133 (octal)
- the classic NASA/Voyager code - with a soft-decision Viterbi decoder.

Why: the watermark power is fixed by the SNR requirement, so after MP3 some single
bits are wrong. The code adds structured redundancy; the Viterbi decoder uses the
*soft* correlation values (how sure we are about each bit) and corrects the errors.
Gain is about 4-5 dB compared with sending the bits uncoded.
"""
import numpy as np

K = 7                      # constraint length
G = (0o171, 0o133)         # generator polynomials
N_STATES = 1 << (K - 1)    # 64 states
TAIL = K - 1               # zero bits appended so the encoder ends in state 0


def _parity(v: int) -> int:
    p = 0
    while v:
        p ^= v & 1
        v >>= 1
    return p


# trellis tables: for (state, input bit) -> next state and the two output bits
_NEXT = np.zeros((N_STATES, 2), dtype=np.int64)
_OUT = np.zeros((N_STATES, 2, 2), dtype=np.int8)
for _s in range(N_STATES):
    for _b in range(2):
        _reg = (_b << (K - 1)) | _s                     # newest bit on the left
        _NEXT[_s, _b] = _reg >> 1
        _OUT[_s, _b] = [_parity(_reg & G[0]), _parity(_reg & G[1])]

# predecessors of every state: next = (b << 5) | (s >> 1)  ->  b = next >> 5
_PRED = np.zeros((N_STATES, 2), dtype=np.int64)
for _ns in range(N_STATES):
    _PRED[_ns] = [((_ns & (N_STATES // 2 - 1)) << 1) | 0, ((_ns & (N_STATES // 2 - 1)) << 1) | 1]
_IN_BIT = np.arange(N_STATES) >> (K - 2)               # input bit that leads into each state


def coded_length(n_info_bits: int) -> int:
    return 2 * (n_info_bits + TAIL)


def conv_encode(bits) -> np.ndarray:
    """info bits (0/1) -> coded bits (0/1), length 2*(n + 6)."""
    state, out = 0, []
    for b in list(bits) + [0] * TAIL:
        out.extend(_OUT[state, int(b)])
        state = _NEXT[state, int(b)]
    return np.array(out, dtype=np.int8)


def viterbi_decode(soft: np.ndarray, n_info_bits: int) -> np.ndarray:
    """Soft-decision Viterbi. soft[i] > 0 means coded bit i is probably 1.
    Maximises sum(soft * (2c - 1)) over all valid code words."""
    steps = n_info_bits + TAIL
    soft = np.asarray(soft, dtype=np.float64)[:2 * steps].reshape(steps, 2)
    sign = 2.0 * _OUT - 1.0                              # (state, bit, 2) in {-1,+1}
    metric = np.full(N_STATES, -np.inf)
    metric[0] = 0.0                                      # encoder starts in state 0
    choice = np.zeros((steps, N_STATES), dtype=np.int8)  # which predecessor won
    p0, p1, b = _PRED[:, 0], _PRED[:, 1], _IN_BIT
    for t in range(steps):
        r = soft[t]
        m0 = metric[p0] + sign[p0, b] @ r                # branch metric = correlation
        m1 = metric[p1] + sign[p1, b] @ r
        choice[t] = m1 > m0
        metric = np.where(m1 > m0, m1, m0)
    state, bits = 0, []                                  # tail forces end state 0
    for t in range(steps - 1, -1, -1):
        bits.append(_IN_BIT[state])
        state = _PRED[state, choice[t, state]]
    return np.array(bits[::-1][:n_info_bits], dtype=np.int8)
