"""Link-level building blocks in NumPy. Complex baseband; noise power N0 per complex sample or subcarrier."""
import numpy as np

# 3GPP TR 38.901 table 7.7.2-1, TDL-A: normalized delay, power in dB
TDL_A = np.array([
    [0.0000, -13.4], [0.3819, 0.0], [0.4025, -2.2], [0.5868, -4.0], [0.4610, -6.0], [0.5375, -8.2], [0.6708, -9.9],
    [0.5750, -10.5], [0.7618, -7.5], [1.5375, -15.9], [1.8978, -6.6], [2.2242, -16.7], [2.1718, -12.4], [2.4942, -15.2],
    [2.5119, -10.8], [3.0582, -11.3], [4.0810, -12.7], [4.4579, -16.2], [4.5695, -18.3], [4.7966, -18.9], [5.0066, -16.6],
    [5.3043, -19.9], [9.6586, -29.7]])


def cn(rng, *shape):
    """Circular complex Gaussian, unit variance."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


# ---------------------------------------------------------------- QAM
def pam_levels(bits_per_dim):
    """Gray-labelled PAM amplitudes: element g is the level for the label g."""
    m = 1 << bits_per_dim
    lev = np.empty(m)
    for i in range(m):
        lev[i ^ (i >> 1)] = 2 * i - (m - 1)
    return lev


def qam_mod(bits, k):
    """bits: (..., n*k) with k even. Unit average energy; first k/2 bits label I, the rest Q."""
    h = k // 2
    b = bits.reshape(*bits.shape[:-1], -1, k)
    w = 1 << np.arange(h)[::-1]
    lev = pam_levels(h)
    return (lev[b[..., :h] @ w] + 1j * lev[b[..., h:] @ w]) / np.sqrt(2 * (4**h - 1) / 3)


def qam_llr(y, n0, k):
    """Max-log LLRs, positive means bit 0. n0 broadcasts against y."""
    h = k // 2
    scale = np.sqrt(2 * (4**h - 1) / 3)
    lev = pam_levels(h) / scale
    out = []
    for part in (y.real, y.imag):
        d = (part[..., None] - lev) ** 2
        for b in range(h):
            one = (np.arange(1 << h) >> (h - 1 - b)) & 1 == 1
            out.append((d[..., one].min(-1) - d[..., ~one].min(-1)) / n0)
    return np.stack(out, -1).reshape(*y.shape[:-1], -1)


# ---------------------------------------------------------------- OFDM
def ofdm_mod(X, cp):
    x = np.fft.ifft(X, axis=-1) * np.sqrt(X.shape[-1])
    return np.concatenate([x[..., x.shape[-1] - cp:], x], -1)


def ofdm_demod(y, n, cp):
    return np.fft.fft(y[..., cp:cp + n], axis=-1) / np.sqrt(n)


# ---------------------------------------------------------------- channels
def tdl_pdp(delay_spread, fs, profile=TDL_A):
    """Sample-spaced power-delay profile: each path goes to its nearest sample. Unit total power."""
    p = 10 ** (profile[:, 1] / 10)
    idx = np.rint(profile[:, 0] * delay_spread * fs).astype(int)
    return np.bincount(idx, weights=p / p.sum())


def fading_taps(rng, pdp, n):
    return cn(rng, n, len(pdp)) * np.sqrt(pdp)


def multipath(x, h):
    """Linear convolution per row: symbols (rows, S, T) are sent back to back through taps h (rows, L)."""
    r, s, t = x.shape
    flat = x.reshape(r, -1)
    out = np.zeros_like(flat, dtype=complex)
    for l in range(h.shape[1]):
        out[:, l:] += h[:, l:l+1] * flat[:, :flat.shape[1] - l]
    return out.reshape(r, s, t)


# ---------------------------------------------------------------- MIMO
def mimo_equalize(y, H, n0, kind):
    """y (..., Nr), H (..., Nr, Nt), unit-energy streams. Returns unbiased estimates and per-stream noise variance."""
    Hh = np.conj(np.swapaxes(H, -1, -2))
    nt = H.shape[-1]
    A = Hh @ H + (n0 * np.eye(nt) if kind == "mmse" else 0)
    Ai = np.linalg.inv(A)
    x = (Ai @ Hh @ y[..., None])[..., 0]
    d = np.real(np.einsum("...ii->...i", Ai)) * n0
    if kind == "mmse":                       # remove the bias; residual SINR = 1/d - 1
        return x / (1 - d), d / (1 - d)
    return x, d


# ---------------------------------------------------------------- (133, 171) convolutional code, K = 7
G = (0o133, 0o171)
_S = np.arange(64)
_REG = (np.arange(2)[:, None] << 6) | _S                      # input bit enters at the top
_OUT = np.stack([np.array([[bin(r & g).count("1") & 1 for r in row] for row in _REG]) for g in G], -1)
_NEXT = _REG >> 1
_PREV = np.stack([(_S << 1) & 63, ((_S << 1) & 63) | 1], 1)   # the two predecessors of each state
_IN = _S >> 5                                                 # input bit that leads into each state


def conv_encode(bits):
    """(blocks, n) -> (blocks, 2(n+6)); six zero tail bits."""
    b = np.pad(bits, ((0, 0), (0, 6)))
    st, out = np.zeros(len(b), int), []
    for t in range(b.shape[1]):
        out.append(_OUT[b[:, t], st]); st = _NEXT[b[:, t], st]
    return np.stack(out, 1).reshape(len(b), -1)


def viterbi(llr):
    """Soft-decision Viterbi over all blocks at once. LLR positive means 0."""
    L = llr.reshape(len(llr), -1, 2)
    m = np.full((len(L), 64), -1e18); m[:, 0] = 0
    sign = 1 - 2 * _OUT[_IN[:, None], _PREV]                  # (state, predecessor, 2)
    back = np.empty((L.shape[1], len(L), 64), np.int8)
    for t in range(L.shape[1]):
        cand = m[:, _PREV] + np.einsum("bk,spk->bsp", L[:, t], sign)
        back[t] = cand.argmax(-1); m = cand.max(-1)
    st, bits = np.zeros(len(L), int), []
    for t in range(L.shape[1] - 1, -1, -1):
        bits.append(_IN[st]); st = _PREV[st, back[t][np.arange(len(L)), st]]
    return np.stack(bits[::-1], 1)[:, :-6]
