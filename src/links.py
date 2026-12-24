"""Monte Carlo links. Each returns (error rate, standard error) with the standard error taken across independent
channel realizations, so correlated errors inside one realization do not fake precision."""
import numpy as np
import phy

FS, NFFT, CP = 7.68e6, 256, 32            # 30 kHz subcarriers
db = lambda x: 10 ** (np.asarray(x) / 10)


def _stat(err):
    e = err.reshape(len(err), -1).mean(1)
    return float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e)))


def awgn(rng, ebn0_db, k, n=400_000):
    b = rng.integers(0, 2, (200, n // 200 // k * k))
    n0 = 1 / (k * db(ebn0_db))
    x = phy.qam_mod(b, k)
    llr = phy.qam_llr(x + np.sqrt(n0) * phy.cn(rng, *x.shape), n0, k)
    return _stat((llr < 0) != b)


def ofdm_tdl(rng, ebn0_db, delay_spread=100e-9, frames=3000, cp=CP, csi="perfect", k=2, noise=True):
    """One pilot symbol and two data symbols per frame through a block-fading TDL-A channel."""
    h = phy.fading_taps(rng, phy.tdl_pdp(delay_spread, FS), frames)
    n0 = 1 / (k * db(ebn0_db)) if noise else 0.0
    b = rng.integers(0, 2, (frames, 2, NFFT * k))
    pilot = phy.qam_mod(rng.integers(0, 2, (1, 1, NFFT * 2)), 2)
    X = np.concatenate([np.broadcast_to(pilot, (frames, 1, NFFT)), phy.qam_mod(b, k)], 1)
    y = phy.multipath(phy.ofdm_mod(X, cp), h)
    Y = phy.ofdm_demod(y + np.sqrt(n0) * phy.cn(rng, *y.shape), NFFT, cp)
    Htrue = np.fft.fft(h, NFFT, axis=-1)[:, None]
    H = Htrue if csi == "perfect" else Y[:, :1] / pilot
    Z = Y[:, 1:] / H
    llr = phy.qam_llr(Z, np.maximum(n0, 1e-12) / np.abs(H) ** 2, k)
    return {"ber": _stat((llr < 0) != b), "evm": float(np.sqrt(np.mean(np.abs(Z - X[:, 1:]) ** 2))),
            "est_mse": float(np.mean(np.abs(H - Htrue) ** 2)), "n0": n0}


def mimo(rng, ebn0_db, kind, nt=2, nr=4, n=60_000):
    n0 = 1 / (2 * db(ebn0_db))
    H = phy.cn(rng, n, nr, nt)
    b = rng.integers(0, 2, (n, nt, 2))
    x = phy.qam_mod(b, 2)[..., 0]
    y = (H @ x[..., None])[..., 0] + np.sqrt(n0) * phy.cn(rng, n, nr)
    xh, _ = phy.mimo_equalize(y, H, n0, kind)
    return _stat((phy.qam_llr(xh[..., None], 1.0, 2) < 0) != b)


def coded(rng, ebn0_db, blocks=1500, n=128):
    """Rate-1/2 convolutional code, QPSK, AWGN. Returns BER and BLER with their standard errors."""
    b = rng.integers(0, 2, (blocks, n))
    c = phy.conv_encode(b)
    n0 = 1 / (2 * 0.5 * db(ebn0_db))
    x = phy.qam_mod(c, 2)
    err = phy.viterbi(phy.qam_llr(x + np.sqrt(n0) * phy.cn(rng, *x.shape), n0, 2)) != b
    return {"ber": _stat(err), "bler": _stat(err.any(1)[:, None])}
