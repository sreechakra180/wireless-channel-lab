import pathlib, sys
import numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import links, phy, theory

rng = lambda s=0: np.random.default_rng(s)
def close(got, want, sigmas=4):
    """Statistical test: 4 standard errors, so a correct simulator fails about once in 16,000 comparisons."""
    assert abs(got[0] - want) < sigmas * got[1], f"{got[0]:.3e} +- {got[1]:.1e}, expected {want:.3e}"


@pytest.mark.parametrize("k,ref", [(2, theory.qpsk_awgn), (4, theory.qam16_awgn)])
@pytest.mark.parametrize("snr", [2, 6])
def test_awgn_matches_theory(k, ref, snr):
    close(links.awgn(rng(snr), snr, k), ref(links.db(snr)))


def test_gray_labels_and_energy():
    for k in (2, 4, 6):
        h, lev = k // 2, phy.pam_levels(k // 2)
        order = np.argsort(lev)
        assert all(bin(a ^ b).count("1") == 1 for a, b in zip(order, order[1:]))
        labels = (np.arange(1 << k)[:, None] >> np.arange(k)[::-1]) & 1
        assert np.mean(np.abs(phy.qam_mod(labels, k)) ** 2) == pytest.approx(1)


def test_tdl_profile_has_the_requested_delay_spread():
    ds, fs = 300e-9, 1e9                        # fine sampling, so rounding is negligible
    p = phy.tdl_pdp(ds, fs); t = np.arange(len(p)) / fs
    rms = np.sqrt(p @ t**2 - (p @ t) ** 2)
    assert p.sum() == pytest.approx(1) and rms == pytest.approx(ds, rel=0.01)


def test_cyclic_prefix_makes_ofdm_exact():
    assert links.ofdm_tdl(rng(), 0, noise=False, frames=50)["evm"] < 1e-10


def test_short_cyclic_prefix_is_detected():
    """Negative test: with a prefix shorter than the channel, interference must appear."""
    assert links.ofdm_tdl(rng(), 0, noise=False, frames=50, cp=2)["evm"] > 1e-3


@pytest.mark.parametrize("snr", [5, 15])
def test_ofdm_over_tdl_matches_rayleigh_theory(snr):
    close(links.ofdm_tdl(rng(snr), snr)["ber"], theory.qpsk_rayleigh(links.db(snr)))


def test_ls_estimation_error_equals_noise_power():
    r = links.ofdm_tdl(rng(3), 10, csi="ls")
    assert r["est_mse"] == pytest.approx(r["n0"], rel=0.02)


@pytest.mark.parametrize("nr", [2, 4])
def test_zero_forcing_diversity_order(nr):
    close(links.mimo(rng(nr), 6, "zf", nr=nr), theory.qpsk_rayleigh(links.db(6), nr - 1))


def test_mmse_beats_zf_and_reports_its_own_noise():
    r = rng(9); H = phy.cn(r, 100_000, 2, 2); n0 = 0.2
    x = phy.qam_mod(r.integers(0, 2, (100_000, 2, 2)), 2)[..., 0]
    y = (H @ x[..., None])[..., 0] + np.sqrt(n0) * phy.cn(r, 100_000, 2)
    xh, v = phy.mimo_equalize(y, H, n0, "mmse"); _, vz = phy.mimo_equalize(y, H, n0, "zf")
    assert np.all(v <= vz * (1 + 1e-9))
    assert np.mean(np.abs(xh - x) ** 2 / v) == pytest.approx(1, abs=0.02)


def test_viterbi_noiseless_and_correction():
    b = rng().integers(0, 2, (20, 100)); llr = 1.0 - 2 * phy.conv_encode(b)
    assert np.array_equal(phy.viterbi(llr), b)
    llr[:, 40:44] *= -1                         # 4 flipped code bits: free distance 10 corrects any 4
    assert np.array_equal(phy.viterbi(llr), b)
    llr[:, 40:60] *= -1                         # a 20-bit burst must not be correctable everywhere
    assert not np.array_equal(phy.viterbi(llr), b)


def test_coded_ber_respects_union_bound():
    r = links.coded(rng(1), 3.0, blocks=6000)["ber"]
    bound = theory.conv_union_bound(links.db(3.0))
    assert r[0] < bound + 4 * r[1] and r[0] > bound / 5
