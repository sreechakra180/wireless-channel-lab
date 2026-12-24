"""Sionna PHY cross-checks: uncoded QAM against theory, 5G LDPC against the finite-length limit, and gradient-based
power allocation over the ray-traced channel against exact water-filling."""
import json, pathlib, sys
import numpy as np, torch
from scipy.stats import norm
import sionna.phy
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.utils import ebnodb2no
import theory

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
sionna.phy.config.seed = 1
torch.set_num_threads(4)
src, awgn = BinarySource(), AWGN()


def uncoded(k, snr, batch=400, n=1200):
    b = src([batch, n]); no = ebnodb2no(snr, k, 1.0)
    llr = Demapper("maxlog", "qam", k)(awgn(Mapper("qam", k)(b), no), no)
    e = ((llr > 0).float() != b).float().mean(1).numpy()
    return float(e.mean()), float(e.std(ddof=1) / np.sqrt(batch))


def ldpc(snr, k=512, n=1024, batch=250, max_batches=6):
    enc = LDPC5GEncoder(k, n); dec = LDPC5GDecoder(enc, num_iter=20, cn_update="boxplus-phi")
    mp, dm, no = Mapper("qam", 2), Demapper("app", "qam", 2), ebnodb2no(snr, 2, k / n)
    be = fe = blocks = 0
    for _ in range(max_batches):
        b = src([batch, k])
        wrong = dec(dm(awgn(mp(enc(b)), no), no)) != b
        be += int(wrong.sum()); fe += int(wrong.any(1).sum()); blocks += batch
        if fe >= 50:
            break
    return {"ebn0_db": snr, "ber": be / blocks / k, "bler": fe / blocks, "blocks": blocks, "block_errors": fe}


def normal_approximation(snr, k=512, n=1024):
    """Best achievable BLER at this length (Polyanskiy et al.), binary-input AWGN, numerically integrated."""
    es = 10 ** (snr / 10) * k / n; s2 = 1 / (2 * es)
    y = np.linspace(-12, 12, 40001) * max(1, np.sqrt(s2)) ; w = norm.pdf(y, 1, np.sqrt(s2)) * (y[1] - y[0])
    i = 1 - np.logaddexp(0, -2 * y / s2) / np.log(2)
    c = w @ i; v = w @ (i - c) ** 2
    return float(norm.sf((n * c - k + 0.5 * np.log2(n)) / np.sqrt(n * v)))


def water_filling(snr_db=0.0, n=128, bw=100e6):
    d = json.loads((OUT / "rt_paths.json").read_text())["paths"]
    a = np.array([complex(*p["a"]) for p in d]); tau = np.array([p["tau_s"] for p in d])
    f = (np.arange(n) - n / 2) * bw / n
    g = np.abs(np.exp(-2j * np.pi * np.outer(f, tau)) @ a) ** 2; g = g / g.mean() * 10 ** (snr_db / 10)
    inv = np.sort(1 / g)                                         # exact solution by sorting
    for m in range(n, 0, -1):
        mu = (n + inv[:m].sum()) / m
        if mu > inv[m - 1]: break
    exact = np.maximum(mu - 1 / g, 0)
    G = torch.tensor(g); x = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([x], 0.05)
    rate = lambda p: torch.log2(1 + p * G).mean()
    for _ in range(3000):
        opt.zero_grad(); loss = -rate(n * torch.softmax(x, 0)); loss.backward(); opt.step()
    p = n * torch.softmax(x, 0).detach()
    r = lambda q: float(rate(torch.as_tensor(q)))
    return {"uniform_bits_per_hz": r(np.ones(n)), "gradient_bits_per_hz": r(p), "water_filling_bits_per_hz": r(exact),
            "max_power_error": float(np.abs(p.numpy() - exact).max())}


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n"); print(json.dumps(data))


def part_ldpc():
    ld = [dict(ldpc(s), limit=normal_approximation(s)) for s in (0.5, 1.0, 1.5, 2.0)]
    save("sionna_ldpc.json", ld)
    return all(l["bler"] >= l["limit"] * 0.8 for l in ld) and all(a["bler"] >= b["bler"] for a, b in zip(ld, ld[1:]))


def part_links():
    un = []
    for k, ref in ((2, theory.qpsk_awgn), (4, theory.qam16_awgn)):
        for snr in (2.0, 6.0):
            m, s = uncoded(k, snr); t = float(ref(10 ** (snr / 10)))
            un.append({"bits": k, "ebn0_db": snr, "ber": m, "theory": t, "sigmas": round(abs(m - t) / s, 2)})
    wf = water_filling()
    save("sionna_links.json", {"uncoded": un, "power_allocation": wf})
    return (all(u["sigmas"] < 4 for u in un)
            and wf["uniform_bits_per_hz"] < wf["gradient_bits_per_hz"] <= wf["water_filling_bits_per_hz"] + 1e-9
            and wf["water_filling_bits_per_hz"] - wf["gradient_bits_per_hz"] < 1e-3)


if __name__ == "__main__":
    sys.exit(not {"ldpc": part_ldpc, "links": part_links}[sys.argv[1]]())
