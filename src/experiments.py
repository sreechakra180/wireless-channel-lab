"""NumPy sweeps in parallel processes; writes results/link_curves.json and results/curves.png."""
import json, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import links, theory

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
S = list(range(0, 21, 4))


def job(a):
    name, snr = a
    rng = np.random.default_rng([snr, sum(map(ord, name))])
    if name.startswith("ofdm"):
        return name, snr, links.ofdm_tdl(rng, snr, csi=name[5:], frames=2000)["ber"]
    if name.startswith("mimo"):
        return name, snr, links.mimo(rng, snr, name[5:], n=150_000)
    r = links.coded(rng, snr, blocks=3000)
    return name, snr, (*r["ber"], *r["bler"])


def main():
    jobs = [(n, s) for n in ("ofdm_perfect", "ofdm_ls") for s in S] + [(n, s) for n in ("mimo_zf", "mimo_mmse") for s in range(0, 13, 2)] \
        + [("conv", s) for s in range(0, 6)]
    with ProcessPoolExecutor(3) as ex:
        res = {}
        for n, s, v in ex.map(job, jobs):
            res.setdefault(n, []).append([s, *v])
    (OUT / "link_curves.json").write_text(json.dumps(res, indent=1) + "\n")
    sl = OUT / "sionna_ldpc.json"
    sl = json.loads(sl.read_text())      # committed; the sionna_ldpc check refreshes it

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    def draw(a, name, label, color, marker, col=1):
        d = np.array(res[name]); k = d[:, col] > 0
        a.semilogy(d[k, 0], d[k, col], marker, color=color, label=label, ms=6, ls="none")
    x = np.linspace(0, 20, 100)
    ax[0].semilogy(x, theory.qpsk_rayleigh(links.db(x)), color="#222", lw=1.2, label="Rayleigh theory")
    draw(ax[0], "ofdm_perfect", "perfect channel knowledge", "#2a78d6", "o"); draw(ax[0], "ofdm_ls", "least-squares estimate", "#eb6834", "s")
    ax[0].set_title("QPSK OFDM over 3GPP TDL-A, 100 ns")
    x = np.linspace(0, 12, 100)
    ax[1].semilogy(x, theory.qpsk_rayleigh(links.db(x), 3), color="#222", lw=1.2, label="zero-forcing theory")
    draw(ax[1], "mimo_zf", "zero-forcing", "#2a78d6", "o"); draw(ax[1], "mimo_mmse", "MMSE", "#eb6834", "s")
    ax[1].set_title("QPSK, 2 streams, 4 receive antennas")
    draw(ax[2], "conv", "convolutional K=7, 128 bits", "#2a78d6", "o", 3)
    if sl:
        L = sl; s = [l["ebn0_db"] for l in L]
        ax[2].semilogy(s, [l["limit"] for l in L], color="#222", lw=1.2, label="limit for 512 bits")
        k = [l for l in L if l["bler"] > 0]
        ax[2].semilogy([l["ebn0_db"] for l in k], [l["bler"] for l in k], "s", color="#eb6834", label="5G LDPC, 512 bits (Sionna)")
    ax[2].set_title("Block error rate, rate 1/2, AWGN"); ax[2].set_ylim(1e-6, 2)
    for a, y in zip(ax, ("bit error rate", "bit error rate", "block error rate")):
        a.set(xlabel="Eb/N0 (dB)", ylabel=y); a.grid(alpha=.25); a.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "curves.png", dpi=130)
    print({k: v[-1] for k, v in res.items()})


if __name__ == "__main__":
    main()
