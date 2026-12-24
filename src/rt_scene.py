"""Sionna RT: trace a street canyon on CPU, check two paths against geometry, export the paths for the gnuradio-rt-channel repository."""
import json, pathlib, sys
import numpy as np
import sionna.rt as rt

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
C, FC = 299792458.0, 3.5e9
TX, RX, V = np.array([-30.0, 0.0, 20.0]), np.array([30.0, 3.0, 1.5]), np.array([10.0, 0.0, 0.0])


def trace(name, tx, rx, depth, floor_db):
    """Returns the scene and its paths (a, tau, doppler), sorted by delay, down to floor_db below the strongest."""
    scene = rt.load_scene(getattr(rt.scene, name))
    scene.frequency = FC
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter("tx", position=tx.tolist()))
    scene.add(rt.Receiver("rx", position=rx.tolist(), velocity=V.tolist()))
    p = rt.PathSolver()(scene, max_depth=depth, samples_per_src=300_000, refraction=False, seed=1)
    a, tau = p.cir(normalize_delays=False, out_type="numpy")
    a, tau, fd = a.reshape(-1), np.asarray(tau).reshape(-1), np.asarray(p.doppler).reshape(-1)
    keep = np.abs(a) > np.abs(a).max() * 10 ** (floor_db / 20)
    o = np.argsort(tau[keep])
    return scene, a[keep][o], tau[keep][o], fd[keep][o]


def summary(a, tau):
    pw = np.abs(a) ** 2 / np.sum(np.abs(a) ** 2)
    return {"paths": len(a), "path_loss_db": round(float(-10 * np.log10(np.sum(np.abs(a) ** 2))), 2),
            "rms_delay_spread_ns": round(float(np.sqrt(pw @ tau**2 - (pw @ tau) ** 2) * 1e9), 2),
            "max_excess_delay_ns": round(float((tau.max() - tau[0]) * 1e9), 1)}


def main():
    # 1. Validation scene: the line of sight and the ground bounce have exact answers.
    scene, a, tau, fd = trace("simple_street_canyon", TX, RX, 3, -50)
    d = np.linalg.norm(RX - TX)
    z0 = float(scene.mi_scene.bbox().min.z)                            # the floor is not exactly at z = 0
    image = np.linalg.norm([RX[0] - TX[0], RX[1] - TX[1], RX[2] + TX[2] - 2 * z0])
    checks = {
        "los_delay_error_ps": abs(tau[0] - d / C) * 1e12,
        "los_gain_error_db": abs(20 * np.log10(abs(a[0]) / (C / FC / (4 * np.pi * d)))),
        "los_doppler_error_hz": abs(fd[0] - FC / C * V @ (TX - RX) / d),
        "ground_bounce_delay_error_ps": float(np.abs(tau - image / C).min() * 1e12),
    }
    # 2. A richer urban channel, exported for the gnuradio-rt-channel repository.
    _, am, tm, fm = trace("munich", np.array([8.5, 21.0, 27.0]), np.array([45.0, 90.0, 1.5]), 5, -30)
    res = {"carrier_hz": FC, "street_canyon": summary(a, tau), "munich": summary(am, tm),
           "checks": {k: float(f"{v:.3g}") for k, v in checks.items()}}
    (OUT / "rt_scene.json").write_text(json.dumps(res, indent=2) + "\n")
    (OUT / "rt_paths.json").write_text(json.dumps({
        "source": "Sionna RT, munich scene, 3.5 GHz, isotropic antennas, receiver moving at 10 m/s along x",
        "paths": [{"a": [float(z.real), float(z.imag)], "tau_s": float(t), "doppler_hz": float(f)}
                  for z, t, f in zip(am, tm, fm)]}, indent=1) + "\n")
    print(json.dumps(res))
    sys.exit(not (checks["los_delay_error_ps"] < 1 and checks["los_gain_error_db"] < 0.01
                  and checks["los_doppler_error_hz"] < 0.01 and checks["ground_bounce_delay_error_ps"] < 1))


if __name__ == "__main__":
    main()
