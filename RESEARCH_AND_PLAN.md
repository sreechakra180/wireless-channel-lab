# Wireless link and ray-tracing lab: research and plan

## Problem
Testing radio algorithms on hardware needs channel sounders, radios and an anechoic chamber or a drive test. A calibrated
simulator replaces them for algorithm work, but only if its results agree with known answers.

## Background
- [Sionna](https://nvlabs.github.io/sionna/) 2.x: link-level simulation in PyTorch plus a differentiable ray tracer. The ray
  tracer runs on a CPU through LLVM.
- 3GPP TR 38.901 tapped-delay-line profiles; TDL-A is used here.
- Polyanskiy, Poor, Verdu: normal approximation, the best block error rate possible at a given block length.

## Equations
- OFDM with a long enough prefix: `Y[k] = H[k] X[k] + N[k]`, exactly.
- Rayleigh QPSK: `BER = (1 - sqrt(g/(1+g)))/2`, `g = Eb/N0`. Zero-forcing has diversity order `Nr - Nt + 1`.
- MMSE: `W = (H^H H + N0 I)^-1 H^H`, per-stream SINR `1/d - 1` with `d = N0 [(H^H H + N0 I)^-1]_ii`.
- Free space: `|a| = lambda / (4 pi d)`, `tau = d/c`. Water-filling: `p_k = max(mu - 1/g_k, 0)`.

## Architecture
```
NumPy: bits -> [conv. code] -> QAM -> OFDM -> TDL channel -> estimate/equalize -> LLR -> Viterbi -> BER, BLER
Sionna PHY: QAM, 5G LDPC          Sionna RT: scene -> paths -> validation + rt_paths.json -> the gnuradio-rt-channel repository
```

## Failure modes
Wrong Eb/N0 bookkeeping (code rate, bits per symbol), a prefix shorter than the channel, biased MMSE symbols used as if
unbiased, and quoting an error rate that rests on a handful of errors.

## Pass/fail criteria
1. Simulated error rates within 4 standard errors of closed-form theory. Errors are grouped by channel realization.
2. Noise-free OFDM error below 1e-10; a short prefix must be detected.
3. Ray tracer: line-of-sight delay within 1 ps, gain within 0.01 dB; ground bounce within 1 ps of the image method.
4. LDPC never beats the finite-length limit. Gradient power allocation within 1e-3 bit/s/Hz of water-filling.
