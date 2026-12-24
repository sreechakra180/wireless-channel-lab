# Wireless link-level and ray-tracing lab

<!-- demo:start -->
[![Watch the demo of Wireless Channel Lab](https://sreechakra180.github.io/project-videos/wireless-channel-lab/thumb.jpg)](https://sreechakra180.github.io/project-videos/wireless-channel-lab/)

**[Watch the video](https://sreechakra180.github.io/project-videos/wireless-channel-lab/)** (0:45, AI voice) · [Google Drive](https://drive.google.com/file/d/1s6ALm29Tm3dAXiojo8QvDZkMoa6z0u9g/view) · **[MP4 file](https://sreechakra180.github.io/project-videos/wireless-channel-lab/video.mp4)**
<!-- demo:end -->

A NumPy OFDM/MIMO link simulator checked against closed-form theory, plus Sionna 2.2 for 5G LDPC, ray tracing and
gradient-based optimization. Everything runs on a CPU.

![Link curves](results/curves.png)

## Results
| Check | Result |
|---|---|
| Theory tests (AWGN, TDL-A fading, MIMO diversity, MMSE noise, Viterbi, union bound) | 16 pass |
| Least-squares channel estimate error, compared with N0 | equal within 2 % |
| Sionna uncoded QPSK and 16-QAM against theory | within 1.6 standard errors at 4 points |
| 5G LDPC, 512 information bits, rate 1/2, 2 dB | BLER 0.0047 (7 errors in 1,500 blocks, so roughly 0.002 to 0.01) |
| Ray tracer, line of sight against Friis | delay error 0.0004 ps, gain error below 1e-6 dB |
| Ray tracer, ground bounce against the image method | 0.009 ps |
| Power allocation at 0 dB: uniform / gradient / exact | 0.98130 / 1.00561 / 1.00561 bit/s/Hz |

The exported Munich channel has 7 paths, 757 ns of excess delay and 96 ns of rms delay spread. [gnuradio-rt-channel](https://github.com/sreechakra180/gnuradio-rt-channel) plays it through GNU Radio.

## Reproduce
```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux and macOS: .venv/bin/pip
docker build -t ece-sionna docker/sionna
python run_all_checks.py
```

## Limits
- "6G" here means the research tools, not a 6G standard. The carrier is 3.5 GHz.
- Path delays are rounded to the nearest sample (130 ns) in the NumPy TDL model. [gnuradio-rt-channel](https://github.com/sreechakra180/gnuradio-rt-channel) does fractional delays.
- Fading is constant within a frame, so Doppler inside a frame is not modelled in this project.
- The lowest points of the curves rest on few errors. Standard errors are in `results/link_curves.json`.
- The ray tracer uses specular paths only: no diffraction or diffuse scattering.

Latest run of every check: [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md). Tool versions are fixed in the Dockerfile and `requirements.txt`.
