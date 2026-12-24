# Bugs and trade-offs

## Problems hit
1. **Ground bounce off by 69 ps.** The reference assumed the floor at z = 0. In the scene it is at -0.0308 m, which predicts
   exactly that error. The reference now reads the floor height, and the difference is 0.009 ps. The tracer was right.
2. **LDPC looked poor.** Plain min-sum decoding gave a BLER of 0.16 at 2 dB. Sum-product gives 0.005 and costs the same on this CPU.
3. **The LDPC run timed out twice** after changes made on a guess. Profiling showed 13 ms per block whatever the decoder, so the block
   budget was the lever, not the algorithm.
4. **Sionna would not import on Windows** (no LLVM library), and then not in a slim container (no `libatomic`). It now has its own image.
5. **First exported channel was useless.** Street-canyon delays span 13 ns, less than one sample at 20 MS/s. Munich spans 757 ns.

## Trade-offs
- **Own simulator and Sionna.** Two independent implementations agree with the same theory; one could be wrong unnoticed.
- **Convolutional code in NumPy** instead of LDPC: short enough to read in full, and it has a tight analytic bound.
- **Stop after 50 block errors:** about 14 % precision where errors are frequent, worse at the last point.
