"""Closed-form error rates used as references. g is the linear Eb/N0."""
from math import comb
import numpy as np
from scipy.special import erfc

Q = lambda x: 0.5 * erfc(np.asarray(x) / np.sqrt(2))


def qpsk_awgn(g):
    return Q(np.sqrt(2 * g))


def qam16_awgn(g):
    """Exact Gray 16-QAM bit error rate."""
    a = np.sqrt(4 * g / 5)
    return (3 * Q(a) + 2 * Q(3 * a) - Q(5 * a)) / 4


def qpsk_rayleigh(g, L=1):
    """L-branch diversity. Also exact for zero-forcing with L = Nr - Nt + 1 and g per receive branch."""
    mu = np.sqrt(g / (1 + g))
    return ((1 - mu) / 2) ** L * sum(comb(L - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(L))


def conv_union_bound(g):
    """(133,171) rate-1/2 bit error union bound, first five terms of the distance spectrum."""
    return sum(c * Q(np.sqrt(2 * d * 0.5 * g)) for d, c in ((10, 36), (12, 211), (14, 1404), (16, 11633), (18, 77433)))
