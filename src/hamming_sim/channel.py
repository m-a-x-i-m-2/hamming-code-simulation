"""The noisy channel: BPSK modulation over additive white Gaussian noise (AWGN)."""

import numpy as np
from scipy.special import erfc


def q_function(x: np.ndarray) -> np.ndarray:
    """Q(x) = P(Z > x) for a standard normal Z: the tail probability of the noise."""
    return 0.5 * erfc(np.asarray(x) / np.sqrt(2))


def bpsk_modulate(bits: np.ndarray) -> np.ndarray:
    """Map bit 0 -> +1 and bit 1 -> -1 (each symbol has energy 1)."""
    return 1.0 - 2.0 * bits


def noise_sigma(ebn0_db: float, rate: float = 1.0) -> float:
    """Noise standard deviation for a given Eb/N0 (in dB) and code rate.

    Eb is the energy per *information* bit. A code of rate R sends 1/R symbols per information
    bit, so each symbol gets energy Es = R * Eb. With Es = 1, the noise variance is
    sigma^2 = N0 / 2 = 1 / (2 * R * Eb/N0).
    """
    ebn0 = 10 ** (ebn0_db / 10)  # dB -> linear ratio
    return np.sqrt(1.0 / (2.0 * rate * ebn0))


def awgn(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add independent Gaussian noise with standard deviation sigma to every symbol."""
    return x + sigma * rng.standard_normal(x.shape)


def hard_decision(y: np.ndarray) -> np.ndarray:
    """Decide each bit from the sign of the received value: negative -> 1, otherwise 0."""
    return (y < 0).astype(np.int8)


def crossover_probability(ebn0_db: np.ndarray, rate: float = 1.0) -> np.ndarray:
    """Probability p that one symbol is flipped by the channel (after a hard decision).

    A symbol +1 is flipped when the noise is below -1, so p = Q(1 / sigma) = Q(sqrt(2 R Eb/N0)).
    """
    ebn0 = 10 ** (np.asarray(ebn0_db) / 10)
    return q_function(np.sqrt(2 * rate * ebn0))


def ber_uncoded_theory(ebn0_db: np.ndarray) -> np.ndarray:
    """Theoretical bit error rate of uncoded BPSK: p with rate R = 1."""
    return crossover_probability(ebn0_db, rate=1.0)
