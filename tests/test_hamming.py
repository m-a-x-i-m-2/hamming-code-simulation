"""Tests for the code itself and for the simulation."""

import itertools

import numpy as np

from hamming_sim import hamming
from hamming_sim.channel import ber_uncoded_theory, crossover_probability
from hamming_sim.simulate import simulate_hamming, simulate_uncoded

ALL_MESSAGES = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.int8)  # all 16


def test_generator_and_parity_check_are_compatible():
    # G H^T = 0 (mod 2) means every encoded word passes all parity checks
    assert not ((hamming.G @ hamming.H.T) % 2).any()


def test_every_codeword_has_zero_syndrome():
    assert not hamming.syndrome(hamming.encode(ALL_MESSAGES)).any()


def test_noiseless_roundtrip():
    assert np.array_equal(hamming.decode(hamming.encode(ALL_MESSAGES)), ALL_MESSAGES)


def test_every_single_error_is_corrected():
    codewords = hamming.encode(ALL_MESSAGES)
    for j in range(hamming.N):  # flip bit j in every codeword
        corrupted = codewords.copy()
        corrupted[:, j] ^= 1
        assert np.array_equal(hamming.decode(corrupted), ALL_MESSAGES)


def test_minimum_distance_is_three():
    assert hamming.minimum_distance() == 3


def test_uncoded_simulation_matches_theory():
    rng = np.random.default_rng(0)
    for ebn0_db in [0.0, 3.0, 6.0]:
        sim = simulate_uncoded(ebn0_db, rng, min_errors=2000).ber
        assert abs(sim - ber_uncoded_theory(ebn0_db)) / ber_uncoded_theory(ebn0_db) < 0.1


def test_hamming_simulation_matches_theory():
    rng = np.random.default_rng(0)
    for ebn0_db in [0.0, 3.0, 6.0]:
        sim = simulate_hamming(ebn0_db, rng, min_errors=2000).ber
        theory = hamming.ber_theory(crossover_probability(ebn0_db, hamming.RATE))
        assert abs(sim - theory) / theory < 0.1
