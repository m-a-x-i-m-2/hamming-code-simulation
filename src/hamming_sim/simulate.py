"""Monte-Carlo simulation: send random bits through the channel and count the errors."""

from dataclasses import dataclass

import numpy as np

from hamming_sim import hamming
from hamming_sim.channel import awgn, bpsk_modulate, hard_decision, noise_sigma


@dataclass
class SimResult:
    """Outcome of simulating one Eb/N0 point."""

    ebn0_db: float
    bit_errors: int  # wrong information bits
    bits: int  # information bits sent
    block_errors: int  # wrongly decoded codewords (0 for uncoded)
    blocks: int  # codewords sent

    @property
    def ber(self) -> float:
        """Bit error rate: fraction of information bits received wrongly."""
        return self.bit_errors / self.bits

    @property
    def bler(self) -> float:
        """Block error rate: fraction of codewords decoded wrongly."""
        return self.block_errors / self.blocks if self.blocks else float("nan")


def simulate_uncoded(ebn0_db: float, rng: np.random.Generator, min_errors: int = 200,
                     batch: int = 1_000_000, max_bits: int = 50_000_000) -> SimResult:  # fmt: skip
    """Send bits without any code. Stop after min_errors errors (or max_bits bits)."""
    sigma = noise_sigma(ebn0_db, rate=1.0)
    errors, total = 0, 0
    while errors < min_errors and total < max_bits:
        bits = rng.integers(0, 2, batch, dtype=np.int8)  # random information bits
        y = awgn(bpsk_modulate(bits), sigma, rng)  # send through the noisy channel
        errors += int(np.count_nonzero(hard_decision(y) != bits))
        total += batch
    return SimResult(ebn0_db, errors, total, 0, 0)


def simulate_hamming(ebn0_db: float, rng: np.random.Generator, min_errors: int = 200,
                     batch: int = 250_000, max_bits: int = 50_000_000) -> SimResult:  # fmt: skip
    """Send Hamming(7,4)-coded bits. Stop after min_errors bit errors (or max_bits bits).

    Note the code rate: each information bit costs 7/4 channel symbols, so at the same Eb/N0
    every symbol has less energy (noise_sigma takes care of this).
    """
    sigma = noise_sigma(ebn0_db, rate=hamming.RATE)
    bit_err, blk_err, n_bits, n_blocks = 0, 0, 0, 0
    while bit_err < min_errors and n_bits < max_bits:
        msgs = rng.integers(0, 2, (batch, hamming.K), dtype=np.int8)  # batch of 4-bit messages
        y = awgn(bpsk_modulate(hamming.encode(msgs)), sigma, rng)  # encode, modulate, add noise
        decoded = hamming.decode(hard_decision(y))  # hard decision, then correct 1 error
        wrong = decoded != msgs  # which message bits are wrong
        bit_err += int(wrong.sum())
        blk_err += int(wrong.any(axis=1).sum())  # a block is wrong if any of its bits is
        n_bits += msgs.size
        n_blocks += batch
    return SimResult(ebn0_db, bit_err, n_bits, blk_err, n_blocks)
