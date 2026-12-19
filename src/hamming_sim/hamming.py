"""The Hamming(7,4) code: 4 message bits -> 7-bit codeword, corrects any single bit error.

Systematic form: the codeword is [m1 m2 m3 m4 | p1 p2 p3], i.e. the message followed by
three parity bits. All arithmetic is modulo 2 (XOR).
"""

import itertools

import numpy as np

N, K = 7, 4  # codeword length, message length
RATE = K / N  # code rate: 4 information bits per 7 transmitted bits

# Parity part P (4x3): row i says which parity bits depend on message bit i.
P = np.array(
    [
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int8,
)

# Generator matrix G = [I_4 | P]: codeword c = m @ G (mod 2)
G = np.hstack([np.eye(K, dtype=np.int8), P])

# Parity-check matrix H = [P^T | I_3]: every codeword satisfies H @ c = 0 (mod 2)
H = np.hstack([P.T, np.eye(N - K, dtype=np.int8)])


def _syndrome_to_int(s: np.ndarray) -> np.ndarray:
    """Turn each 3-bit syndrome row into an integer 0..7, to use as a table index."""
    return s[..., 0] * 4 + s[..., 1] * 2 + s[..., 2]


# Lookup table: syndrome (as integer) -> position of the bit to flip (-1 = no error).
# A single error in position j gives syndrome = column j of H, and all 7 columns are
# different and non-zero. That is exactly why every single error can be corrected.
SYNDROME_TABLE = np.full(2 ** (N - K), -1, dtype=np.int64)
for _j in range(N):
    SYNDROME_TABLE[_syndrome_to_int(H[:, _j])] = _j


def encode(messages: np.ndarray) -> np.ndarray:
    """Encode an array of 4-bit messages (shape (..., 4)) into 7-bit codewords."""
    return (messages @ G) % 2


def syndrome(received: np.ndarray) -> np.ndarray:
    """Syndrome s = H r (mod 2) of each received word. Zero means 'looks like a codeword'."""
    return (received @ H.T) % 2


def decode(received: np.ndarray) -> np.ndarray:
    """Correct up to one bit error per word, then return the 4 message bits.

    1. Compute the syndrome.
    2. Look up which bit (if any) that syndrome points to, and flip it.
    3. The code is systematic, so the message is simply the first 4 bits.
    """
    received = np.array(received, dtype=np.int8, copy=True)
    pos = SYNDROME_TABLE[_syndrome_to_int(syndrome(received))]  # bit to flip, or -1
    rows = np.nonzero(pos >= 0)[0]  # words that need a correction
    received[rows, pos[rows]] ^= 1  # flip the bit the syndrome points to
    return received[:, :K]


def minimum_distance() -> int:
    """Smallest Hamming weight of a non-zero codeword (= 3 for Hamming(7,4)).

    A code with minimum distance d corrects floor((d - 1) / 2) errors, so d = 3 -> 1 error.
    """
    messages = np.array(list(itertools.product([0, 1], repeat=K))[1:], dtype=np.int8)
    return int(encode(messages).sum(axis=1).min())


def ber_theory(p: np.ndarray) -> np.ndarray:
    """Exact information-bit error rate after decoding, for channel flip probability p.

    The code is linear and the channel is symmetric, so we can assume the all-zero codeword
    was sent. Then we go through all 2^7 = 128 possible error patterns e: each one occurs
    with probability p^w (1-p)^(7-w), where w is its weight. We decode it and count how many
    of the 4 message bits come out wrong.
    """
    p = np.asarray(p, dtype=float)
    patterns = np.array(list(itertools.product([0, 1], repeat=N)), dtype=np.int8)  # all e
    weights = patterns.sum(axis=1)  # number of flipped bits in each pattern
    msg_errors = decode(patterns).sum(axis=1)  # wrong message bits after decoding
    prob = p[..., None] ** weights * (1 - p[..., None]) ** (N - weights)
    return (prob * msg_errors).sum(axis=-1) / K


def block_error_theory(p: np.ndarray) -> np.ndarray:
    """Probability that a codeword is decoded wrongly: more than one of its 7 bits flipped."""
    p = np.asarray(p, dtype=float)
    return 1 - (1 - p) ** N - N * p * (1 - p) ** (N - 1)
