# Hamming(7,4) Code over a Noisy Channel

> **Monte-Carlo simulation of the Hamming(7,4) error-correcting code over a BPSK/AWGN channel, matching the exact theoretical bit error rate.** The code gains only 0.41 dB at a bit error rate of 10⁻⁵, and is *worse* than sending no code at all below 5.8 dB.

![Bit error rate of uncoded BPSK and Hamming(7,4)](figures/ber_hero.png)

## The setup

1. **Encode:** every 4 message bits become a 7-bit codeword: the 4 message bits plus 3 parity bits (code rate R = 4/7).
2. **Modulate (BPSK):** bit 0 → +1, bit 1 → −1.
3. **Channel (AWGN):** add independent Gaussian noise to every symbol.
4. **Hard decision:** read each received value as 0 or 1 from its sign.
5. **Decode:** compute the syndrome s = H r (mod 2). A single bit error in position j gives a syndrome equal to column j of H. All 7 columns are different and non-zero, so the syndrome says exactly which bit to flip.

The noise level is set by **E<sub>b</sub>/N<sub>0</sub>**, the energy per *information* bit relative to the noise. This is the fair way to compare a code against no code, because the code's 3 extra parity bits cost energy too.

## Results

Simulated over 0–10 dB, counting at least 1,000 bit errors per point (up to 200 million bits), compared with the exact theory:

| | E<sub>b</sub>/N<sub>0</sub> needed for BER 10⁻⁵ |
|---|---|
| Uncoded BPSK | 9.59 dB |
| Hamming(7,4) | 9.17 dB |
| **Coding gain** | **0.41 dB** |

Simulation and theory agree at every point; the full table is in [results/results.md](results/results.md).

## Why the code helps so little

At the same E<sub>b</sub>/N<sub>0</sub>, the code must spread each information bit's energy over 7/4 transmitted symbols, so every symbol is noisier: each one is flipped more often than without coding. The code then corrects one error per 7 bits. At low SNR, two or more errors per codeword are common, so the decoder "corrects" the wrong bit and makes things worse. Only above 5.8 dB does the correction outweigh the energy penalty.

Measured per transmitted symbol (E<sub>s</sub>/N<sub>0</sub>) instead, the code is always better, which shows that the energy cost of the parity bits is what eats the gain:

![Bit error rate against Es/N0](figures/ber_vs_esn0.png)

This is why modern systems use long codes with soft-decision decoding, such as LDPC codes in 5G and Wi-Fi, which gain several dB instead of a fraction of one.

## The theory curves

- **Uncoded:** each bit is flipped with probability p = Q(√(2 E<sub>b</sub>/N<sub>0</sub>)), where Q is the standard normal tail probability.
- **Hamming(7,4):** each coded bit is flipped with probability p = Q(√(2 R E<sub>b</sub>/N<sub>0</sub>)). The code is linear and the channel symmetric, so we can assume the all-zero codeword was sent. The exact bit error rate then follows by going through all 2⁷ = 128 possible error patterns, weighting each by its probability p<sup>w</sup>(1−p)<sup>7−w</sup>, decoding it, and counting the wrong message bits.

## Run it

```bash
uv sync                               # install dependencies
uv run python scripts/run_all.py      # run all simulations, make figures and table (~1 min)
uv run pytest                         # run tests
```

## Project structure

```
src/hamming_sim/
  channel.py     BPSK, AWGN noise, hard decisions, uncoded theory
  hamming.py     generator and parity-check matrices, encoder, syndrome decoder, exact theory
  simulate.py    Monte-Carlo simulation
  plotting.py    figures
scripts/         reproduce all results and figures
tests/           checks: G·Hᵀ = 0, every single error corrected, simulation matches theory
results/         results table
```

## Note on AI use

This project was built with help from Claude Opus 5.5, an AI assistant by Anthropic, which wrote much of the code and helped draft this README. I ran the simulations and checked the results.

## References

1. R. W. Hamming, "Error detecting and error correcting codes," *Bell System Technical Journal*, 29(2), 1950.
2. D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003, chapter 1 (free online).
3. J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.
