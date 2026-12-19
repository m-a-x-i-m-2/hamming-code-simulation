"""Run every simulation and make every README figure and table.

Run with:   uv run python scripts/run_all.py      (takes 1-2 minutes)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from hamming_sim import hamming
from hamming_sim.channel import ber_uncoded_theory, crossover_probability
from hamming_sim.plotting import ber_figure, esn0_figure
from hamming_sim.simulate import simulate_hamming, simulate_uncoded

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR, RES_DIR = ROOT / "figures", ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)


def ham_theory(ebn0_db):
    """Theoretical Hamming(7,4) bit error rate at a given Eb/N0."""
    return hamming.ber_theory(crossover_probability(ebn0_db, hamming.RATE))


def main() -> None:
    rng = np.random.default_rng(0)  # fixed seed -> the same numbers every run
    ebn0_db = np.arange(0, 11)  # 0, 1, ..., 10 dB
    rows = []
    for e in ebn0_db:
        unc = simulate_uncoded(float(e), rng, min_errors=1000, max_bits=200_000_000)
        ham = simulate_hamming(float(e), rng, min_errors=1000, max_bits=200_000_000)
        rows.append((e, unc, ham))
        print(f"{e:2d} dB   uncoded BER {unc.ber:.3e} (theory {ber_uncoded_theory(e):.3e})   "
              f"Hamming BER {ham.ber:.3e} (theory {ham_theory(e):.3e})")  # fmt: skip

    # key numbers, from the exact theory curves
    target = 1e-5
    unc_at = brentq(lambda e: np.log10(ber_uncoded_theory(e)) - np.log10(target), 0, 15)
    ham_at = brentq(lambda e: np.log10(ham_theory(e)) - np.log10(target), 0, 15)
    cross = brentq(lambda e: np.log10(ham_theory(e)) - np.log10(ber_uncoded_theory(e)), 1, 8)
    print(f"\nEb/N0 for BER 1e-5:  uncoded {unc_at:.2f} dB,  Hamming {ham_at:.2f} dB  "
          f"->  coding gain {unc_at - ham_at:.2f} dB")  # fmt: skip
    print(f"Hamming is worse than uncoded below {cross:.2f} dB")

    # results table (Markdown, to paste into the README)
    with open(RES_DIR / "results.md", "w") as f:
        f.write("| Eb/N0 (dB) | Uncoded BER (sim) | Uncoded BER (theory) | Hamming BER (sim) | "
                "Hamming BER (theory) | Hamming block error rate (sim) | Hamming bits simulated |\n")  # fmt: skip
        f.write("|---|---|---|---|---|---|---|\n")
        for e, unc, ham in rows:
            f.write(f"| {e} | {unc.ber:.2e} | {ber_uncoded_theory(e):.2e} | {ham.ber:.2e} | "
                    f"{ham_theory(e):.2e} | {ham.bler:.2e} | {ham.bits:,} |\n")  # fmt: skip

    fig = ber_figure(ebn0_db, [u.ber for _, u, _ in rows], [h.ber for _, _, h in rows],
                     cross, unc_at - ham_at, target)  # fmt: skip
    fig.savefig(FIG_DIR / "ber_hero.png")
    esn0_figure().savefig(FIG_DIR / "ber_vs_esn0.png")
    plt.close("all")
    print(f"Saved figures to {FIG_DIR} and table to {RES_DIR}")


if __name__ == "__main__":
    main()
