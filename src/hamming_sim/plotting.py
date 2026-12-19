"""Figures for the README."""

import matplotlib.pyplot as plt
import numpy as np

from hamming_sim import hamming
from hamming_sim.channel import ber_uncoded_theory, crossover_probability

plt.rcParams.update({"font.size": 11, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False})  # fmt: skip

BLUE, ORANGE, GREY = "#2166ac", "#f46d43", "#8a94a3"


def ber_figure(ebn0_db, ber_unc, ber_ham, crossover_db, gain_db, target=1e-5):
    """Main figure: bit error rate against Eb/N0, simulation (markers) and theory (lines)."""
    x = np.linspace(0, 11, 300)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.semilogy(x, ber_uncoded_theory(x), color=BLUE, lw=1.6, label="Uncoded (theory)")
    ax.semilogy(ebn0_db, ber_unc, "o", color=BLUE, mfc="none", mew=1.6, label="Uncoded (simulation)")
    ax.semilogy(x, hamming.ber_theory(crossover_probability(x, hamming.RATE)), color=ORANGE,
                lw=1.6, label="Hamming(7,4) (theory)")  # fmt: skip
    ax.semilogy(ebn0_db, ber_ham, "s", color=ORANGE, mfc="none", mew=1.6,
                label="Hamming(7,4) (simulation)")  # fmt: skip

    # region where the code is worse than no code at all
    ax.axvspan(0, crossover_db, color=GREY, alpha=0.12)
    ax.text(crossover_db / 2, 1e-5, f"Hamming worse\nthan uncoded\n(below {crossover_db:.1f} dB)",
            ha="center", fontsize=9, color="0.35")  # fmt: skip

    # coding gain arrow at the target BER
    unc_at = np.interp(np.log10(target), np.log10(ber_uncoded_theory(x))[::-1], x[::-1])
    ax.annotate("", (unc_at - gain_db, target), (unc_at, target),
                arrowprops={"arrowstyle": "<->", "color": "0.2"})  # fmt: skip
    ax.annotate(f"coding gain {gain_db:.2f} dB\nat BER {target:.0e}", (unc_at - gain_db / 2, target),
                (7.6, 2e-6), ha="center", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.8})  # fmt: skip

    ax.set_xlabel(r"$E_b/N_0$ (dB)  — energy per information bit")
    ax.set_ylabel("Bit error rate")
    ax.set_xlim(0, 11)
    ax.set_ylim(1e-7, 0.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def esn0_figure():
    """Same curves against Es/N0 (energy per channel symbol): here the code always helps."""
    esn0_db = np.linspace(-3, 11, 300)
    p = crossover_probability(esn0_db)  # rate 1 here: x-axis is already per symbol
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.semilogy(esn0_db, p, color=BLUE, lw=1.6, label="Uncoded")
    ax.semilogy(esn0_db, hamming.ber_theory(p), color=ORANGE, lw=1.6, label="Hamming(7,4)")
    ax.set_xlabel(r"$E_s/N_0$ (dB)  — energy per transmitted symbol")
    ax.set_ylabel("Bit error rate")
    ax.set_ylim(1e-7, 0.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
