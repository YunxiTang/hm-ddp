"""Figure of the paper: planning times of HM-iLQR next to published training times.

    cd hm_ddp/tools/paper && uv run --project ../.. python plot_time.py OUTDIR

The numbers are typed in, not measured here. Ours are those of the paper: the planning times of its
retargeting table (first group), the flips, and the walk without a step schedule. The others are what the cited papers state:
DeepMimic (arXiv:1804.02717, "about 2 days on an 8-core machine"), BlinkMimic (arXiv:2611.16422,
3.4 minutes on one RTX 4090) and Learning to Walk in Minutes (arXiv:2109.11978, "under four minutes"
on flat and 20 minutes on uneven terrain, one RTX A6000).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from style import COLORS, INK, MUTED, column

MIN, HOUR, DAY = 60, 3600, 86400
CLIPS = [16, 51, 40, 39, 73, 57, 111, 36]  # planning times of the eight clips [s]
# name, hardware, ours, shortest and longest time [s], text
ROWS = {
    "Humanoid performs recorded motions": [
        ("HM-iLQR, 1 clip", "18-core CPU", True, min(CLIPS), max(CLIPS), "16\u2013111 s"),
        ("HM-iLQR, 8 clips in turn", "18-core CPU", True, sum(CLIPS), sum(CLIPS), "7 min"),
        ("HM-iLQR, 1 flip", "10 CPU threads", True, 4 * MIN, 9 * MIN, "4\u20139 min"),
        ("BlinkMimic, 40 clips", "1 GPU", False, 3.4 * MIN, 3.4 * MIN, "3.4 min"),
        ("DeepMimic, 1 skill", "8-core CPU", False, 2 * DAY, 2 * DAY, "2 days"),
    ],
    "Quadruped walks": [
        ("HM-iLQR, 1 walk, flat", "10 CPU threads", True, 1.5 * MIN, 4 * MIN, "1.5\u20134 min"),
        ("Rudin et al., flat", "1 GPU", False, 4 * MIN, 4 * MIN, "< 4 min"),
        ("Rudin et al., uneven", "1 GPU", False, 20 * MIN, 20 * MIN, "20 min"),
    ],
}


def main(out):
    fig, ax = plt.subplots(figsize=column(2.15))
    y, ticks = 0, []
    for title, rows in ROWS.items():
        ax.text(-0.60, y, title, transform=ax.get_yaxis_transform(), va="center", style="italic")
        for name, hardware, ours, a, b, text in rows:
            y += 1
            color = COLORS[0] if ours else COLORS[1]
            ax.plot([a, b], [y, y], color=color, lw=2.5, solid_capstyle="round")
            ax.plot([a, b], [y, y], "o" if ours else "s", color=color, ms=4.5, mec="white", mew=0.5)
            left = b > HOUR
            ax.annotate(text, (a if left else b, y), (-5 if left else 5, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=6.5)
            ax.text(-0.57, y, name, transform=ax.get_yaxis_transform(), va="center", fontsize=6.5)
            ax.text(1.02, y, hardware, transform=ax.get_yaxis_transform(), va="center",
                    fontsize=6.5, color=MUTED)
        y += 1.3
    ax.set_xscale("log")
    ax.set_xlim(10, 4 * DAY)
    ax.set_xticks([10, MIN, 10 * MIN, HOUR, 10 * HOUR, DAY * 2],
                  ["10 s", "1 min", "10 min", "1 h", "10 h", "2 days"])
    ax.minorticks_off()
    ax.set_ylim(y - 0.7, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Time until the motion or policy is ready (log scale)")
    for ours, name in ((True, "planning (ours)"), (False, "training (published)")):
        ax.plot([], [], "o" if ours else "s", color=COLORS[0] if ours else COLORS[1], ms=4.5, label=name)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.92), ncols=2, frameon=False)
    fig.subplots_adjust(left=0.36, right=0.8, bottom=0.18, top=0.93)
    fig.savefig(Path(out) / "time.pdf")


if __name__ == "__main__":
    main(sys.argv[1])
