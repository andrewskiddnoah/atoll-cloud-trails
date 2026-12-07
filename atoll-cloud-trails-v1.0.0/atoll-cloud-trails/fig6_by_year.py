import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, MUTED, GRID, AXIS, SURF = ("#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb")
S1, S2 = ("#2a78d6", "#eb6834")
rows = [
    (2019, "GOES-17", 61, 10, 0.00084),
    (2020, "GOES-17", 60, 7, 0.03),
    (2021, "GOES-17", 65, 5, 0.22),
    (2022, "GOES-17", 65, 14, 3e-06),
    (2023, "GOES-18", 61, 3, 0.59),
    (2024, "GOES-18", 59, 9, 0.0025),
    (2025, "GOES-18", 62, 6, 0.089),
]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
ax.axvspan(2021.5, 2023.5, color="#f0efec", zorder=0)
ax.text(2022.5, 25.3, "primary sample", ha="center", va="top", fontsize=7, color=INK2)
ax.text(2020, 25.3, "replication", ha="center", va="top", fontsize=7, color=INK2)
ax.text(2024.5, 25.3, "replication", ha="center", va="top", fontsize=7, color=INK2)
for y, sat, n, k, p in rows:
    share = 100 * k / n
    ax.bar(y, share, width=0.62, color=S1 if sat == "GOES-17" else S2, zorder=2, linewidth=0)
    ax.text(y, share + 0.5, f"{k}/{n}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.axhline(5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=3)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ax.legend(
    handles=[
        Patch(color=S1, label="GOES-17"),
        Patch(color=S2, label="GOES-18"),
        Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label="5% expected by chance"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.0, 0.93),
    fontsize=7,
    frameon=False,
)
ax.set_xticks([r[0] for r in rows])
ax.set_xlim(2018.5, 2025.5)
ax.set_ylim(0, 26)
ax.set_ylabel("atolls above the ghost 95th percentile (%)", color=INK2, fontsize=8)
ax.set_title("Trail-makers by year, each year against its own ghosts", loc="left", fontsize=9, color=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
ax.tick_params(colors=INK2, labelsize=8, length=0)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(sys.argv[1], facecolor=SURF)
