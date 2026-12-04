"""Figures for the internal write-up draft. Numbers are copied from notes/sheetswitch-log.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).parent
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TXT, GRID = "#1f1f1f", "#d9d9d9"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

def bars(ax, groups, series, colors, names, fmt="{:.2f}", ylim=None):
    n = len(series); w = 0.8 / n
    for i, (vals, col, nm) in enumerate(zip(series, colors, names)):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        b = ax.bar(xs, vals, w * 0.92, color=col, label=nm, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TXT)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    if ylim: ax.set_ylim(*ylim)

# Fig 1: whole patch ranking
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bars(ax, ["PHercParis4\nslab A (design)", "PHercParis4\nslab B (held out)", "PHerc0139\n(second scroll)"],
     [[0.815, 0.842, 0.724], [0.703, 0.624, 0.675]], [C1, C2], ["Misalignment feature", "Patch size alone"], ylim=(0, 1.0))
ax.axhline(0.5, color="#9c9c9c", lw=1, ls=(0, (3, 3)), zorder=1); ax.text(2.45, 0.51, "chance", fontsize=8, color="#6b6b6b", ha="right")
ax.set_ylabel("AUC, switched vs clean"); ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("Fig 1. Ranking patches by switch risk", loc="left", fontsize=10)
fig.text(0.01, 0.005, "PHerc0139: size predicts in reverse (smaller tiles switched more), so its strength is 1 minus 0.325. PHerc0139 uses a different label.", fontsize=6.5, color="#6b6b6b")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig1_ranking.png"); plt.close(fig)

# Fig 2: cropper, small multiples (each panel its own scale)
tests = [("PHercParis4 slab A\narea kept 44%", [18.8, 12.3, 18.8]), ("PHercParis4 slab B (held out)\narea kept 43%", [19.7, 11.2, 19.8]),
         ("PHercParis4 slab C, other label\narea kept 44%; 2,859 wrong points", [0.51, 0.28, 0.50]),
         ("PHerc0139 segments\narea kept 46%", [15.8, 17.6, 15.8])]
fig, axs = plt.subplots(1, 4, figsize=(10, 3.2))
for ax, (t, v) in zip(axs, tests):
    ax.bar([0, 1, 2], v, 0.7, color=[C1, C2, C3], zorder=2)
    for x, val in zip([0, 1, 2], v): ax.text(x, val, f"{val:.2f}%" if val < 1 else f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["uncropped", "cropped", "random\ncrop"], fontsize=8)
    ax.set_title(t, fontsize=7.5, loc="left"); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_ylim(0, max(v) * 1.25)
axs[0].set_ylabel("Wrong sheet share of kept points")
fig.suptitle("Fig 2. Clean region cropper at the 50% level (each panel has its own scale; scored only where verified patches or segments exist)", fontsize=9, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "fig2_cropper.png"); plt.close(fig)

# Fig 3: localisation (held-out slab B)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
bars(ax, ["within 1 cell", "within 2 cells", "within 4 cells"], [[0.64, 0.73, 0.82], [0.48, 0.58, 0.74], [0.52, 0.58, 0.73]],
     [C1, C2, C3], ["Detector peak", "Random point", "Strand centre"], ylim=(0, 1.0))
ax.set_ylabel("Share of switched strands"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Fig 3. Locating the switch, held out slab B (1 cell = 20 voxels)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig3_localisation.png"); plt.close(fig)

# Fig 4: negative, gap (kink) rule synthetic vs real
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar([0, 1], [0.975, 0.44], 0.6, color=[C1, C2], zorder=2)
for x, v in zip([0, 1], [0.975, 0.44]): ax.text(x, v, f"{v:.3f}" if v > 0.9 else f"{v:.2f}", ha="center", va="bottom", fontsize=8)
ax.axhline(0.5, color="#9c9c9c", lw=1, ls=(0, (3, 3)), zorder=1)
ax.set_xticks([0, 1]); ax.set_xticklabels(["synthetic switches\n(column AUC)", "real switches in gen-19\n(edge AUC, midpoint rule)"])
ax.set_ylim(0, 1.05); ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_ylabel("AUC")
ax.set_title("Fig 4. Negative: the gap rule does not transfer to real switches", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig4_gap_rule.png"); plt.close(fig)

# Fig 5: negative, ray store label agreement
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar([0, 1, 2], [57.5, 51.7, 43.8], 0.6, color=C1, zorder=2)
for x, v in zip([0, 1, 2], [57.5, 51.7, 43.8]): ax.text(x, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["within 20 voxels", "within 40", "within 80"]); ax.set_ylim(0, 100)
ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_ylabel("Pairs with the same winding label")
ax.set_title("Fig 5. Negative: ray store labels disagree on one verified sheet", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig5_ray_labels.png"); plt.close(fig)
print("figures written")
