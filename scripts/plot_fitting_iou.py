"""Plot numerical overlap diagnostics from audit_fitting_iou.py (optional matplotlib)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from audit_fitting_iou import OUTPUT, read


def plot(summary, rows):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.set_constrained_layout_pads(wspace=0.05, hspace=0.08)
    ink = "#19364b"
    colors = ["#086b75", "#ba471d", "#554ca2"]
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.set_ylim(0, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dce4e8")
        ax.set_axisbelow(True)

    left, right = axes[0]
    left.set_title("How much overlap survives a small shift?", loc="left")
    right.set_title("Which correct labels rescue the fit?", loc="left")
    steps = [1, 2, 4, 8, 16]
    labels = ["direct", "L", "G", "D", "GD", "GDL", "full_basis", "best_full_basis"]
    for index, (category, color) in enumerate(zip(("sword", "axe", "shield"), colors)):
        stats = summary["blender"][category]
        left.plot(
            [0, *steps],
            [1, *[stats[f"shift_{s}"] for s in steps]],
            "o-",
            color=color,
            label=category.capitalize(),
            lw=2,
        )
        right.bar(
            np.arange(len(labels)) + 0.25 * (index - 1), [stats[k] for k in labels], width=0.24, color=color
        )
    left.set_xticks([0, *steps])
    left.set_xlabel("Translation of the true mask in pixels")
    left.legend(frameon=False, loc="upper right", ncol=3, fontsize=9)
    right.set_xticks(range(len(labels)), ["None", "L", "G", "D", "GD", "GDL", "Basis", "Best\nview"])
    right.set_xlabel("G = grip     D = direction     L = length")
    left.set_ylabel("Blender IoU before occlusion")

    for ax, name in zip(axes[1], ("sword-long", "axe-chop")):
        ax.set_title(f"Chop  /  {name}  /  mean of both facings", loc="left")
        group = [r for r in rows if r["item"] == name]
        for j, (key, label, color) in enumerate(
            zip(
                ("donor", "local", "fine175", "dense_full"),
                ("Donor", "Local 175", "Fine 175", "Full search"),
                (ink, "#748c9a", "#e68836", "#288677"),
            )
        ):
            values = [np.mean([r[key] for r in group if r["phase"] == i]) for i in range(4)]
            ax.bar(np.arange(4) + 0.19 * (j - 1.5), values, width=0.18, label=label, color=color)
        ax.set_xticks(range(4), ["Cel 1", "Cel 2", "Cel 3", "Cel 4"])
    axes[1, 0].set_ylabel("Visible IoU")
    axes[1, 0].legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(1.12, -0.1))
    fig.suptitle("Registration errors by shape and animation phase", fontsize=18, color=ink)
    fig.savefig(OUTPUT / "diagnostics.png", dpi=140)


if __name__ == "__main__":
    plot(read(OUTPUT / "summary.json"), read(OUTPUT / "chop.json"))
