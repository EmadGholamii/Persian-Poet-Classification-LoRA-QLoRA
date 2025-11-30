"""Publication-friendly plots from archived or newly generated numeric results."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"LoRA r=8": "#285c9b", "LoRA r=16": "#649ace",
          "QLoRA r=8": "#258577", "QLoRA r=16": "#6cbba8"}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_single_confusion(matrix, path, title="Test confusion matrix"):
    """Absolute counts and true-class row-normalized percentages."""
    matrix = np.asarray(matrix, dtype=int)
    n = matrix.shape[0]
    row_sum = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, row_sum, out=np.zeros(matrix.shape, dtype=float), where=row_sum != 0) * 100
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), constrained_layout=True)
    for ax, data, name, vmax, suffix in (
        (axes[0], matrix, "Counts", max(1, matrix.max()), ""),
        (axes[1], norm, "Within true class (%)", 100, "%"),
    ):
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.79)
        ax.set(title=name, xlabel="Predicted class ID", ylabel="Actual class ID")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.tick_params(labelsize=8)
        for i in range(n):
            for j in range(n):
                if matrix[i, j] != 0:
                    val = data[i, j]
                    label = f"{val:.0f}" if suffix else str(val)
                    ax.text(j, i, label, ha="center", va="center", fontsize=6.5,
                            color="white" if val > vmax * 0.55 else "#172b44")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    _save(fig, path)


def _label(method, rank):
    return f"{dict(lora='LoRA', qlora='QLoRA')[method.lower()]} r={rank}"


def plot_comparison(rows, path):
    labels = [_label(r['method'], r['rank']) for r in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    ax = axes[0]
    for k, key, color, title in [(0, "test_macro_f1", "#285c9b", "Macro F1"),
                                  (1, "test_micro_f1", "#258577", "Micro F1")]:
        values = [100 * float(r[key]) for r in rows]
        bars = ax.bar(x + (k - 0.5) * .36, values, width=.34, color=color, label=title)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], fontsize=8, padding=3)
    ax.set_ylim(0, 106); ax.set_ylabel("Test F1 (%)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
    for ax, key, scale, title, unit, decimals in [
        (axes[1], "train_time_sec", 60, "Training time", "Minutes", 1),
        (axes[2], "peak_gpu_allocated_mib", 1024, "Peak allocated GPU memory", "GiB", 2),
    ]:
        vals = [float(r[key]) / scale for r in rows]
        bars = ax.bar(x, vals, width=.64, color=[COLORS.get(label, "#285c9b") for label in labels])
        ax.bar_label(bars, labels=[f"{v:.{decimals}f}" for v in vals], padding=4, fontsize=9)
        ax.set(title=title, ylabel=unit, ylim=(0, max(vals)*1.19))
    axes[0].set_title("Test classification performance")
    for ax in axes:
        ax.set_xticks(x, [label.replace(" ", "\n") for label in labels], fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("LoRA vs QLoRA | Original recorded experiments", fontsize=17, fontweight="bold")
    _save(fig, path)


def plot_history(rows, path):
    labels = list(dict.fromkeys((r["method"], r["rank"]) for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    for method, rank in labels:
        select = [r for r in rows if (r["method"], r["rank"]) == (method, rank)]
        label = _label(method, rank)
        x = [r["epoch"] for r in select]
        for ax, key, title in [(axes[0], "train_loss", "Training loss"),
                                (axes[1], "val_loss", "Validation loss"),
                                (axes[2], "val_macro_f1", "Validation macro F1")]:
            ax.plot(x, [r[key] for r in select], "o-" if rank == 8 else "s--", color=COLORS.get(label), label=label, linewidth=2)
            ax.set(title=title, xlabel="Epoch")
    for ax in axes:
        ax.set_xticks([1,2,3,4,5]); ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.22)
    axes[2].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Original training histories | All four configurations", fontsize=17, fontweight="bold")
    _save(fig, path)


def plot_distribution(rows, path):
    fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
    ids = sorted({int(r["class_id"]) for r in rows})
    x = np.arange(len(ids))
    for i, (split, color) in enumerate([("train", "#285c9b"), ("val", "#258577"), ("test", "#c8803a")]):
        subset = {r["class_id"]: r["historical_count"] for r in rows if r["split"] == split}
        ax.bar(x + (i-1)*.27, [subset[k] for k in ids], width=.25, label=split.title(), color=color)
    ax.set_xticks(x, ids)
    ax.set(xlabel="Poet class ID (see class_labels.csv)", ylabel="Poems",
           title="Ganjoor dataset | Strong class imbalance in historical splits")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    _save(fig, path)
