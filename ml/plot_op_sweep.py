"""Chart of an operating-point sweep (scripts/op_sweep.sh): end-to-end recall (logos masked, small logos
masked) against false masks per frame, one curve per model, points labelled with the not-branding bias.

Usage: python ml/plot_op_sweep.py data/runs/op_sweep [--out data/runs/op_sweep/curves.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    runs = {d.name: json.loads((d / "sweep.json").read_text())["rows"] for d in sorted(a.root.iterdir()) if (d / "sweep.json").exists()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, title in ((axes[0], "masked", "logos masked"), (axes[1], "small_masked", "small logos masked (< 80 px)")):
        for name, rows in runs.items():
            fx = [r["false_masks_per_frame"] for r in rows]
            fy = [r[key] * 100 for r in rows]
            ax.plot(fx, fy, "o-", label=name)
            for r, x, y in zip(rows, fx, fy):
                ax.annotate(f"{r['nb_bias']:g}", (x, y), textcoords="offset points", xytext=(4, -10), fontsize=7, color="gray")
        ax.set_xlabel("false masks per frame")
        ax.set_ylabel(f"{title} (%)")
        ax.set_title(f"{title} vs false masks (labels: not-branding bias)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = a.out or a.root / "curves.png"
    fig.savefig(out, dpi=110)
    print(out)
    for name, rows in runs.items():
        print(f"\n{name}")
        print("| bias | masked | small masked | right brand | false masks/frame |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['nb_bias']:g} | {r['masked']:.1%} | {r['small_masked']:.1%} | {r['brand_ok']:.1%} | {r['false_masks_per_frame']:.2f} |")


if __name__ == "__main__":
    main()
