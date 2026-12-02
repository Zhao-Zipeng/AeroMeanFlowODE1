"""Plot the six supplied lambda-MF summaries without changing their values."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build" / "mplconfig"))
skill_scripts = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "skills" / "scipilot-figure-skill" / "scripts"
sys.path.insert(0, str(skill_scripts))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd
from PIL import Image
from setup_style import setup_style
from layout_tools import add_panel_labels
from visual_qa import audit_layout, render_preview
from export_figure import export_figure


def make_figure():
    setup_style(journal="ieee", lang="en", use_sciplots=False)
    plt.rcParams.update({
        "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.usetex": False,
        "figure.constrained_layout.use": False,
        "savefig.bbox": None,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
    })
    df = pd.read_csv(ROOT / "plot_data.csv")
    assert len(df) == 6
    x = df["lambda_mf"].to_numpy()
    assert list(x) == [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.8), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.15,
                        top=0.875, wspace=0.53, hspace=0.47)
    blue = "#0072B2"
    dispersion = "#7B8790"
    panels = [
        ("success_pct", "Success rate", r"Rate (%)", (0, 105), [0, 25, 50, 75, 100], True),
        ("arrival_pct", "Arrival rate", r"Rate (%)", (0, 105), [0, 25, 50, 75, 100], True),
        ("oi", "OI", "Distance (m)", (0, 1.05), [0, 0.25, 0.5, 0.75, 1.0], True),
        ("aj", "AJ", r"Jerk (m/s$^3$)", (0, 6.4), [0, 2, 4, 6], False),
        ("tl", "TL", "Length (m)", (0, 120), [0, 40, 80, 120], False),
        ("ts", "TS", "Time (s)", (0, 21), [0, 7, 14, 21], False),
        ("as", "AS", "Speed (m/s)", (0, 6.5), [0, 2, 4, 6], True),
        ("pt", "PT", "Inference time (ms)", (0, 3.5), [0, 1, 2, 3], False),
    ]
    rate_handle = error_handle = None
    for ax, (key, title, ylabel, ylim, yticks, higher) in zip(axes.flat, panels):
        ax.set_xscale("log")
        if key.endswith("_pct"):
            handle, = ax.plot(x, df[key], "o-", color=blue, lw=1.15,
                              ms=4.2, markeredgecolor="white", markeredgewidth=0.55)
            if rate_handle is None:
                rate_handle = handle
        else:
            handle = ax.errorbar(x, df[key + "_mean"], yerr=df[key + "_sd"],
                                 color=blue, ecolor=dispersion, fmt="o-",
                                 lw=1.15, elinewidth=0.85, capsize=2.4,
                                 capthick=0.85, ms=4.2, markeredgecolor="white",
                                 markeredgewidth=0.55)
            if error_handle is None:
                error_handle = handle
        arrow = r"$\uparrow$" if higher else r"$\downarrow$"
        ax.set_title(title + " " + arrow, pad=7)
        ax.set_ylabel(ylabel, labelpad=2.5)
        ax.set_xlim(0.078, 6.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xticks(x, ["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#E5E8EB", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", direction="out", length=2.4, width=0.6, pad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
        # The full interval is visible; no unreported statistical interval is added.
        if not key.endswith("_pct"):
            assert ((df[key + "_mean"] - df[key + "_sd"]) >= ylim[0]).all()
            assert ((df[key + "_mean"] + df[key + "_sd"]) <= ylim[1]).all()
    fig.legend([rate_handle, error_handle],
               ["Observed rate", r"Mean $\pm$ 1 SD"],
               loc="upper center", bbox_to_anchor=(0.54, 0.985),
               ncol=2, frameon=False, handlelength=2.1, columnspacing=2.6)
    fig.supxlabel(r"$\lambda_{\mathrm{MF}}$ (log scale)", fontsize=9, y=0.082)
    fig.text(0.5, 0.028, "Effective trials n: 49, 47, 49, 49, 50, 48 (in increasing lambda order)",
             ha="center", va="center", fontsize=8)
    add_panel_labels(fig, axes=axes.flat, style="ieee", fontsize=9,
                     x_offset_pt=0, y_offset_pt=3, ha="left", va="bottom")
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    fig = make_figure()
    render_preview(fig, str(ROOT / "build" / "preview.png"), dpi=180)
    im = Image.open(ROOT / "build" / "preview.png")
    im.convert("L").save(ROOT / "build" / "grayscale.png")
    issues = audit_layout(fig)
    (ROOT / "build" / "layout_qa.json").write_text(
        json.dumps({"issues": issues, "figsize_inches": list(fig.get_size_inches()),
                    "statistic": "sample SD across effective flight trials"},
                   ensure_ascii=False, indent=2))
    print("Layout audit:", issues)
    if issues:
        raise RuntimeError("Resolve layout/glyph issues before export")
    if args.export:
        export_figure(fig, str(ROOT / "lambda-mf-sensitivity"),
                      formats=["pdf", "svg", "png"], dpi=600,
                      size_inches=(7.16, 4.8), grayscale_preview=False, tight=False)
        final_png = Image.open(ROOT / "lambda-mf-sensitivity.png")
        final_png.convert("L").save(ROOT / "lambda-mf-sensitivity_grayscale.png", dpi=(600, 600))
    plt.close(fig)


if __name__ == "__main__":
    main()
