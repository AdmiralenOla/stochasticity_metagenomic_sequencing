#!/usr/bin/env python
"""
Within-pair CV² vs abundance, rendered as a binned median with an
interquartile ribbon, plus a decomposition of the three CV² regimes.

Why not a hexbin + LOESS
------------------------
CV² at n = 2 is a deterministic function of the ratio r = x1/x2,
CV² = 2(r-1)²/(r+1)², with a hard ceiling at 2 reached whenever one parallel
detects a taxon and the other does not.  That makes the "cloud" a degenerate
mixture rather than a continuous scatter, and three things follow:

  * A large share of all observations sit at EXACTLY CV² = 2 — in these data
    44 % overall for kraken, and 77 % in the lowest abundance decade.  The
    cloud is mostly a line.
  * Hexbin colour tracks raw count, and counts fall by four orders of
    magnitude across the abundance range (74,575 observations in the 10⁻⁶ %
    decade vs 6 at 10⁰ %), so the shading reads "most taxa are rare" instead
    of showing how CV² depends on abundance.
  * The conditional distribution of CV² given abundance is BIMODAL (an atom
    at 2 plus a spread below).  LOESS fits the conditional mean of
    log10(CV²), which for a bimodal mixture lands in the sparse gap between
    the modes — tracking a value almost no observation is near.  The LOESS
    assumptions are not met by the points that dominate its shape.

A binned median is robust to all three: it summarises the same observations
without pretending the distribution is unimodal, and because only occupied
bins are drawn the empty lower-left triangle disappears.  (That triangle is
read-count quantization, not biology: with 2 reads vs 1 read, r = 2 and
CV² = 0.222, so a small-but-nonzero CV² is arithmetically impossible at low
abundance.)

No Poisson floor is drawn.  The analytic floor CV² = 100/(N·p) is
UNCONDITIONAL, whereas every plotted observation is conditioned on the taxon
having been detected at all.  At 10⁻⁶ % with N ≈ 10⁷ the expected count is
~0.1 reads, so only taxa that got lucky appear, and conditional on both
parallels landing ≥ 1 read they agree better than unconditional Poisson
predicts.  Comparing a conditional empirical summary to an unconditional
theoretical floor is apples-to-oranges, and produces the spurious
"LOESS crosses the floor" artefact.  The sampling-vs-upstream argument
belongs in the text and in the rarefaction analysis instead.

Outputs
-------
{prefix}_binned.tsv    per (group, abundance bin): counts, median/quartile
                       CV², and the three regime fractions
{prefix}_median.svg    MAIN FIGURE — median CV² per bin (IQR ribbon via
                       --show-iqr), all groups overlaid on one panel
{prefix}_regimes.svg   COMPANION — stacked regime fractions per bin, one
                       panel per group

Grouping is selected with --group-col: 'tool' for the classifier comparison,
'depth' for the rarefaction series (depth labels sort numerically).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory


CV2_CEILING = 2.0

# Regime band styling, drawn bottom-to-top in this order.
REGIME_BANDS = [
    ("frac_zero",     "CV² = 0  (parallels agree exactly)",      "#4c72b0"),
    ("frac_mid",      "0 < CV² < 2  (partial disagreement)",     "#dcdcdc"),
    ("frac_ceiling",  "CV² = 2  (one parallel missed it)",       "#c44e52"),
]

_DEPTH_RE = re.compile(r"^\s*([\d\.]+)\s*([KkMmGg]?)\s*$")


# ── helpers (duplicated locally per codebase convention) ───────────


def depth_to_reads(label: str) -> float:
    """'1M' -> 1e6, '40M' -> 4e7, '500K' -> 5e5.  0.0 if unparseable."""
    m = _DEPTH_RE.match(str(label))
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1.0, "K": 1e3, "M": 1e6, "G": 1e9}[
        m.group(2).upper()
    ]


def sort_groups(labels: list[str]) -> list[str]:
    """Numeric order when every label is a depth, else alphabetical."""
    parsed = [depth_to_reads(x) for x in labels]
    if all(p > 0 for p in parsed):
        return [lbl for _, lbl in sorted(zip(parsed, labels))]
    return sorted(labels)


def cv2_to_fold_change(cv2: float) -> float:
    """Invert CV² = 2(r-1)²/(r+1)² for r >= 1 (n = 2 parallels).

    r = (1 + s) / (1 - s) with s = sqrt(cv2 / 2); cv2 = 2 gives s = 1 and
    r = inf, i.e. one parallel reported zero.
    """
    if not np.isfinite(cv2) or cv2 < 0:
        return float("nan")
    s = np.sqrt(cv2 / 2.0)
    if s >= 1.0:
        return float("inf")
    return float((1.0 + s) / (1.0 - s))


def bin_cv2(
    df: pd.DataFrame, group_col: str, bin_edges: np.ndarray,
    min_obs_per_bin: int, zero_tol: float, ceiling_tol: float,
) -> pd.DataFrame:
    """Per (group, abundance bin): CV² quartiles and regime fractions.

    Each (taxon, pair) observation is binned by its OWN within-pair mean
    abundance — a taxon's abundance is only stable within a pair, so
    collapsing a taxon across pairs first would smear noise generated in
    different abundance regimes onto one x-coordinate.
    """
    centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # geometric midpoints
    rows: list[dict] = []
    for grp, sub in df.groupby(group_col, sort=False):
        a = sub["mean_abundance"].to_numpy(dtype=float)
        c = sub["cv2"].to_numpy(dtype=float)
        tx = sub["taxid"].to_numpy()
        for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            m = (a >= lo) & (a < hi)
            n = int(m.sum())
            rec: dict = {
                group_col:    grp,
                "bin_low":    float(lo),
                "bin_high":   float(hi),
                "bin_center": float(centers[i]),
                "n_obs":      n,
                "n_taxa":     int(len(np.unique(tx[m]))) if n else 0,
            }
            if n >= min_obs_per_bin:
                cv = c[m]
                is_zero = cv <= zero_tol
                is_ceil = cv >= CV2_CEILING - ceiling_tol
                q1, med, q3 = np.percentile(cv, [25, 50, 75])
                rec.update({
                    "median_cv2":   float(med),
                    "q1_cv2":       float(q1),
                    "q3_cv2":       float(q3),
                    "frac_zero":    float(is_zero.mean()),
                    "frac_ceiling": float(is_ceil.mean()),
                    "frac_mid":     float((~is_zero & ~is_ceil).mean()),
                })
            else:
                for k in ("median_cv2", "q1_cv2", "q3_cv2",
                          "frac_zero", "frac_ceiling", "frac_mid"):
                    rec[k] = float("nan")
            rows.append(rec)
    return pd.DataFrame(rows)


# ── plotting ───────────────────────────────────────────────────────


def plot_median(
    binned: pd.DataFrame, group_col: str, groups: list[str],
    palette: dict, display_floor: float, output_path: Path,
    show_iqr: bool,
) -> None:
    """Main figure: median CV² per abundance bin, all groups overlaid.

    The IQR ribbon is off by default.  With four groups the translucent
    bands overlap into visual mud across the mid-abundance range — a milder
    version of the problem the hexbin had.  The distributional information
    is carried by the regimes companion figure and the binned TSV.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    for grp in groups:
        sub = binned[(binned[group_col] == grp)
                     & binned["median_cv2"].notna()].sort_values("bin_center")
        if sub.empty:
            continue
        x = sub["bin_center"].to_numpy()
        y = sub["median_cv2"].to_numpy()
        c = palette[grp]
        ax.plot(x, y, color=c, lw=2.2, marker="o", markersize=4, label=grp,
                zorder=3)
        if show_iqr:
            # Q1 can be exactly 0 (parallels agreeing exactly); clip for the
            # log axis rather than dropping the ribbon.
            lo = np.clip(sub["q1_cv2"].to_numpy(), display_floor, None)
            hi = sub["q3_cv2"].to_numpy()
            ax.fill_between(x, lo, hi, color=c, alpha=0.13, linewidth=0,
                            zorder=2)

    # The n = 2 ceiling: one parallel detected the taxon, the other did not.
    ax.axhline(CV2_CEILING, color="black", ls="--", lw=1.1, alpha=0.7,
               zorder=1)
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.015, CV2_CEILING, "CV² = 2 ceiling (species missing in one parallel)",
            transform=trans, ha="left", va="bottom", fontsize=8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Within-pair mean abundance (%)")
    ax.set_ylabel("Within-pair CV²  (median per bin)")
    subtitle = ("line = median, band = IQR across (species, pair) observations"
                if show_iqr else
                "median across (species, pair) observations, binned by abundance")
    ax.set_title(f"Within-pair stochasticity vs abundance\n{subtitle}")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(loc="lower left", fontsize=9, frameon=False,
              title=group_col.capitalize(), ncols=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[info] wrote {output_path}", file=sys.stderr)


def plot_regimes(
    binned: pd.DataFrame, group_col: str, groups: list[str],
    output_path: Path,
) -> None:
    """Companion: stacked regime fractions per bin, one panel per group."""
    n = len(groups)
    fig, axes = plt.subplots(
        n, 1, figsize=(8.5, 2.5 * n + 1.0), squeeze=False, sharex=True,
    )
    axes = axes[:, 0]

    for ax, grp in zip(axes, groups):
        sub = binned[(binned[group_col] == grp)
                     & binned["frac_mid"].notna()].sort_values("bin_center")
        if sub.empty:
            ax.set_title(f"{grp} (no data)", fontsize=10)
            ax.set_axis_off()
            continue
        x = sub["bin_center"].to_numpy()
        ax.stackplot(
            x,
            *[sub[col].to_numpy() for col, _, _ in REGIME_BANDS],
            colors=[c for _, _, c in REGIME_BANDS],
            labels=[lbl for _, lbl, _ in REGIME_BANDS],
            edgecolor="white", linewidth=0.2,
        )
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Fraction")
        ax.set_title(grp, fontsize=10, loc="left")
        ax.grid(True, alpha=0.2, axis="x")
        ax.margins(x=0)

    axes[-1].set_xlabel("Within-pair mean abundance (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, fontsize=8.5,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Composition of the within-pair CV² distribution by abundance")
    plt.tight_layout()
    fig.subplots_adjust(bottom=max(0.10, fig.subplotpars.bottom))
    plt.savefig(output_path)
    plt.close()
    print(f"[info] wrote {output_path}", file=sys.stderr)


# ── main ───────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input", type=Path, required=True,
        help="Per-(taxid, pair) CV² TSV from plot_cv2_vs_abundance.py "
             "(taxid, pair_id, mean_abundance, cv2, + the grouping column).",
    )
    ap.add_argument(
        "--group-col", type=str, default="tool",
        help="Column grouping the curves (default: 'tool'; use 'depth' for "
             "the rarefaction series).",
    )
    ap.add_argument("--output-prefix", type=str, required=True)
    ap.add_argument(
        "--abundance-min", type=float, default=1e-6,
        help="Lowest abundance bin edge, %% (default: 1e-6).  Kraken reaches "
             "1e-6 %% and roughly half its observations lie in that decade, "
             "where the CV² = 2 share is highest — a 1e-5 floor would discard "
             "the most informative part of the range.  Observations falling "
             "outside the bin range are reported as a warning.",
    )
    ap.add_argument(
        "--abundance-max", type=float, default=10.0,
        help="Highest abundance bin edge, %% (default: 10).",
    )
    ap.add_argument(
        "--n-bins", type=int, default=24,
        help="Number of log-spaced abundance bins (default: 24).",
    )
    ap.add_argument(
        "--min-obs-per-bin", type=int, default=30,
        help="Bins with fewer observations than this are dropped (default: "
             "30).  Keeps the sparse high-abundance tail, where a handful of "
             "observations can swing a median wildly, out of the curve.",
    )
    ap.add_argument(
        "--display-floor", type=float, default=1e-4,
        help="Lower clip for the IQR ribbon on the log axis, used where Q1 "
             "is exactly 0 (default: 1e-4).  Affects display only.",
    )
    ap.add_argument(
        "--show-iqr", action="store_true",
        help="Overlay an interquartile ribbon per group on the median "
             "figure.  Off by default: with several groups the translucent "
             "bands overlap into visual mud.  The spread is in "
             "{prefix}_binned.tsv and the regimes figure regardless.",
    )
    ap.add_argument("--zero-tol", type=float, default=1e-12)
    ap.add_argument("--ceiling-tol", type=float, default=1e-9)
    ap.add_argument("--palette", type=str, default="tab10")
    args = ap.parse_args()

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    group_col = args.group_col

    df = pd.read_csv(args.input, sep="\t")
    required = {group_col, "taxid", "pair_id", "mean_abundance", "cv2"}
    missing = required - set(df.columns)
    if missing:
        print(f"[error] input missing required columns: {missing}",
              file=sys.stderr)
        sys.exit(1)
    n_raw = len(df)
    # Note: CV² == 0 rows are KEPT here (unlike the log-scatter version,
    # which silently dropped them) — they are a real regime, not an artefact.
    df = df[(df["mean_abundance"] > 0) & df["cv2"].notna()].copy()
    print(f"[info] {len(df):,} / {n_raw:,} (taxid, pair) rows usable across "
          f"{df[group_col].nunique()} {group_col} group(s)", file=sys.stderr)

    # Warn loudly about anything the bin range would silently discard — a
    # too-high --abundance-min quietly drops the densest, most informative
    # part of kraken's range.
    outside = df[(df["mean_abundance"] < args.abundance_min)
                 | (df["mean_abundance"] >= args.abundance_max)]
    if not outside.empty:
        print(f"[warn] {len(outside):,} / {len(df):,} observations "
              f"({100 * len(outside) / len(df):.1f}%) fall outside the bin "
              f"range [{args.abundance_min:g}, {args.abundance_max:g}) % and "
              "are excluded:", file=sys.stderr)
        for grp, sub in outside.groupby(group_col, sort=False):
            total = int((df[group_col] == grp).sum())
            print(f"         {grp}: {len(sub):,} of {total:,} "
                  f"({100 * len(sub) / total:.1f}%)", file=sys.stderr)

    bin_edges = np.logspace(
        np.log10(args.abundance_min), np.log10(args.abundance_max),
        args.n_bins + 1,
    )
    binned = bin_cv2(df, group_col, bin_edges, args.min_obs_per_bin,
                     args.zero_tol, args.ceiling_tol)

    binned_path = Path(f"{args.output_prefix}_binned.tsv")
    binned.to_csv(binned_path, sep="\t", index=False)
    print(f"[info] wrote {binned_path}", file=sys.stderr)

    groups = sort_groups(binned[group_col].unique().tolist())
    for grp in groups:
        sub = binned[(binned[group_col] == grp)
                     & binned["median_cv2"].notna()].sort_values("bin_center")
        if sub.empty:
            print(f"[warn] {grp}: no bin reached --min-obs-per-bin "
                  f"{args.min_obs_per_bin}", file=sys.stderr)
            continue
        first, last = sub.iloc[0], sub.iloc[-1]
        print(
            f"[info] {grp}: {len(sub)} populated bins spanning "
            f"{first['bin_center']:.2e}–{last['bin_center']:.2e}%; "
            f"median CV² {first['median_cv2']:.3f} → {last['median_cv2']:.3f}; "
            f"ceiling share {first['frac_ceiling']:.1%} → "
            f"{last['frac_ceiling']:.1%}",
            file=sys.stderr,
        )

    cmap = plt.get_cmap(args.palette)
    palette = dict(zip(groups, cmap(np.linspace(0, 1, max(len(groups), 3)))))

    plot_median(binned, group_col, groups, palette, args.display_floor,
                Path(f"{args.output_prefix}_median.svg"), args.show_iqr)
    plot_regimes(binned, group_col, groups,
                 Path(f"{args.output_prefix}_regimes.svg"))


if __name__ == "__main__":
    main()
