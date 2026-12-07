#!/usr/bin/env python
"""
Detection-failure rate per group (tool or depth) as a function of
mean-abundance threshold.

The input's grouping column is selected with ``--group-col`` (default
``tool`` for backwards compatibility; pass ``depth`` when using the data
TSV produced by plot_cv2_vs_abundance_depths.py).  Depth labels are sorted
numerically (1M < 2M < 5M < 10M < 20M < 40M), and ``--palette viridis``
gives the ordered case a shallow→deep colour ramp.

For each group in the input CV² TSV, sweeps an abundance threshold t and
reports both cumulative views:

  Above threshold (≥ t)  — "above which abundance can we trust detection?"
  Below threshold (≤ t)  — "if my expected abundance is t, what is the
                            probability that detection will be unreliable?"

At each threshold and direction, the script reports:
  - count of (species, pair) observations with CV² = 2  (one parallel
    detected the species, the other didn't),
  - total observations on that side of the threshold,
  - the fraction of those that are one-zero detection events.

Why this metric:
  CV² = 2 is the n=2 ceiling for a (species, pair) pair where one parallel
  detects and the other does not.  Fitting slopes to log10(CV²) vs
  log10(mean_abundance) is partly driven by where the ceiling band sits
  relative to the bulk cloud, which complicates Taylor's-law interpretation.
  Counting the ceiling band directly removes that ambiguity.

Input: per-(taxid, pair) TSV with columns taxid, pair_id, mean_abundance,
       cv2, tool (output of plot_cv2_vs_abundance.py).
Output: {prefix}_data.tsv (per (tool, threshold)) and {prefix}.svg
        (2 × 2 figure: counts top, fractions bottom; ≥ t on left, ≤ t on right).

Decontamination note: to compute detection-failure rates on the surviving-
taxa set without the per-sample renormalisation artefact, generate --input
by running plot_cv2_vs_abundance.py with --surviving-tables pointing at the
decontaminated TSVs (and --tables at the non-decontaminated ones).  CV² = 2
events are count-invariant under renormalisation (0 · s = 0), but their
mean_abundance shifts by log10(sₐ or s_B) per pair, which can move them
between threshold bins.  This is a small effect for typical samples but
larger for negative-heavy ones.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


_DEPTH_RE = re.compile(r"^\s*([\d\.]+)\s*([KkMmGg]?)\s*$")


def _depth_to_reads(label: str) -> float:
    """Parse depth label ('1M' → 1e6, '40M' → 4e7, '500K' → 5e5).
    Returns 0.0 if the label can't be parsed."""
    m = _DEPTH_RE.match(str(label))
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1.0, "K": 1e3, "M": 1e6, "G": 1e9}[
        m.group(2).upper()
    ]


def _smart_sort_labels(labels: list[str]) -> list[str]:
    """If every label parses as a depth (e.g. '1M', '40M'), sort numerically;
    otherwise alphabetical.  This keeps tool-mode legacy behaviour identical
    while giving depth-mode a natural shallow→deep ordering."""
    parsed = [_depth_to_reads(x) for x in labels]
    if all(p > 0 for p in parsed):
        return [lbl for _, lbl in sorted(zip(parsed, labels))]
    return sorted(labels)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input", type=Path, required=True,
        help="Per-(taxid, pair) CV² TSV (columns: taxid, pair_id, "
             "mean_abundance, cv2, and the grouping column named by "
             "--group-col).",
    )
    ap.add_argument(
        "--output-prefix", type=str, required=True,
        help="Output prefix; writes {prefix}_data.tsv and {prefix}.svg.",
    )
    ap.add_argument(
        "--group-col", type=str, default="tool",
        help="Column name to group curves by (default: 'tool' for backwards "
             "compat with plot_cv2_vs_abundance.py output).  Pass 'depth' "
             "when using the data TSV from plot_cv2_vs_abundance_depths.py.",
    )
    ap.add_argument(
        "--palette", type=str, default="tab10",
        help="Matplotlib colormap name (default: 'tab10' for the tool case).  "
             "For ordered depth groups, 'viridis' or 'plasma' read better as "
             "a shallow→deep gradient.",
    )
    ap.add_argument(
        "--threshold-min", type=float, default=1e-5,
        help="Lowest abundance threshold (%%, default: 1e-5).",
    )
    ap.add_argument(
        "--threshold-max", type=float, default=10.0,
        help="Highest abundance threshold (%%, default: 10).",
    )
    ap.add_argument(
        "--n-thresholds", type=int, default=80,
        help="Number of log-spaced threshold points (default: 80).",
    )
    ap.add_argument(
        "--cv2-ceiling-tol", type=float, default=1e-9,
        help="Tolerance for the CV² = 2 equality (default: 1e-9).",
    )
    ap.add_argument(
        "--n-bins", type=int, default=20,
        help="Number of log-spaced abundance bins for the local-rate plot "
             "(default: 20).  Bins span --threshold-min to --threshold-max.",
    )
    args = ap.parse_args()

    group_col = args.group_col

    df = pd.read_csv(args.input, sep="\t")
    required = {group_col, "mean_abundance", "cv2"}
    missing = required - set(df.columns)
    if missing:
        print(f"[error] input TSV missing required columns: {missing}",
              file=sys.stderr)
        sys.exit(1)
    df = df[(df["mean_abundance"] > 0) & df["cv2"].notna()].copy()

    thresholds = np.logspace(
        np.log10(args.threshold_min),
        np.log10(args.threshold_max),
        args.n_thresholds,
    )

    ceiling_threshold = 2.0 - args.cv2_ceiling_tol

    rows: list[dict] = []
    for grp, sub in df.groupby(group_col):
        abund = sub["mean_abundance"].to_numpy()
        is_ceiling = (sub["cv2"].to_numpy() >= ceiling_threshold)
        for t in thresholds:
            above = abund >= t
            below = abund <= t
            n_above = int(above.sum())
            n_below = int(below.sum())
            c_above = int(is_ceiling[above].sum())
            c_below = int(is_ceiling[below].sum())
            rows.append({
                group_col: grp,
                "threshold": float(t),
                "n_total_above": n_above,
                "n_cv2_eq_2_above": c_above,
                "fraction_cv2_eq_2_above":
                    c_above / n_above if n_above > 0 else float("nan"),
                "n_total_below": n_below,
                "n_cv2_eq_2_below": c_below,
                "fraction_cv2_eq_2_below":
                    c_below / n_below if n_below > 0 else float("nan"),
            })

    out_df = pd.DataFrame(rows)
    out_path = Path(f"{args.output_prefix}_data.tsv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, sep="\t", index=False)
    print(f"[info] wrote {out_path}", file=sys.stderr)

    # ── plot ───────────────────────────────────────────────────────────
    groups = _smart_sort_labels(out_df[group_col].unique().tolist())
    cmap = plt.get_cmap(args.palette)
    palette = dict(zip(groups, cmap(np.linspace(0, 1, max(len(groups), 3)))))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    (ax_ca, ax_cb), (ax_fa, ax_fb) = axes  # counts/fractions × above/below

    for grp in groups:
        sub = out_df[out_df[group_col] == grp].sort_values("threshold")
        x = sub["threshold"].to_numpy()
        c = palette[grp]
        ax_ca.plot(x, sub["n_cv2_eq_2_above"].to_numpy(), color=c, lw=2, label=grp)
        ax_cb.plot(x, sub["n_cv2_eq_2_below"].to_numpy(), color=c, lw=2, label=grp)
        ax_fa.plot(x, sub["fraction_cv2_eq_2_above"].to_numpy(), color=c, lw=2, label=grp)
        ax_fb.plot(x, sub["fraction_cv2_eq_2_below"].to_numpy(), color=c, lw=2, label=grp)

    legend_title = group_col.capitalize()
    for ax in (ax_ca, ax_cb, ax_fa, ax_fb):
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8, title=legend_title)

    for ax in (ax_ca, ax_cb):
        ax.set_yscale("log")
        ax.set_ylabel("Count of (species, pair) with CV² = 2")
    for ax in (ax_fa, ax_fb):
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction with CV² = 2")

    ax_ca.set_title("One-zero events at mean_abundance ≥ t")
    ax_cb.set_title("One-zero events at mean_abundance ≤ t")
    ax_fa.set_title("Detection-failure fraction at ≥ t\n(\"above this threshold, how trustworthy?\")")
    ax_fb.set_title("Detection-failure fraction at ≤ t\n(\"if I expect abundance t, how unreliable?\")")

    for ax in (ax_fa, ax_fb):
        ax.set_xlabel("Abundance threshold t (%)")

    fig.suptitle(
        f"Detection-failure rate vs abundance threshold (cumulative) — by {group_col}"
    )
    plt.tight_layout()
    plot_path = Path(f"{args.output_prefix}.svg")
    plt.savefig(plot_path)
    plt.close()
    print(f"[info] wrote {plot_path}", file=sys.stderr)

    # ── local binned rate ────────────────────────────────────────────────
    # Answers "if expected abundance is around p, what fraction of detections
    # are one-zero events?" — i.e. the local rate, not pooled across abundance.
    bin_edges = np.logspace(
        np.log10(args.threshold_min),
        np.log10(args.threshold_max),
        args.n_bins + 1,
    )
    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])  # geometric mean

    binned_rows: list[dict] = []
    for grp, sub in df.groupby(group_col):
        abund = sub["mean_abundance"].to_numpy()
        is_ceiling = (sub["cv2"].to_numpy() >= ceiling_threshold)
        for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            mask = (abund >= lo) & (abund < hi)
            n_obs = int(mask.sum())
            n_ceil = int(is_ceiling[mask].sum())
            if n_obs == 0:
                frac, ci_lo, ci_hi = float("nan"), float("nan"), float("nan")
            else:
                frac = n_ceil / n_obs
                ci = binomtest(n_ceil, n_obs).proportion_ci(method="wilson")
                ci_lo, ci_hi = ci.low, ci.high
            binned_rows.append({
                group_col:            grp,
                "bin_low":            float(lo),
                "bin_high":           float(hi),
                "bin_center":         float(bin_centers[i]),
                "n_obs_in_bin":       n_obs,
                "n_cv2_eq_2_in_bin":  n_ceil,
                "fraction_cv2_eq_2":  frac,
                "wilson_ci_low_95":   ci_lo,
                "wilson_ci_high_95":  ci_hi,
            })

    binned_df = pd.DataFrame(binned_rows)
    binned_path = Path(f"{args.output_prefix}_binned.tsv")
    binned_df.to_csv(binned_path, sep="\t", index=False)
    print(f"[info] wrote {binned_path}", file=sys.stderr)

    fig, ax = plt.subplots(figsize=(8, 5))
    for grp in groups:
        sub = binned_df[
            (binned_df[group_col] == grp) & (binned_df["n_obs_in_bin"] > 0)
        ].sort_values("bin_center")
        if sub.empty:
            continue
        x = sub["bin_center"].to_numpy()
        y = sub["fraction_cv2_eq_2"].to_numpy()
        lo = sub["wilson_ci_low_95"].to_numpy()
        hi = sub["wilson_ci_high_95"].to_numpy()
        ax.plot(x, y, color=palette[grp], lw=2, marker="o",
                markersize=4, label=grp)
        ax.fill_between(x, lo, hi, color=palette[grp], alpha=0.18)

    ax.set_xscale("log")
    ax.set_xlabel("Mean abundance bin (geometric centre, %)")
    ax.set_ylabel("P(CV² = 2 in bin)  ± Wilson 95% CI")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Local detection-failure rate by abundance bin ({group_col})\n"
        "(\"if I expect this abundance, P(one parallel misses)\")"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, title=legend_title)
    plt.tight_layout()
    binned_plot_path = Path(f"{args.output_prefix}_binned.svg")
    plt.savefig(binned_plot_path)
    plt.close()
    print(f"[info] wrote {binned_plot_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
