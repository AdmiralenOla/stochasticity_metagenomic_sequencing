#!/usr/bin/env python
"""
Within-pair vs non-pair stochasticity using Bray-Curtis and Jaccard distances,
plus a cumulative concordance curve over abundance thresholds.

Three figures:
  {prefix}_pair_vs_nonpair.svg — violins of within-pair vs non-pair distances
    (Bray-Curtis and Jaccard as rows; weighted UniFrac added as a third row
    when --distance-matrices is provided), faceted by tool (columns).
  {prefix}_concordance.svg — cumulative concordance curves (mean within-pair
    Jaccard similarity and Spearman ρ on log-abundance, computed using only
    species above abundance threshold t), one line per tool, log-x.
  {prefix}_summary.txt — per-tool medians, IQRs, and Mann-Whitney p-value
    for within-pair vs non-pair distances.

Companion data:
  {prefix}_distances.tsv      — every sample-pair's Bray-Curtis + Jaccard.
  {prefix}_concordance.tsv    — per-tool concordance curve points.
"""

from __future__ import annotations

import argparse
import re
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr


# ── helpers ──────────────────────────────────────────────────────────


def extract_tool_from_filename(path: Path) -> str:
    stem = path.stem
    for rank in ("species", "genus", "family", "order", "class", "phylum", "domain"):
        idx = stem.find(f"_{rank}")
        if idx != -1:
            return stem[:idx]
    return stem


def read_abundance_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    df = df[df["taxid"] != "-1"]
    df = df.set_index("taxid")
    df = df.drop(columns=["scientific_name", "rank"], errors="ignore")
    return df.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def extract_sample_key(s: str) -> str:
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def parse_pair_of(
    metadata_path: Path, sample_ids: list[str]
) -> dict[str, str]:
    """Return ``{sample_id: pair_id}`` for non-control samples present in
    ``sample_ids``.  Tries direct match against metadata ``id`` first, then
    falls back to stripping the digit prefix (``48-SEA-13`` → ``SEA-13``).
    """
    meta = pd.read_csv(metadata_path, sep="\t")
    sample_set = set(sample_ids)
    key_to_sample = {extract_sample_key(s): s for s in sample_ids}

    pair_of: dict[str, str] = {}
    for _, row in meta.iterrows():
        pid = row.get("Pair")
        mid = row.get("id")
        if pd.isna(pid) or pd.isna(mid):
            continue
        pid = str(pid)
        if pid.startswith("Control"):
            continue
        mid = str(mid)
        if mid in sample_set:
            pair_of[mid] = pid
        elif mid in key_to_sample:
            pair_of[key_to_sample[mid]] = pid
    return pair_of


# ── distance metrics ────────────────────────────────────────────────


def bray_curtis(u: np.ndarray, v: np.ndarray) -> float:
    s = u.sum() + v.sum()
    if s == 0:
        return np.nan
    return float(np.abs(u - v).sum() / s)


def jaccard_distance(u: np.ndarray, v: np.ndarray, threshold: float = 0.0) -> float:
    a = u > threshold
    b = v > threshold
    union = (a | b).sum()
    if union == 0:
        return np.nan
    inter = (a & b).sum()
    return float(1.0 - inter / union)


def compute_pairwise_distances(
    abund: pd.DataFrame, pair_of: dict[str, str]
) -> pd.DataFrame:
    """All-pairs Bray-Curtis and Jaccard distances, labelled within/non-pair."""
    samples = [s for s in abund.columns if s in pair_of]
    arr = abund[samples].to_numpy()
    rows = []
    for i, j in combinations(range(len(samples)), 2):
        a, b = samples[i], samples[j]
        kind = "Within-pair" if pair_of[a] == pair_of[b] else "Non-pair"
        rows.append({
            "sample_a": a,
            "sample_b": b,
            "kind": kind,
            "bray_curtis": bray_curtis(arr[:, i], arr[:, j]),
            "jaccard": jaccard_distance(arr[:, i], arr[:, j]),
        })
    return pd.DataFrame(rows)


def add_unifrac_from_matrix(
    dists: pd.DataFrame, dm: pd.DataFrame,
) -> pd.DataFrame:
    """Add a ``weighted_unifrac`` column by looking up sample_a/sample_b in a
    square distance-matrix DataFrame.  Missing lookups → NaN."""
    idx = set(dm.index)
    cols = set(dm.columns)
    def lookup(row):
        a, b = row["sample_a"], row["sample_b"]
        if a in idx and b in cols:
            return float(dm.loc[a, b])
        return np.nan
    dists = dists.copy()
    dists["weighted_unifrac"] = dists.apply(lookup, axis=1)
    return dists


def compute_concordance_curves(
    abund: pd.DataFrame, pair_of: dict[str, str], thresholds: np.ndarray,
) -> pd.DataFrame:
    """Mean within-pair Jaccard similarity and Spearman ρ on log-abundance,
    computed using only species above each threshold (in either parallel).

    Thresholds below the tool's smallest detected non-zero abundance are
    skipped: in that regime the "above threshold" species set is identical
    to "any species detected at all," so the curve is artificially flat and
    plotting it down to ``--threshold-min`` extends the plateau below the
    tool's actual detection floor.
    """
    pairs: dict[str, list[str]] = {}
    for s, p in pair_of.items():
        if s in abund.columns:
            pairs.setdefault(p, []).append(s)
    valid = [(p, ss) for p, ss in pairs.items() if len(ss) == 2]
    if not valid:
        return pd.DataFrame(columns=["threshold", "mean_jaccard_similarity",
                                     "mean_spearman", "n_pairs"])

    # Per-tool detection floor: smallest non-zero abundance present in any
    # of the paired samples used in this run.  Below this, every species
    # passes any threshold, so all thresholds give the same flat answer.
    relevant_samples = [s for _, ss in valid for s in ss]
    sub_vals = abund[relevant_samples].to_numpy()
    nonzero = sub_vals[sub_vals > 0]
    min_nonzero = float(nonzero.min()) if nonzero.size else 0.0

    rows = []
    for t in thresholds:
        if t < min_nonzero:
            continue  # below the tool's detection floor — artificially flat
        jac_vals: list[float] = []
        spear_vals: list[float] = []
        for _, (a, b) in valid:
            u = abund[a].to_numpy()
            v = abund[b].to_numpy()
            ap = u > t
            bp = v > t
            union_mask = ap | bp
            n_union = int(union_mask.sum())
            if n_union == 0:
                continue
            n_inter = int((ap & bp).sum())
            jac_vals.append(n_inter / n_union)
            if n_union >= 3:
                rho, _ = spearmanr(
                    np.log(u[union_mask] + 1e-12),
                    np.log(v[union_mask] + 1e-12),
                )
                if not np.isnan(rho):
                    spear_vals.append(float(rho))
        rows.append({
            "threshold": float(t),
            "mean_jaccard_similarity": float(np.mean(jac_vals)) if jac_vals else np.nan,
            "mean_spearman": float(np.mean(spear_vals)) if spear_vals else np.nan,
            "n_pairs": len(jac_vals),
        })
    return pd.DataFrame(rows)


# ── plotting ────────────────────────────────────────────────────────


METRIC_LABELS = {
    "bray_curtis":      "Bray-Curtis",
    "jaccard":          "Jaccard",
    "weighted_unifrac": "Weighted UniFrac",
}


def plot_pair_vs_nonpair(distances: pd.DataFrame, output_path: Path) -> None:
    metric_cols = [c for c in METRIC_LABELS if c in distances.columns]
    df_long = distances.melt(
        id_vars=["tool", "kind"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="distance",
    ).dropna(subset=["distance"])
    df_long["metric"] = df_long["metric"].map(METRIC_LABELS)

    row_order = [METRIC_LABELS[c] for c in metric_cols]
    g = sns.catplot(
        data=df_long,
        x="kind", y="distance",
        col="tool", row="metric",
        kind="violin",
        order=["Within-pair", "Non-pair"],
        row_order=row_order,
        sharey="row",
        height=3.5, aspect=1.0,
        cut=0,
        inner="quartile",
        palette={"Within-pair": "#4c72b0", "Non-pair": "#dd8452"},
    )
    g.set_titles("{row_name} | {col_name}")
    g.set_axis_labels("", "Distance")

    # Per-facet AUROC annotation.  AUROC = P(within < non); 0.5 = distributions
    # indistinguishable, 1.0 = perfect separation.
    auroc_map: dict[tuple[str, str], float] = {}
    for tool in distances["tool"].unique():
        tdf = distances[distances["tool"] == tool]
        for metric in metric_cols:
            within = tdf[tdf["kind"] == "Within-pair"][metric].dropna().to_numpy()
            non = tdf[tdf["kind"] == "Non-pair"][metric].dropna().to_numpy()
            if len(within) == 0 or len(non) == 0:
                continue
            try:
                U, _ = mannwhitneyu(within, non, alternative="less")
                auroc_map[(METRIC_LABELS[metric], tool)] = (
                    1 - U / (len(within) * len(non))
                )
            except Exception:
                continue
    for facet_key, ax in g.axes_dict.items():
        auroc = auroc_map.get(facet_key)
        if auroc is None:
            continue
        ax.text(
            0.98, 0.98, f"AUROC = {auroc:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      alpha=0.85, edgecolor="lightgray"),
        )

    plt.savefig(output_path)
    plt.close()
    print(f"[info] wrote {output_path}", file=sys.stderr)


def plot_concordance(curves: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    tools = sorted(curves["tool"].unique())
    palette = dict(zip(tools, plt.cm.tab10(np.linspace(0, 1, max(len(tools), 3)))))

    panels = [
        (axes[0], "mean_jaccard_similarity", "Mean within-pair Jaccard similarity"),
        (axes[1], "mean_spearman", "Mean within-pair Spearman ρ (log-abundance)"),
    ]
    for ax, metric, ylabel in panels:
        for tool in tools:
            sub = curves[curves["tool"] == tool].sort_values("threshold")
            ax.plot(sub["threshold"], sub[metric], label=tool,
                    linewidth=2, color=palette[tool])
        ax.set_xscale("log")
        ax.set_xlabel("Abundance threshold (%) — taxa above this in either parallel")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Cumulative concordance: within-pair similarity vs abundance threshold")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[info] wrote {output_path}", file=sys.stderr)


# ── summary ─────────────────────────────────────────────────────────


def write_summary(distances: pd.DataFrame, output_path: Path) -> None:
    lines = ["# Within-pair vs non-pair distance summary\n",
             "# AUROC = P(within-pair distance < non-pair distance); "
             "0.5 = distributions indistinguishable, 1.0 = perfect separation.\n",
             "# kind\tmetric\ttool\tn\tmedian\tIQR\tMann-Whitney U\t"
             "Mann-Whitney p (within vs non-pair)\tRank-biserial effect size\t"
             "AUROC\n"]
    metrics = [c for c in METRIC_LABELS if c in distances.columns]
    for tool in sorted(distances["tool"].unique()):
        for metric in metrics:
            tdf = distances[distances["tool"] == tool]
            within = tdf[tdf["kind"] == "Within-pair"][metric].dropna().to_numpy()
            non = tdf[tdf["kind"] == "Non-pair"][metric].dropna().to_numpy()
            U = np.nan
            p = np.nan
            effect_size = np.nan
            auroc = np.nan
            try:
                U, p = mannwhitneyu(within, non, alternative="less")
                denom = len(within) * len(non)
                effect_size = 1 - 2 * U / denom
                # scipy returns U1 = #pairs with within > non (ties count 0.5),
                # so U2 = denom - U1 counts within < non, and
                # AUROC = P(within < non) = U2 / denom = 1 - U1 / denom.
                auroc = 1 - U / denom
            except Exception:
                pass
            for kind, vals in (("Within-pair", within), ("Non-pair", non)):
                if len(vals) == 0:
                    lines.append(
                        f"{kind}\t{metric}\t{tool}\t0\tNA\tNA\tNA\t{p:.3g}\tNA\tNA\n"
                    )
                    continue
                med = np.median(vals)
                iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
                lines.append(
                    f"{kind}\t{metric}\t{tool}\t{len(vals)}\t{med:.4f}\t{iqr:.4f}\t"
                    f"{U:.4f}\t{p:.3g}\t{effect_size:.4f}\t{auroc:.4f}\n"
                )
    output_path.write_text("".join(lines))
    print(f"[info] wrote {output_path}", file=sys.stderr)


# ── CLI ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="One or more {tool}_{rank}.tsv abundance tables.",
    )
    ap.add_argument(
        "--distance-matrices", type=Path, nargs="+", default=None,
        help="Optional: pre-computed square distance-matrix TSVs (e.g. "
             "weighted UniFrac from get_biom_distances.py) aligned 1:1 with "
             "--tables.  When set, these distances are included as an extra "
             "row in the violin plots and in the summary, alongside "
             "Bray-Curtis and Jaccard.  The concordance-curve plots are "
             "unaffected.",
    )
    ap.add_argument(
        "--metadata", type=Path, required=True,
        help="Metadata TSV with 'id' and 'Pair' columns.",
    )
    ap.add_argument(
        "--output-prefix", type=str, required=True,
        help="Output prefix, e.g. RESULTS/CONCORDANCE/species (no extension).",
    )
    ap.add_argument("--threshold-min", type=float, default=1e-5,
                    help="Lowest abundance threshold for the concordance curve (percentage - default: 1e-5).")
    ap.add_argument("--threshold-max", type=float, default=10.0,
                    help="Highest abundance threshold (percentage - default: 10).")
    ap.add_argument("--n-thresholds", type=int, default=60,
                    help="Number of log-spaced threshold points (default: 60).")
    args = ap.parse_args()

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    thresholds = np.logspace(
        np.log10(args.threshold_min),
        np.log10(args.threshold_max),
        args.n_thresholds,
    )

    if args.distance_matrices is not None:
        if len(args.distance_matrices) != len(args.tables):
            print(
                f"[error] --distance-matrices has {len(args.distance_matrices)} "
                f"entries but --tables has {len(args.tables)}; they must be "
                "aligned 1:1", file=sys.stderr,
            )
            sys.exit(1)
        dm_paths: list[Path | None] = list(args.distance_matrices)
    else:
        dm_paths = [None] * len(args.tables)

    all_distances: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []

    for path, dm_path in zip(args.tables, dm_paths):
        tool = extract_tool_from_filename(path)
        abund = read_abundance_table(path)
        pair_of = parse_pair_of(args.metadata, abund.columns.tolist())
        if not pair_of:
            print(f"[warn] {path.name}: no samples matched metadata; skipping",
                  file=sys.stderr)
            continue

        dists = compute_pairwise_distances(abund, pair_of)
        if dm_path is not None:
            dm_df = pd.read_csv(dm_path, sep="\t", index_col=0)
            dists = add_unifrac_from_matrix(dists, dm_df)
            n_uf = dists["weighted_unifrac"].notna().sum()
            print(f"[info] {tool}: attached weighted-UniFrac for "
                  f"{n_uf}/{len(dists)} sample-pairs from {dm_path.name}",
                  file=sys.stderr)
        dists["tool"] = tool
        all_distances.append(dists)

        curves = compute_concordance_curves(abund, pair_of, thresholds)
        curves["tool"] = tool
        all_curves.append(curves)

        n_w = (dists["kind"] == "Within-pair").sum()
        n_n = (dists["kind"] == "Non-pair").sum()
        print(f"[info] {tool}: {n_w} within-pair, {n_n} non-pair distances",
              file=sys.stderr)

    if not all_distances:
        print("[error] no tool yielded data", file=sys.stderr)
        sys.exit(1)

    distances = pd.concat(all_distances, ignore_index=True)
    curves = pd.concat(all_curves, ignore_index=True)

    distances.to_csv(Path(f"{args.output_prefix}_distances.tsv"), sep="\t", index=False)
    curves.to_csv(Path(f"{args.output_prefix}_concordance.tsv"), sep="\t", index=False)
    print(f"[info] wrote {args.output_prefix}_distances.tsv", file=sys.stderr)
    print(f"[info] wrote {args.output_prefix}_concordance.tsv", file=sys.stderr)

    plot_pair_vs_nonpair(distances, Path(f"{args.output_prefix}_pair_vs_nonpair.svg"))
    plot_concordance(curves, Path(f"{args.output_prefix}_concordance.svg"))
    write_summary(distances, Path(f"{args.output_prefix}_summary.txt"))


if __name__ == "__main__":
    main()
