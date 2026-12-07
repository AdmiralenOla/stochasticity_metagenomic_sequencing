#!/usr/bin/env python
"""
Correlate per-pair within-pair distance with per-pair input DNA level.

For each tool and each metric (Bray-Curtis from --tables, weighted UniFrac
from --distance-matrices), computes one within-pair distance per pair, joins
the per-pair aggregate of the two members' log-DNA yield, and reports
Spearman and Pearson correlations with p-values.  Outputs a scatter figure
(one panel per tool × metric) with the OLS regression line and correlation
annotations.

Excludes SEA-76 (unpaired — pair failed sequencing) and any pair labelled
"Control*".
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, permutation_test, spearmanr


DEFAULT_METADATA = Path(
    "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
    "RESULTS/CLASSIFICATION/2025-10-20_METADATA_COPY.tsv"
)
EXCLUDE_SAMPLES = {"92-SEA-76", "SEA-76"}


# ── helpers (duplicated from sibling scripts per codebase convention) ──


def extract_tool_from_filename(path: Path) -> str:
    """``kraken_species.tsv`` → ``kraken``; also strips ``_DISTS`` suffix."""
    stem = path.stem
    if stem.endswith("_DISTS"):
        stem = stem[: -len("_DISTS")]
    for rank in ("species", "genus", "family", "order", "class", "phylum", "domain"):
        idx = stem.find(f"_{rank}")
        if idx != -1:
            return stem[:idx]
    return stem


def extract_sample_key(s: str) -> str:
    """``48-SEA-13`` → ``SEA-13``; passthrough otherwise."""
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def read_abundance_table(path: Path) -> pd.DataFrame:
    """Taxa-by-samples DataFrame with stringified taxid index."""
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    df = df[df["taxid"] != "-1"]
    df = df.set_index("taxid")
    df = df.drop(columns=["scientific_name", "rank"], errors="ignore")
    return df.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def bray_curtis(u: np.ndarray, v: np.ndarray) -> float:
    s = u.sum() + v.sum()
    if s == 0:
        return float("nan")
    return float(np.abs(u - v).sum() / s)


def parse_pairs(
    metadata_path: Path, dna_column: str,
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Return ``({pair_id: [sample_id, ...]}, {sample_id: dna_value})``.

    Drops Control* pairs and samples in EXCLUDE_SAMPLES.  Sample IDs in the
    returned dicts are the metadata ``id`` values verbatim (prefixed form,
    e.g. ``48-SEA-13``).
    """
    meta = pd.read_csv(metadata_path, sep="\t")
    for col in ("id", "Pair", dna_column):
        if col not in meta.columns:
            raise ValueError(f"metadata missing required column '{col}'")

    pairs: dict[str, list[str]] = {}
    dna: dict[str, float] = {}
    for _, row in meta.iterrows():
        sid = str(row["id"])
        pid = row["Pair"]
        if pd.isna(pid) or pd.isna(sid):
            continue
        if sid in EXCLUDE_SAMPLES:
            continue
        pid = str(pid)
        if pid.startswith("Control"):
            continue
        dna_val = row[dna_column]
        if pd.isna(dna_val):
            continue
        pairs.setdefault(pid, []).append(sid)
        dna[sid] = float(dna_val)
    return pairs, dna


def spearman_permutation_p(
    x: np.ndarray, y: np.ndarray, n_resamples: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-sided Spearman ρ with a permutation-test p-value.

    Shuffles the pairing between x and y (``permutation_type='pairings'``) —
    the correct null for correlation testing.  With ``n_resamples = R``, the
    smallest reachable p is 1/(R+1).
    """
    def stat(a: np.ndarray, b: np.ndarray) -> float:
        return spearmanr(a, b).correlation
    res = permutation_test(
        (x, y), stat,
        permutation_type="pairings",
        n_resamples=n_resamples,
        alternative="two-sided",
        random_state=rng,
    )
    return float(res.statistic), float(res.pvalue)


def aggregate_dna(a: float, b: float, mode: str) -> float:
    if mode == "mean":
        return (a + b) / 2.0
    if mode == "min":
        return min(a, b)
    if mode == "max":
        return max(a, b)
    if mode == "absdiff":
        return abs(a - b)
    raise ValueError(f"unknown --dna-agg mode {mode!r}")


def find_column(cols: list[str], sid: str) -> str | None:
    """Direct match first, then stripped-key fallback."""
    if sid in cols:
        return sid
    key = extract_sample_key(sid)
    for c in cols:
        if c == key or extract_sample_key(c) == key:
            return c
    return None


# ── per-pair distance computation ──────────────────────────────────


def per_pair_bray_curtis(
    abund: pd.DataFrame, pairs: dict[str, list[str]],
) -> dict[str, float]:
    """Return ``{pair_id: bray_curtis_distance}`` for pairs with both members
    present as columns in ``abund``."""
    out: dict[str, float] = {}
    cols = abund.columns.tolist()
    for pid, members in pairs.items():
        if len(members) != 2:
            continue
        ca = find_column(cols, members[0])
        cb = find_column(cols, members[1])
        if ca is None or cb is None:
            continue
        out[pid] = bray_curtis(abund[ca].to_numpy(), abund[cb].to_numpy())
    return out


def per_pair_from_distance_matrix(
    dm: pd.DataFrame, pairs: dict[str, list[str]],
) -> dict[str, float]:
    """Return ``{pair_id: distance}`` looked up in a symmetric distance TSV."""
    out: dict[str, float] = {}
    labels = dm.index.tolist()
    for pid, members in pairs.items():
        if len(members) != 2:
            continue
        la = find_column(labels, members[0])
        lb = find_column(labels, members[1])
        if la is None or lb is None:
            continue
        out[pid] = float(dm.loc[la, lb])
    return out


# ── main ───────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ap.add_argument(
        "--tables", type=Path, nargs="+", default=[],
        help="Unified abundance TSVs, one per tool, for on-the-fly Bray-Curtis.",
    )
    ap.add_argument(
        "--distance-matrices", type=Path, nargs="+", default=[],
        help="Pre-computed square distance TSVs (e.g. weighted-UniFrac).",
    )
    ap.add_argument(
        "--dna-column", type=str, default="DNA_yield_log",
        choices=("DNA_yield", "DNA_yield_log"),
    )
    ap.add_argument(
        "--dna-agg", type=str, default="mean",
        choices=("mean", "min", "max", "absdiff"),
    )
    ap.add_argument("--output-prefix", type=Path, required=True)
    ap.add_argument(
        "--n-permutations", type=int, default=9999,
        help="Resamples for the Spearman permutation-test p-value "
             "(default: 9999).  Smallest reachable p = 1/(N+1).",
    )
    ap.add_argument(
        "--seed", type=int, default=0,
        help="RNG seed for the permutation test (default: 0).",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    if not args.tables and not args.distance_matrices:
        print("[error] supply at least one of --tables / --distance-matrices",
              file=sys.stderr)
        sys.exit(1)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    pairs, dna = parse_pairs(args.metadata, args.dna_column)
    n_valid = sum(1 for m in pairs.values() if len(m) == 2)
    print(f"[info] metadata: {len(pairs)} pairs, {n_valid} with 2 members "
          f"and DNA values (col={args.dna_column})", file=sys.stderr)

    rows: list[dict] = []

    def collect(tool: str, metric: str, per_pair: dict[str, float]) -> None:
        for pid, dist in per_pair.items():
            members = pairs[pid]
            a, b = members[0], members[1]
            if a not in dna or b not in dna:
                continue
            rows.append({
                "tool":           tool,
                "metric":         metric,
                "pair_id":        pid,
                "id_a":           a,
                "id_b":           b,
                "dna_a":          dna[a],
                "dna_b":          dna[b],
                "dna_agg_value":  aggregate_dna(dna[a], dna[b], args.dna_agg),
                "distance":       dist,
            })

    for path in args.tables:
        tool = extract_tool_from_filename(path)
        abund = read_abundance_table(path)
        d = per_pair_bray_curtis(abund, pairs)
        collect(tool, "bray_curtis", d)
        print(f"[info] {tool} bray_curtis: {len(d)} pairs from {path.name}",
              file=sys.stderr)

    for path in args.distance_matrices:
        tool = extract_tool_from_filename(path)
        dm = pd.read_csv(path, sep="\t", index_col=0)
        d = per_pair_from_distance_matrix(dm, pairs)
        collect(tool, "weighted_unifrac", d)
        print(f"[info] {tool} weighted_unifrac: {len(d)} pairs from {path.name}",
              file=sys.stderr)

    if not rows:
        print("[error] no (tool, metric) produced data", file=sys.stderr)
        sys.exit(1)

    data = pd.DataFrame(rows)
    data_path = args.output_prefix.with_name(args.output_prefix.name + "_data.tsv")
    data.to_csv(data_path, sep="\t", index=False)
    print(f"[info] wrote {data_path}", file=sys.stderr)

    # ── per-(tool, metric) stats ────────────────────────────────────
    stat_rows: list[dict] = []
    for (tool, metric), sub in data.groupby(["tool", "metric"], sort=False):
        x = sub["dna_agg_value"].to_numpy(dtype=float)
        y = sub["distance"].to_numpy(dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        n = len(x)
        if n < 3:
            print(f"[warn] {tool}/{metric}: n={n} < 3; skipping stats",
                  file=sys.stderr)
            continue
        sr_r, sr_p = spearman_permutation_p(
            x, y, n_resamples=args.n_permutations, rng=rng,
        )
        pr = pearsonr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        stat_rows.append({
            "tool":                tool,
            "metric":              metric,
            "n_pairs":             n,
            "spearman_r":          sr_r,
            "spearman_p_perm":     sr_p,
            "spearman_n_perm":     int(args.n_permutations),
            "pearson_r":           float(pr.statistic),
            "pearson_p":           float(pr.pvalue),
            "ols_slope":           float(slope),
            "ols_intercept":       float(intercept),
        })

    stats_df = pd.DataFrame(stat_rows)
    stats_path = args.output_prefix.with_name(
        args.output_prefix.name + "_stats.tsv"
    )
    stats_df.to_csv(stats_path, sep="\t", index=False)
    print(f"[info] wrote {stats_path}", file=sys.stderr)

    # ── figure: grid of scatter panels ──────────────────────────────
    tools = sorted(data["tool"].unique())
    metrics = [m for m in ("bray_curtis", "weighted_unifrac")
               if m in data["metric"].unique()]
    n_rows, n_cols = len(metrics), len(tools)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.4 * n_cols, 3.2 * n_rows),
        squeeze=False, sharex=True,
    )

    x_label = f"Per-pair {args.dna_agg}({args.dna_column})"
    for i, metric in enumerate(metrics):
        # share Y within a metric row
        row_max = data.loc[data["metric"] == metric, "distance"].max()
        row_min = data.loc[data["metric"] == metric, "distance"].min()
        pad = 0.05 * (row_max - row_min or 1.0)
        for j, tool in enumerate(tools):
            ax = axes[i][j]
            sub = data[(data["tool"] == tool) & (data["metric"] == metric)]
            if sub.empty:
                ax.set_title(f"{tool}/{metric}\n(no data)")
                ax.set_axis_off()
                continue
            x = sub["dna_agg_value"].to_numpy(dtype=float)
            y = sub["distance"].to_numpy(dtype=float)
            ax.scatter(x, y, s=25, color="steelblue", edgecolor="white",
                       linewidth=0.5, zorder=3)

            stat_row = stats_df[
                (stats_df["tool"] == tool) & (stats_df["metric"] == metric)
            ]
            if not stat_row.empty:
                sl = float(stat_row["ols_slope"].iloc[0])
                it = float(stat_row["ols_intercept"].iloc[0])
                xs = np.array([x.min(), x.max()])
                ax.plot(xs, sl * xs + it, color="black", linewidth=1.2,
                        linestyle="--", zorder=2)
                sr_r = float(stat_row["spearman_r"].iloc[0])
                sr_p = float(stat_row["spearman_p_perm"].iloc[0])
                ax.text(
                    0.03, 0.97,
                    f"ρ = {sr_r:+.2f}\np = {sr_p:.2g} (perm)\n"
                    f"n = {int(stat_row['n_pairs'].iloc[0])}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              alpha=0.85, edgecolor="lightgray"),
                )
            ax.set_ylim(row_min - pad, row_max + pad)
            ax.grid(True, alpha=0.2)
            if i == 0:
                ax.set_title(tool, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{metric}\ndistance", fontsize=9)
            if i == n_rows - 1:
                ax.set_xlabel(x_label, fontsize=9)

    fig.suptitle(
        f"Within-pair distance vs input DNA "
        f"(agg = {args.dna_agg}({args.dna_column}))"
    )
    plt.tight_layout()
    fig_path = args.output_prefix.with_suffix(".svg")
    plt.savefig(fig_path)
    plt.close()
    print(f"[info] wrote {fig_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
