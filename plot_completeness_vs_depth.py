#!/usr/bin/env python
"""
Detection-miss rate (P(any parallel misses)) vs *truth* mean abundance, at
each sequencing depth.

Complements plot_detection_failure_rate.py.  Whereas that script counts
CV² = 2 events (one-zero: one parallel detects, one doesn't), here we
additionally count both-zero events (both parallels miss a species truth
says should be there).  The x-axis is truth's mean abundance per pair, not
the rarefied depth's — a species missed at a rarefied depth has no
abundance at that depth to bin on.

Metrics (per depth, per truth-abundance bin):

  P(one miss)   = frac of truth-positive (taxid, pair) with exactly 1 zero
  P(both miss)  = frac with 2 zeros
  P(any miss)   = P(one miss) + P(both miss)     (the headline number)

Truth definition (both configurable via CLI, defaults match the recommended
answers): the reference is the non-rarefied full Kraken TSV; a (taxid,
pair) counts as truth-positive iff BOTH of the pair's parallels have
truth abundance > ``--truth-min-abundance`` (default 0).

Inputs
------
--truth-tsv        the "truth" abundance TSV (default UNIFIED_TSV/kraken_species.tsv).
--tables           one or more per-depth abundance TSVs.
--depths           depth labels aligned 1:1 with --tables (else inferred from
                   parent-dir name).
--metadata         metadata TSV with 'id' and 'Pair' columns for pair parsing.

Outputs
-------
{prefix}_data.tsv         per (depth, pair_id, taxid): truth_mean, n_zeros
{prefix}_binned.tsv       per (depth, bin): counts + Wilson-CI proportions
{prefix}.svg              three-panel figure (P(one), P(both), P(any) miss)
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


def depth_to_reads(label: str) -> float:
    m = _DEPTH_RE.match(str(label))
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1.0, "K": 1e3, "M": 1e6, "G": 1e9}[
        m.group(2).upper()
    ]


def smart_sort_depths(labels: list[str]) -> list[str]:
    parsed = [depth_to_reads(x) for x in labels]
    if all(p > 0 for p in parsed):
        return [lbl for _, lbl in sorted(zip(parsed, labels))]
    return sorted(labels)


def read_abundance_table(path: Path) -> pd.DataFrame:
    """Taxa-by-samples numeric DataFrame; drops UNCLASSIFIED (taxid = -1)."""
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    df = df[df["taxid"] != "-1"]
    df = df.set_index("taxid")
    df = df.drop(columns=["scientific_name", "rank"], errors="ignore")
    return df.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def extract_sample_key(s: str) -> str:
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def parse_pair_of(metadata_path: Path, sample_ids: list[str]) -> dict[str, str]:
    """{sample_id: pair_id} for non-control samples present in ``sample_ids``.
    Tries direct id match against metadata first, then stripped key fallback."""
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


def pair_members(pair_of: dict[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sid, pid in pair_of.items():
        out.setdefault(pid, []).append(sid)
    return out


def infer_depth_from_path(path: Path) -> str:
    return path.parent.name


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return float(ci.low), float(ci.high)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--truth-tsv", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/kraken_species.tsv"
        ),
        help="Reference abundance TSV (default: full non-rarefied Kraken).",
    )
    ap.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="Per-depth abundance TSVs (Kraken).",
    )
    ap.add_argument(
        "--depths", type=str, nargs="+", default=None,
        help="Depth labels aligned 1:1 with --tables.  When omitted, inferred "
             "from each table's parent-directory name.",
    )
    ap.add_argument(
        "--metadata", type=Path, required=True,
        help="Metadata TSV with 'id' and 'Pair' columns.",
    )
    ap.add_argument(
        "--output-prefix", type=str, required=True,
        help="Output prefix.  Writes {prefix}_data.tsv, {prefix}_binned.tsv, "
             "and {prefix}.svg.",
    )
    ap.add_argument(
        "--truth-min-abundance", type=float, default=0.0,
        help="Minimum truth abundance in EACH parallel for a (taxid, pair) "
             "to be a truth positive (default: 0.0, i.e. strictly > 0).",
    )
    ap.add_argument(
        "--threshold-min", type=float, default=1e-5,
        help="Lowest truth-abundance bin edge, %% (default: 1e-5).",
    )
    ap.add_argument(
        "--threshold-max", type=float, default=10.0,
        help="Highest truth-abundance bin edge, %% (default: 10).",
    )
    ap.add_argument(
        "--n-bins", type=int, default=20,
        help="Number of log-spaced bins (default: 20).",
    )
    ap.add_argument(
        "--palette", type=str, default="viridis",
        help="Matplotlib colormap for depth curves (default: viridis).",
    )
    args = ap.parse_args()

    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # ── resolve depth labels ────────────────────────────────────────
    if args.depths is not None:
        if len(args.depths) != len(args.tables):
            print(f"[error] --depths has {len(args.depths)} entries but "
                  f"--tables has {len(args.tables)}; must be 1:1",
                  file=sys.stderr)
            sys.exit(1)
        depths = list(args.depths)
    else:
        depths = [infer_depth_from_path(p) for p in args.tables]

    # ── load truth ──────────────────────────────────────────────────
    truth = read_abundance_table(args.truth_tsv)
    pair_of_truth = parse_pair_of(args.metadata, truth.columns.tolist())
    members_truth = pair_members(pair_of_truth)
    valid_truth_pairs = {pid: ss for pid, ss in members_truth.items()
                         if len(ss) == 2}
    print(f"[info] truth: {truth.shape[0]:,} taxa × "
          f"{truth.shape[1]} samples; {len(valid_truth_pairs)} complete pairs",
          file=sys.stderr)

    # For each pair, the set of taxa that are truth-positive plus the truth
    # mean abundance per taxon (used as the x-axis).
    truth_positive: dict[str, dict[str, float]] = {}
    for pid, (a, b) in valid_truth_pairs.items():
        u = truth[a].to_numpy()
        v = truth[b].to_numpy()
        mask = (u > args.truth_min_abundance) & (v > args.truth_min_abundance)
        if not mask.any():
            continue
        taxids = truth.index.to_numpy()[mask]
        means = ((u + v) / 2.0)[mask]
        truth_positive[pid] = dict(zip(taxids.tolist(), means.tolist()))
    n_tp = sum(len(d) for d in truth_positive.values())
    print(f"[info] truth-positive (taxid, pair) combos: {n_tp:,} "
          f"across {len(truth_positive)} pairs "
          f"(truth-min-abundance > {args.truth_min_abundance})", file=sys.stderr)

    # ── loop over depths, count zeros per truth-positive (pair, taxid) ──
    rows: list[dict] = []
    for path, depth in zip(args.tables, depths):
        abund = read_abundance_table(path)
        pair_of_d = parse_pair_of(args.metadata, abund.columns.tolist())
        members_d = pair_members(pair_of_d)
        valid_d = {pid: ss for pid, ss in members_d.items() if len(ss) == 2}

        n_pairs_used = 0
        n_obs = 0
        for pid, tp in truth_positive.items():
            if pid not in valid_d:
                continue  # pair not fully present at this depth (e.g. 40M)
            a, b = valid_d[pid]
            if a not in abund.columns or b not in abund.columns:
                continue
            n_pairs_used += 1
            col_a = abund[a]
            col_b = abund[b]
            for tid, truth_mean in tp.items():
                va = float(col_a.get(tid, 0.0))
                vb = float(col_b.get(tid, 0.0))
                zeros = int(va == 0.0) + int(vb == 0.0)
                rows.append({
                    "depth":                depth,
                    "pair_id":              pid,
                    "taxid":                tid,
                    "truth_mean_abundance": truth_mean,
                    "va":                   va,
                    "vb":                   vb,
                    "n_zeros":              zeros,
                })
                n_obs += 1
        print(f"[info] {depth}: {n_pairs_used} pairs, {n_obs:,} truth-positive "
              f"(taxid, pair) observations", file=sys.stderr)

    if not rows:
        print("[error] no observations produced", file=sys.stderr)
        sys.exit(1)

    data = pd.DataFrame(rows)
    data_path = out_prefix.with_name(out_prefix.name + "_data.tsv")
    data.to_csv(data_path, sep="\t", index=False)
    print(f"[info] wrote {data_path}", file=sys.stderr)

    # ── bin by truth mean abundance, per depth ──────────────────────
    bin_edges = np.logspace(
        np.log10(args.threshold_min),
        np.log10(args.threshold_max),
        args.n_bins + 1,
    )
    bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

    binned_rows: list[dict] = []
    for depth, sub in data.groupby("depth", sort=False):
        x = sub["truth_mean_abundance"].to_numpy(dtype=float)
        z = sub["n_zeros"].to_numpy(dtype=int)
        for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            mask = (x >= lo) & (x < hi)
            n = int(mask.sum())
            k_one = int(((z == 1) & mask).sum())
            k_both = int(((z == 2) & mask).sum())
            k_any = k_one + k_both
            p_one, ci_one_lo, ci_one_hi = (
                (k_one / n, *wilson_ci(k_one, n)) if n else (np.nan, np.nan, np.nan)
            )
            p_both, ci_both_lo, ci_both_hi = (
                (k_both / n, *wilson_ci(k_both, n)) if n else (np.nan, np.nan, np.nan)
            )
            p_any, ci_any_lo, ci_any_hi = (
                (k_any / n, *wilson_ci(k_any, n)) if n else (np.nan, np.nan, np.nan)
            )
            binned_rows.append({
                "depth":       depth,
                "bin_low":     float(lo),
                "bin_high":    float(hi),
                "bin_center":  float(bin_centers[i]),
                "n_obs":       n,
                "k_one_miss":  k_one,
                "k_both_miss": k_both,
                "k_any_miss":  k_any,
                "p_one_miss":  p_one,
                "p_one_lo":    ci_one_lo,
                "p_one_hi":    ci_one_hi,
                "p_both_miss": p_both,
                "p_both_lo":   ci_both_lo,
                "p_both_hi":   ci_both_hi,
                "p_any_miss":  p_any,
                "p_any_lo":    ci_any_lo,
                "p_any_hi":    ci_any_hi,
            })

    binned = pd.DataFrame(binned_rows)
    binned_path = out_prefix.with_name(out_prefix.name + "_binned.tsv")
    binned.to_csv(binned_path, sep="\t", index=False)
    print(f"[info] wrote {binned_path}", file=sys.stderr)

    # ── figure: three stacked panels ────────────────────────────────
    depths_sorted = smart_sort_depths(binned["depth"].unique().tolist())
    cmap = plt.get_cmap(args.palette)
    palette = dict(
        zip(depths_sorted, cmap(np.linspace(0, 1, max(len(depths_sorted), 3))))
    )

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    ax_one, ax_both, ax_any = axes

    panels = [
        (ax_one,  "p_one_miss",  "p_one_lo",  "p_one_hi",
         "P(exactly one parallel misses)"),
        (ax_both, "p_both_miss", "p_both_lo", "p_both_hi",
         "P(both parallels miss)"),
        (ax_any,  "p_any_miss",  "p_any_lo",  "p_any_hi",
         "P(any parallel misses) = one + both"),
    ]
    for ax, y_col, lo_col, hi_col, ylabel in panels:
        for d in depths_sorted:
            sub = binned[
                (binned["depth"] == d) & (binned["n_obs"] > 0)
            ].sort_values("bin_center")
            if sub.empty:
                continue
            x = sub["bin_center"].to_numpy()
            y = sub[y_col].to_numpy()
            lo = sub[lo_col].to_numpy()
            hi = sub[hi_col].to_numpy()
            c = palette[d]
            ax.plot(x, y, color=c, lw=2, marker="o", markersize=3, label=d)
            ax.fill_between(x, lo, hi, color=c, alpha=0.15)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, title="Depth", ncols=2)

    ax_any.set_xlabel("Truth mean abundance in pair (geometric bin centre, %)")
    fig.suptitle(
        "Detection miss-rate vs truth abundance, per sequencing depth\n"
        "(truth = full non-rarefied Kraken; truth-positive = both parallels > "
        f"{args.truth_min_abundance})"
    )
    plt.tight_layout()
    plot_path = out_prefix.with_suffix(".svg")
    plt.savefig(plot_path)
    plt.close()
    print(f"[info] wrote {plot_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
