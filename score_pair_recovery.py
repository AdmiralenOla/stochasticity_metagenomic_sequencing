#!/usr/bin/env python
"""
Score how well a distance matrix recovers known sample-pair structure.

For each input distance matrix, computes:
  - Mantel correlation (Pearson and Spearman) against a binary pair-indicator
    distance matrix (0 if same pair, 1 otherwise).  Robust to small changes
    in dendrogram topology.
  - Adjusted Rand Index (ARI) of a hierarchical-clustering cut at
    k = number_of_pairs against the true pair labels.
  - Number / fraction of pairs recovered as **cherries** in the dendrogram —
    i.e. the two pair members were each other's first merge in the linkage,
    regardless of what happens at higher levels of the tree.

Output: one TSV row per input matrix, ready for tabulating across
(tool × decontamination × rank) combinations to identify the best
decontamination strategy.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from skbio import DistanceMatrix
from skbio.stats.distance import mantel
from sklearn.metrics import adjusted_rand_score


# ── helpers ──────────────────────────────────────────────────────────


def extract_sample_key(s: str) -> str:
    """``48-SEA-13`` → ``SEA-13``; passthrough otherwise."""
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def parse_pair_of(
    metadata_path: Path, sample_ids: list[str]
) -> dict[str, str]:
    """``{sample_id: pair_id}`` for non-control samples.  Tries direct match
    against metadata ``id`` first, then falls back to stripping the digit
    prefix (``48-SEA-13`` → ``SEA-13``).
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


def read_distance_matrix(path: Path) -> pd.DataFrame:
    """Square distance-matrix TSV — first column = sample IDs."""
    return pd.read_csv(path, sep="\t", index_col=0)


def read_abundance_table(path: Path) -> pd.DataFrame:
    """Taxa-by-samples numeric DataFrame; drops the taxid = -1 UNCLASSIFIED
    row so it doesn't dominate Bray-Curtis."""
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


def compute_bray_curtis_matrix(path: Path) -> pd.DataFrame:
    """All-pairs Bray-Curtis over the sample columns of an abundance TSV.

    Returned frame is square, indexed and columned by sample ID, matching the
    shape expected by ``score_distance_matrix``.
    """
    abund = read_abundance_table(path)
    samples = abund.columns.tolist()
    n = len(samples)
    mat = np.zeros((n, n), dtype=float)
    cols = [abund[s].to_numpy() for s in samples]
    for i in range(n):
        for j in range(i + 1, n):
            d = bray_curtis(cols[i], cols[j])
            mat[i, j] = mat[j, i] = d
    return pd.DataFrame(mat, index=samples, columns=samples)


def build_pair_indicator(pair_labels: list[str]) -> np.ndarray:
    """Return a square 0/1 matrix: 0 if same pair, 1 otherwise."""
    arr = np.array(pair_labels)
    return (arr[:, None] != arr[None, :]).astype(float)


def score_distance_matrix(
    dm_df: pd.DataFrame,
    pair_of: dict[str, str],
    linkage_method: str = "average",
    n_permutations: int = 999,
) -> dict:
    """Mantel + ARI + perfect-pair-recovery for one distance matrix.

    Restricts to samples whose pair has ≥ 2 surviving members in the matrix.
    Returns ``{"error": ...}`` if fewer than 2 complete pairs remain.
    """
    valid = [s for s in dm_df.index if s in pair_of]
    pair_counts = Counter(pair_of[s] for s in valid)
    keep = [s for s in valid if pair_counts[pair_of[s]] >= 2]

    if len(keep) < 4:
        return {"error": "fewer than 2 complete pairs after filtering"}

    sub = dm_df.loc[keep, keep]
    pair_labels = [pair_of[s] for s in keep]
    n_pairs = len(set(pair_labels))

    # Pair-indicator distance matrix.
    indicator = build_pair_indicator(pair_labels)
    # Mantel correlations against the indicator. Higher r → better recovery
    # (within-pair distances small, between-pair distances large).
    obs_dm = DistanceMatrix(sub.to_numpy(), ids=keep)
    ind_dm = DistanceMatrix(indicator, ids=keep)
    r_p, p_p, _ = mantel(obs_dm, ind_dm, method="pearson",
                         permutations=n_permutations)
    r_s, p_s, _ = mantel(obs_dm, ind_dm, method="spearman",
                         permutations=n_permutations)

    # ARI from a tree cut at k = n_pairs.
    condensed = squareform(sub.to_numpy(), checks=False)
    Z = linkage(condensed, method=linkage_method)
    pred = fcluster(Z, t=n_pairs, criterion="maxclust")
    ari = adjusted_rand_score(pair_labels, pred)

    # Cherry recovery: a pair is "recovered as a cherry" if its two members are
    # joined by a dendrogram merge whose other child is also an original leaf
    # (not an internal node).  This asks "did the tree recognise these two as
    # each other's nearest neighbours?" — independent of what happens above
    # them in the dendrogram, which the previous size-2-cluster heuristic
    # was wrongly conflating with the same question.
    n = len(keep)
    cherry_count = 0
    for row in Z:
        i, j = int(row[0]), int(row[1])
        if i < n and j < n and pair_of[keep[i]] == pair_of[keep[j]]:
            #print(keep[i], keep[j])
            cherry_count += 1

    return {
        "n_samples": len(keep),
        "n_pairs": n_pairs,
        "mantel_pearson_r": float(r_p),
        "mantel_pearson_p": float(p_p),
        "mantel_spearman_r": float(r_s),
        "mantel_spearman_p": float(p_s),
        "ari": float(ari),
        "n_pairs_recovered_as_cherries": cherry_count,
        "fraction_pairs_recovered_as_cherries": cherry_count / n_pairs,
    }


# ── CLI ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--distance-matrices", type=Path, nargs="+", default=[],
        help="One or more square distance-matrix TSVs "
             "(from get_biom_distances.py within).  Ignored when "
             "--abundance-tables is set.",
    )
    ap.add_argument(
        "--abundance-tables", type=Path, nargs="+", default=[],
        help="One or more unified abundance TSVs.  When set, pairwise "
             "Bray-Curtis is computed on the fly from the sample columns and "
             "used in place of --distance-matrices.",
    )
    ap.add_argument(
        "--metadata", type=Path, required=True,
        help="Metadata TSV with 'id' and 'Pair' columns.",
    )
    ap.add_argument(
        "--output", type=Path, required=True,
        help="Output TSV — one row per input matrix.",
    )
    ap.add_argument(
        "--linkage-method", default="average",
        choices=("single", "complete", "average", "weighted",
                 "centroid", "median", "ward"),
        help="Linkage method for the ARI tree cut (default: average / UPGMA).",
    )
    ap.add_argument(
        "--permutations", type=int, default=999,
        help="Mantel permutations (default: 999).",
    )
    args = ap.parse_args()

    if not args.abundance_tables and not args.distance_matrices:
        print("[error] supply at least one of --abundance-tables / "
              "--distance-matrices", file=sys.stderr)
        sys.exit(1)

    if args.abundance_tables and args.distance_matrices:
        print("[info] --abundance-tables set; ignoring --distance-matrices",
              file=sys.stderr)

    if args.abundance_tables:
        input_paths = args.abundance_tables
        metric_label = "bray_curtis"
        source_label = "abundance_table"
    else:
        input_paths = args.distance_matrices
        metric_label = "weighted_unifrac"
        source_label = "distance_matrix"

    rows = []
    for path in input_paths:
        if not path.exists():
            print(f"[warn] {path} not found; skipping", file=sys.stderr)
            continue
        try:
            if args.abundance_tables:
                dm_df = compute_bray_curtis_matrix(path)
            else:
                dm_df = read_distance_matrix(path)
        except Exception as e:
            print(f"[warn] {path.name}: failed to read ({e}); skipping",
                  file=sys.stderr)
            continue

        pair_of = parse_pair_of(args.metadata, dm_df.index.tolist())
        result = score_distance_matrix(
            dm_df, pair_of,
            linkage_method=args.linkage_method,
            n_permutations=args.permutations,
        )
        result["filename"] = path.stem
        result["metric"] = metric_label
        result[source_label] = str(path)
        rows.append(result)

        if "error" in result:
            print(f"[warn] {path.name}: {result['error']}", file=sys.stderr)
        else:
            print(
                f"[info] {path.name}: "
                f"ARI = {result['ari']:.3f}, "
                f"Mantel r = {result['mantel_pearson_r']:.3f} "
                f"(p = {result['mantel_pearson_p']:.3g}), "
                f"cherries = {result['n_pairs_recovered_as_cherries']}/"
                f"{result['n_pairs']}",
                file=sys.stderr,
            )

    if not rows:
        print("[error] no matrices processed", file=sys.stderr)
        sys.exit(1)

    out = pd.DataFrame(rows)
    col_order = [
        "filename", "metric", "n_samples", "n_pairs",
        "mantel_pearson_r", "mantel_pearson_p",
        "mantel_spearman_r", "mantel_spearman_p",
        "ari",
        "n_pairs_recovered_as_cherries", "fraction_pairs_recovered_as_cherries",
        "error", "distance_matrix", "abundance_table",
    ]
    col_order = [c for c in col_order if c in out.columns]
    out = out[col_order]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep="\t", index=False)
    print(f"[info] wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
