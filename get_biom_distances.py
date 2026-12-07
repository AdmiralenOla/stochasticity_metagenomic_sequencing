#!/usr/bin/env python
"""
Compute weighted UniFrac distances from UNIFIED_TSV abundance tables.

Two modes:

  within  — pairwise distance matrix between all samples in one table.
  cross   — pairwise distance matrix across all tool × sample combinations
             from two or more tables.  Samples are renamed to
             ``{sample}_{tool}`` so the originating tool can be parsed
             downstream.

Input tables are the ``{tool}_{rank}.tsv`` files produced by
``build_unified_tsv.py`` (columns: taxid, scientific_name, rank, sample…).
The tree is a rooted Newick whose tip names are stringified NCBI taxids
(produced by ``trie_creation.py``).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skbio import TreeNode
from skbio.diversity import beta_diversity


# ── helpers ──────────────────────────────────────────────────────────


def read_abundance_table(path: Path) -> pd.DataFrame:
    """Read a UNIFIED_TSV file and return a taxa-by-samples DataFrame.

    Index = stringified taxid (matching tree tip names).
    Columns = sample names.
    UNCLASSIFIED row (taxid -1) and metadata columns are dropped.
    """
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    # Drop UNCLASSIFIED
    df = df[df["taxid"] != "-1"]
    df = df.set_index("taxid")
    # Drop non-numeric metadata columns
    df = df.drop(columns=["scientific_name", "rank"], errors="ignore")
    # Ensure all values are numeric
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def prune_tree(tree: TreeNode, keep_ids: set[str]) -> TreeNode:
    """Return a pruned copy of *tree* retaining only nodes in *keep_ids*.

    Feature IDs may be tips or internal nodes.  Internal-node features
    (e.g. genus/family taxids from higher-rank tables) are kept as-is;
    only tip-level features can be ``shear``-ed.  We shear to the union
    of (a) requested tips and (b) all tips that descend from requested
    internal nodes, so that every requested node survives in the pruned
    tree.
    """
    tree_tips = {n.name for n in tree.tips()}
    all_nodes = {n.name for n in tree.traverse() if n.name}

    present = keep_ids & all_nodes
    missing = keep_ids - all_nodes
    if missing:
        print(
            f"[warn] {len(missing)} feature IDs not found in tree (dropped)",
            file=sys.stderr,
        )
        print(missing)

    # Collect tips to retain: direct tips + descendants of internal nodes
    tips_to_keep: set[str] = set()
    for node in tree.traverse():
        if node.name in present:
            if node.is_tip():
                tips_to_keep.add(node.name)
            else:
                # Keep at least one descendant tip so the node survives shear
                for tip in node.tips():
                    tips_to_keep.add(tip.name)

    if not tips_to_keep:
        print("[warn] no tree tips to keep after pruning", file=sys.stderr)
        return tree

    pruned = tree.shear(tips_to_keep)
    return pruned


def log_transform(df: pd.DataFrame, pseudocount: float) -> pd.DataFrame:
    """Apply log2(x + pseudocount) and shift so minimum is 0.

    The shift ensures all values are non-negative, as required by
    weighted UniFrac.  Taxa with original abundance 0 become 0 after
    shift; the relative spacing between non-zero taxa is preserved.
    """
    logged = np.log2(df + pseudocount)
    floor = np.log2(pseudocount)
    shifted = logged - floor
    return shifted


def load_intersection_taxids(path: Path) -> set[str]:
    """Read a ``{rank}_intersection.tsv`` from extract_db_intersection.py.

    Returns the set of stringified taxids in the file's ``taxid`` column.
    """
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    return set(df["taxid"].dropna().tolist())


def filter_intersection(df: pd.DataFrame, keep: set[str]) -> pd.DataFrame:
    """Restrict *df*'s taxa (rows) to those whose taxid is in *keep*."""
    return df.loc[df.index.isin(keep)]


def filter_top_n(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Zero out all but the top *n* taxa per sample (column).

    For each sample column, ranks taxa by abundance and sets everything
    outside the top *n* to 0.  Returns the filtered DataFrame (same
    shape, same index).
    """
    mask = df.rank(method="min", ascending=False) <= n
    return df.where(mask, 0.0)


def compute_within(
    table_path: Path, tree_path: Path, output_path: Path,
    log: bool = False, pseudocount: float = 1e-5,
    top_n: int = 0,
    intersection_path: Path | None = None,
) -> None:
    """Pairwise weighted UniFrac between all samples in one table."""
    df = read_abundance_table(table_path)
    if intersection_path is not None:
        keep = load_intersection_taxids(intersection_path)
        before = len(df)
        df = filter_intersection(df, keep)
        print(
            f"[info] intersection filter: {before} → {len(df)} taxa "
            f"(from {intersection_path.name}, {len(keep)} taxids in list)",
            file=sys.stderr,
        )
    if top_n > 0:
        df = filter_top_n(df, top_n)
        print(f"[info] keeping top {top_n} taxa per sample", file=sys.stderr)
    if log:
        df = log_transform(df, pseudocount)
        print(f"[info] log2(x + {pseudocount}) transform applied", file=sys.stderr)
    tree = TreeNode.read(str(tree_path), format="newick")

    feature_ids = df.index.tolist()
    tree = prune_tree(tree, set(feature_ids))

    # weighted_unifrac requires feature IDs that are tree tips
    surviving_tips = {n.name for n in tree.tips()}
    n_tip = sum(1 for f in feature_ids if f in surviving_tips)
    n_internal = len(feature_ids) - n_tip
    if n_internal > 0:
        print(
            f"[warn] {n_internal} features are internal tree nodes "
            f"(not tips) — these will be dropped. "
            f"Weighted UniFrac requires tip-level (e.g. species) features.",
            file=sys.stderr,
        )
    df = df.loc[df.index.isin(surviving_tips)]
    feature_ids = df.index.tolist()

    if not feature_ids:
        print(
            "[error] no features match tree tips. "
            "Use a species-level table for weighted UniFrac.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Transpose: samples as rows, taxa as columns
    df_t = df.T
    # Drop samples with no signal (all values zero or near-zero)
    df_t = df_t.loc[df_t.sum(axis=1) > 0]

    counts = df_t.to_numpy()
    sample_ids = df_t.index.tolist()

    print(
        f"[info] computing within-table distances: "
        f"{len(sample_ids)} samples × {len(feature_ids)} features",
        file=sys.stderr,
    )

    # validate=False: the NCBI taxonomy tree is biologically rooted but
    # has a multifurcating root (37 children of taxid 1), which skbio
    # rejects as "unrooted".  The tree is correct; skip that check.
    dm = beta_diversity(
        metric="weighted_unifrac",
        counts=counts,
        ids=sample_ids,
        tree=tree,
        taxa=feature_ids,
        validate=False,
    )

    out_df = dm.to_data_frame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
    print(f"[info] wrote {output_path} ({len(sample_ids)}×{len(sample_ids)})", file=sys.stderr)


def extract_tool_from_filename(path: Path) -> str:
    """Extract the tool name from a filename like ``{tool}_{rank}[_suffix].tsv``."""
    stem = path.stem
    for rank in ("species", "genus", "family", "order", "class", "phylum", "domain"):
        idx = stem.find(f"_{rank}")
        if idx != -1:
            return stem[:idx]
    return stem


def compute_cross(
    table_paths: list[Path],
    tree_path: Path,
    output_path: Path,
    log: bool = False,
    pseudocount: float = 1e-5,
    top_n: int = 0,
    intersection_path: Path | None = None,
) -> None:
    """Pairwise weighted UniFrac across all tool × sample combinations.

    Each input table's samples are suffixed with ``_{tool}`` (tool name
    extracted from the filename) so that the output distance matrix
    encodes which tool produced each sample.
    """
    keep: set[str] | None = None
    if intersection_path is not None:
        keep = load_intersection_taxids(intersection_path)
        print(
            f"[info] intersection filter: {len(keep)} taxids "
            f"from {intersection_path.name}",
            file=sys.stderr,
        )

    frames: list[pd.DataFrame] = []
    for path in table_paths:
        tool = extract_tool_from_filename(path)
        df = read_abundance_table(path)
        if keep is not None:
            before = len(df)
            df = filter_intersection(df, keep)
            print(
                f"[info]   {path.name}: {before} → {len(df)} taxa after intersection",
                file=sys.stderr,
            )
        if top_n > 0:
            df = filter_top_n(df, top_n)
        df.columns = [f"{col}_{tool}" for col in df.columns]
        frames.append(df)
        print(
            f"[info] {path.name}: tool={tool}, {len(df.columns)} samples",
            file=sys.stderr,
        )

    combined = pd.concat(frames, axis=1).fillna(0.0)

    if top_n > 0:
        print(f"[info] keeping top {top_n} taxa per sample", file=sys.stderr)
    if log:
        combined = log_transform(combined, pseudocount)
        print(f"[info] log2(x + {pseudocount}) transform applied", file=sys.stderr)

    tree = TreeNode.read(str(tree_path), format="newick")

    feature_ids = combined.index.tolist()
    tree = prune_tree(tree, set(feature_ids))
    surviving_tips = {n.name for n in tree.tips()}
    n_internal = sum(1 for f in feature_ids if f not in surviving_tips)
    if n_internal > 0:
        print(
            f"[warn] {n_internal} features are internal tree nodes "
            f"(not tips) — dropped.",
            file=sys.stderr,
        )
    combined = combined.loc[combined.index.isin(surviving_tips)]
    feature_ids = combined.index.tolist()

    if not feature_ids:
        print(
            "[error] no features match tree tips. "
            "Use a species-level table for weighted UniFrac.",
            file=sys.stderr,
        )
        sys.exit(1)

    df_t = combined.T
    df_t = df_t.loc[df_t.sum(axis=1) > 0]

    counts = df_t.to_numpy()
    sample_ids = df_t.index.tolist()

    print(
        f"[info] computing cross-table distances: "
        f"{len(sample_ids)} samples × {len(feature_ids)} features",
        file=sys.stderr,
    )

    dm = beta_diversity(
        metric="weighted_unifrac",
        counts=counts,
        ids=sample_ids,
        tree=tree,
        taxa=feature_ids,
        validate=False,
    )

    out_df = dm.to_data_frame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, sep="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
    print(
        f"[info] wrote {output_path} ({len(sample_ids)}×{len(sample_ids)})",
        file=sys.stderr,
    )


# ── CLI ──────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    # within mode
    p_within = sub.add_parser(
        "within",
        help="Pairwise distance matrix between all samples in one table.",
    )
    p_within.add_argument("--table", type=Path, required=True, help="Abundance TSV.")
    p_within.add_argument("--tree", type=Path, required=True, help="Rooted Newick tree.")
    p_within.add_argument("--output", type=Path, required=True, help="Output distance matrix TSV.")
    p_within.add_argument("--log", action="store_true", help="Log-transform abundances before computing distances.")
    p_within.add_argument("--pseudocount", type=float, default=1e-5, help="Pseudocount added before log (default: 1e-5).")
    p_within.add_argument("--top-n", type=int, default=0, help="Keep only the top N taxa per sample (0 = no filtering, default: 0).")
    p_within.add_argument("--intersection", type=Path, default=None, help="Optional {rank}_intersection.tsv from extract_db_intersection.py — restrict to listed taxids before --top-n.")

    # cross mode
    p_cross = sub.add_parser(
        "cross",
        help="Pairwise distance matrix across tool × sample combinations.",
    )
    p_cross.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="Two or more abundance TSVs (tool extracted from filename).",
    )
    p_cross.add_argument("--tree", type=Path, required=True, help="Rooted Newick tree.")
    p_cross.add_argument("--output", type=Path, required=True, help="Output distance matrix TSV.")
    p_cross.add_argument("--log", action="store_true", help="Log-transform abundances before computing distances.")
    p_cross.add_argument("--pseudocount", type=float, default=1e-5, help="Pseudocount added before log (default: 1e-5).")
    p_cross.add_argument("--top-n", type=int, default=0, help="Keep only the top N taxa per sample (0 = no filtering, default: 0).")
    p_cross.add_argument("--intersection", type=Path, default=None, help="Optional {rank}_intersection.tsv from extract_db_intersection.py — restrict to listed taxids before --top-n.")

    args = ap.parse_args()

    if args.mode == "within":
        compute_within(args.table, args.tree, args.output, args.log, args.pseudocount, args.top_n, args.intersection)
    elif args.mode == "cross":
        compute_cross(args.tables, args.tree, args.output, args.log, args.pseudocount, args.top_n, args.intersection)


if __name__ == "__main__":
    main()
