#!/usr/bin/env python
"""
Build a taxonomic scaffold tree (Newick) covering every unique NCBI taxid
that appears in the unified abundance tables produced by
``build_unified_tsv.py``.

The tree is an NCBI-lineage trie restricted to canonical ranks
(species → genus → family → order → class → phylum → (kingdom) →
domain/superkingdom → root) with fixed per-edge weights, intended as
the phylogenetic scaffold for weighted-UniFrac-style distances between
samples.

Input taxids are collected from all ``{tool}_{rank}.tsv`` files in
``--input-dir`` (default: ``RESULTS/CLASSIFICATION/UNIFIED_TSV``). The
UNCLASSIFIED row (taxid = -1) is ignored. Taxa may be at any rank, not
just species.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

from ete3 import NCBITaxa, Tree

warnings.filterwarnings("error")

# Initialize ete3 taxonomy DB
ncbi = NCBITaxa()

# Canonical ranks we want in the trie, ordered from leaf-most to root-most.
# NCBI uses "superkingdom" in older taxdumps and "domain" in 2023+ dumps;
# both are accepted because ``get_rank`` may return either depending on
# the ete3 SQLite snapshot.
RANKS = [
    "species",
    "genus",
    "family",
    "order",
    "class",
    "phylum",
    "kingdom",
    "superkingdom",
    "domain",
]

# Edge lengths between successive ranks (child → parent).
# NOTE: bacterial/archaeal lineages have no "kingdom" rank, so they jump
# phylum → domain directly. That transition is not listed here and falls
# back to the 0.5 default in ``trie_to_ete``; fine for now.
EDGE_LENGTHS = {
    ("species", "genus"): 0.5,
    ("genus", "family"): 0.5,
    ("family", "order"): 0.5,
    ("order", "class"): 0.5,
    ("class", "phylum"): 0.5,
    ("phylum", "kingdom"): 1.0,
    ("kingdom", "superkingdom"): 0.5,
    ("kingdom", "domain"): 0.5,
    ("superkingdom", "root"): 0.5,
    ("domain", "root"): 0.5,
}

RANK_DEPTH = {
    "species": 0, "genus": 1, "family": 2, "order": 3,
    "class": 4, "phylum": 5, "kingdom": 6,
    "superkingdom": 7, "domain": 7,
}

# Canonical per-rank TSVs written by build_unified_tsv.py.
TOOLS = ("kraken_bracken", "kraken", "sylph", "metaphlan")
TSV_RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")


def collect_taxids(
    input_dir: Path,
    explicit_files: list[Path] | None,
    deepest_rank: str = "species",
) -> set[int]:
    """Union of all positive taxids found in the unified TSVs."""
    min_depth = RANK_DEPTH[deepest_rank]
    if explicit_files:
        files = [Path(f) for f in explicit_files]
    else:
        files = []
        for tool in TOOLS:
            for rank in TSV_RANKS:
                if RANK_DEPTH.get(rank, -1) < min_depth:
                    continue
                p = input_dir / f"{tool}_{rank}.tsv"
                if p.exists():
                    files.append(p)
                else:
                    print(f"[warn] missing {p}", file=sys.stderr)

    all_taxids: set[int] = set()
    for f in files:
        file_taxids: set[int] = set()
        with f.open() as fh:
            header = fh.readline()  # skip header
            if not header.startswith("taxid"):
                print(
                    f"[warn] {f.name}: unexpected header: {header.rstrip()!r}",
                    file=sys.stderr,
                )
            for line in fh:
                if not line.strip():
                    continue
                first = line.split("\t", 1)[0]
                try:
                    tid = int(first)
                except ValueError:
                    continue
                if tid == -1:
                    continue
                file_taxids.add(tid)
        print(f"[info] {f.name}: {len(file_taxids)} taxids", file=sys.stderr)
        all_taxids |= file_taxids
    print(
        f"[info] total unique taxids across {len(files)} files: {len(all_taxids)}",
        file=sys.stderr,
    )
    return all_taxids


def get_lineage_path(taxid: int, allowed_ranks: set[str] | None = None):
    """
    Return a top-down (root → leaf) ordered list of ``(rank, taxid)`` covering
    the canonical-rank ancestors of ``taxid`` plus the input taxid itself as
    the deepest leaf — even if its NCBI rank is non-canonical (e.g. Viruses
    is "acellular root", some bacteria are "no rank"). Handles merged/retired
    taxids by catching ete3's UserWarning and parsing the substitute taxid
    out of the warning message.

    When ``allowed_ranks`` is given, only those canonical ranks are kept in
    the lineage path (used to cap the tree at a coarser rank).
    """
    _ranks = allowed_ranks if allowed_ranks is not None else set(RANKS)

    new_value = taxid
    try:
        lineage = ncbi.get_lineage(taxid)
    except UserWarning as e:
        greptxt = r"taxid (\d+) was translated into (\d+)"
        composition = re.match(greptxt, str(e))
        if composition is not None:
            new_value = int(composition[2])
            print(
                f"[info] taxid {taxid} merged into {new_value}",
                file=sys.stderr,
            )
            taxid = new_value
            try:
                lineage = ncbi.get_lineage(taxid)
            except Exception as e2:
                print(f"[warn] could not resolve merged taxid {taxid}: {e2}", file=sys.stderr)
                return None, new_value
        else:
            print(f"[warn] unexpected warning for taxid {taxid}: {e}", file=sys.stderr)
            return None, new_value
    except Exception as e:
        print(f"[warn] could not resolve taxid {taxid}: {e}", file=sys.stderr)
        return None, new_value

    if lineage is None:
        print(f"[warn] no lineage for taxid {taxid}", file=sys.stderr)
        return None, new_value

    ranks = ncbi.get_rank(lineage)

    # ete3 returns lineage root-first, so iterating preserves top-down order.
    # Keep canonical-rank ancestors for the trie backbone.
    ordered: list[tuple[str, int]] = []
    for tid in lineage:
        if tid == 1:
            continue  # root handled explicitly in build_trie
        r = ranks.get(tid) or "unknown"
        if r in _ranks:
            ordered.append((r, tid))

    # Include the input taxid as the deepest leaf when its own rank is
    # non-canonical (e.g. Viruses, "no rank" clades) — but skip if the
    # rank is canonical yet finer than the allowed set.
    if not any(t == new_value for _, t in ordered):
        leaf_rank = ranks.get(new_value) or "unknown"
        if leaf_rank in _ranks or leaf_rank not in RANK_DEPTH:
            ordered.append((leaf_rank, new_value))

    return ordered, new_value


def build_trie(taxids, allowed_ranks: set[str] | None = None):
    """
    Nested dict trie of merged lineages. Each node:
        {'taxid': int, 'children': {child_taxid: node, ...}, 'rank': str}
    """
    root = {"taxid": 1, "children": {}, "rank": "root"}  # NCBI root = 1

    skipped = 0
    for tid in taxids:
        ordered, _ = get_lineage_path(tid, allowed_ranks=allowed_ranks)
        if ordered is None:
            skipped += 1
            continue

        node = root
        for rank, t in ordered:
            if t not in node["children"]:
                node["children"][t] = {"taxid": t, "children": {}, "rank": rank}
            node = node["children"][t]

    if skipped:
        print(f"[warn] {skipped} taxids skipped (unresolvable)", file=sys.stderr)
    return root


def trie_to_ete(node):
    """Recursively convert the trie to an ete3 Tree with branch lengths."""
    t = Tree()
    t.add_features(taxid=node["taxid"], rank=node["rank"])

    for child in node["children"].values():
        child_tree = trie_to_ete(child)
        bl = EDGE_LENGTHS.get((child["rank"], node["rank"]), 0.5)
        child_tree.dist = bl
        t.add_child(child_tree)

    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/RESULTS/CLASSIFICATION/UNIFIED_TSV"
        ),
        help="Directory containing the unified {tool}_{rank}.tsv files.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the Newick tree to.",
    )
    ap.add_argument(
        "--deepest-rank",
        choices=["species", "genus", "family", "order", "class", "phylum", "domain"],
        default="species",
        help="Deepest (finest) rank to include in the tree (default: species). "
             "E.g., 'genus' builds the tree only from genus-level and coarser taxids.",
    )
    ap.add_argument(
        "files",
        nargs="*",
        help="Optional explicit list of TSV files (overrides --input-dir scan).",
    )
    args = ap.parse_args()

    min_depth = RANK_DEPTH[args.deepest_rank]
    allowed_ranks = {r for r, d in RANK_DEPTH.items() if d >= min_depth}

    taxids = collect_taxids(args.input_dir, args.files or None, deepest_rank=args.deepest_rank)
    if not taxids:
        print("[error] no taxids collected; aborting", file=sys.stderr)
        sys.exit(1)

    trie = build_trie(taxids, allowed_ranks=allowed_ranks)
    tree = trie_to_ete(trie)

    # Write taxids as node names for downstream lookup.
    for n in tree.traverse():
        n.name = str(n.taxid)

    n_nodes = sum(1 for _ in tree.traverse())
    print(f"[info] tree has {n_nodes} nodes", file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(outfile=str(args.output), format=1)
    print(f"[info] wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
