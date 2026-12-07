#!/usr/bin/env python
"""
Prepare OTU + taxonomy + sample-data TSVs for phyloseq construction in R.

For each input unified abundance TSV (one per tool × rank), writes:
  - {tool}_{rank}_otu.tsv      — rows: taxid, cols: sample, values: % abundance
  - {tool}_{rank}_taxonomy.tsv — rows: taxid, cols: Domain..Species (full NCBI lineage)

Once, across all inputs, writes:
  - sample_data.tsv            — rows: sample, cols: metadata + is_negative

Designed to feed the companion ``build_phyloseq.R``.

Behaviour:
- UNCLASSIFIED row (taxid -1) is dropped — phyloseq doesn't want it.
- Samples whose IDs match any of ``--drop-samples`` are excluded everywhere
  (use this to drop positive controls).
- Samples whose IDs match any of ``--negative-samples`` are kept and flagged
  ``is_negative = TRUE``.  Their DNA concentration is overwritten with
  ``--negative-dna-conc`` (default 0.00025 ng/µL = Qubit LOD/2, since Qubit
  LOD is ~0.5 pg/µL).
- Abundances are kept on the original % scale (decontam accepts relative
  abundances directly).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import warnings
from pathlib import Path

import pandas as pd
from ete3 import NCBITaxa

warnings.filterwarnings("error")

ncbi = NCBITaxa()

CANONICAL_RANKS = ["Domain", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
RANK_NCBI_TO_PHYLOSEQ = {
    "superkingdom": "Domain",
    "phylum":       "Phylum",
    "class":        "Class",
    "order":        "Order",
    "family":       "Family",
    "genus":        "Genus",
    "species":      "Species",
}


# ── helpers ──────────────────────────────────────────────────────────


def extract_sample_key(s: str) -> str:
    """``48-SEA-13`` → ``SEA-13``; passthrough otherwise."""
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def extract_tool_rank_from_filename(path: Path) -> tuple[str, str]:
    """Parse ``kraken_bracken_species.tsv`` → ('kraken_bracken', 'species')."""
    stem = path.stem
    for rank in ("species", "genus", "family", "order", "class", "phylum", "domain"):
        idx = stem.find(f"_{rank}")
        if idx != -1:
            return stem[:idx], rank
    return stem, "species"


def lookup_lineage(taxid: str, cache: dict[str, dict[str, str]]) -> dict[str, str]:
    """Return ``{rank: name}`` for canonical ranks, or 'NA' where missing."""
    if taxid in cache:
        return cache[taxid]
    out = {r: "NA" for r in CANONICAL_RANKS}
    try:
        lineage = ncbi.get_lineage(int(taxid))
    except UserWarning as e:
        m = re.match(r"taxid (\d+) was translated into (\d+)", str(e))
        if m:
            try:
                lineage = ncbi.get_lineage(int(m[2]))
            except Exception:
                cache[taxid] = out
                return out
        else:
            cache[taxid] = out
            return out
    except Exception:
        cache[taxid] = out
        return out

    if lineage is None:
        cache[taxid] = out
        return out

    ranks = ncbi.get_rank(lineage)
    names = ncbi.get_taxid_translator(lineage)
    for tid in lineage:
        r = ranks.get(tid)
        rp = RANK_NCBI_TO_PHYLOSEQ.get(r)
        if rp:
            out[rp] = names.get(tid, "NA")

    # Viruses (taxid 10239, NCBI rank "acellular root") → Domain.
    if 10239 in lineage and out["Domain"] == "NA":
        out["Domain"] = names.get(10239, "Viruses")

    cache[taxid] = out
    return out


def matches_any(sample_id: str, patterns: list[str]) -> bool:
    """True if any pattern equals sample_id or is a substring of it."""
    return any(p == sample_id or p in sample_id for p in patterns)


# ── main ────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="One or more {tool}_{rank}.tsv abundance tables "
             "(typically from UNIFIED_TSV/NON_DECONTAMINATED/).",
    )
    ap.add_argument(
        "--metadata", type=Path, required=True,
        help="Metadata TSV with 'id', 'Pair', 'DNA_yield' columns.",
    )
    ap.add_argument(
        "--negative-samples", nargs="+",
        default=["32-TRJE-N1", "95-SEA-C20"],
        help="Negative-control sample IDs.  Kept in the OTU table and "
             "flagged is_negative=TRUE.  Default: 32-TRJE-N1 95-SEA-C20.",
    )
    ap.add_argument(
        "--drop-samples", nargs="+",
        default=["96-SEA-C27", "41-KEY-P1"],
        help="Sample IDs to exclude entirely (positive controls etc.).  "
             "Default: 96-SEA-C27 41-KEY-P1.",
    )
    ap.add_argument(
        "--negative-dna-conc", type=float, default=0.00025,
        help="DNA concentration value for negative controls in ng/µL "
             "(default: 0.00025 = Qubit LOD/2, where LOD ≈ 0.5 pg/µL).",
    )
    ap.add_argument(
        "--output-dir", type=Path, required=True,
        help="Output directory for the phyloseq input TSVs.",
    )
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.metadata, sep="\t")
    if "id" not in meta.columns or "Pair" not in meta.columns:
        print("[error] metadata must have 'id' and 'Pair' columns",
              file=sys.stderr)
        sys.exit(1)

    has_log = "DNA_yield_log" in meta.columns
    meta_by_id: dict[str, dict] = {
        str(row["id"]): row.to_dict()
        for _, row in meta.iterrows() if pd.notna(row.get("id"))
    }

    all_sample_ids: set[str] = set()
    lineage_cache: dict[str, dict[str, str]] = {}

    for table_path in args.tables:
        tool, rank = extract_tool_rank_from_filename(table_path)
        df = pd.read_csv(table_path, sep="\t", dtype={"taxid": str})
        df = df[df["taxid"] != "-1"].copy()

        sample_cols = [
            c for c in df.columns if c not in ("taxid", "scientific_name", "rank")
        ]
        keep_cols = [c for c in sample_cols if not matches_any(c, args.drop_samples)]
        dropped = sorted(set(sample_cols) - set(keep_cols))
        if dropped:
            print(f"[info] {table_path.name}: dropping samples {dropped}",
                  file=sys.stderr)
        all_sample_ids.update(keep_cols)

        # --- OTU table ---
        otu_path = args.output_dir / f"{tool}_{rank}_otu.tsv"
        otu_df = df[["taxid"] + keep_cols]
        otu_df.to_csv(otu_path, sep="\t", index=False)
        print(f"[info] wrote {otu_path} "
              f"({len(otu_df)} taxa × {len(keep_cols)} samples)",
              file=sys.stderr)

        # --- Taxonomy table ---
        tax_rows = []
        for tid in df["taxid"]:
            lin = lookup_lineage(tid, lineage_cache)
            tax_rows.append({"taxid": tid, **lin})
        tax_df = pd.DataFrame(tax_rows)[["taxid"] + CANONICAL_RANKS]
        tax_path = args.output_dir / f"{tool}_{rank}_taxonomy.tsv"
        tax_df.to_csv(tax_path, sep="\t", index=False)
        print(f"[info] wrote {tax_path}", file=sys.stderr)

    # --- Sample data ---
    n_unmatched = 0
    rows: list[dict] = []
    for sid in sorted(all_sample_ids):
        is_neg = matches_any(sid, args.negative_samples)

        # Direct id match, then short-key fallback.
        meta_row = meta_by_id.get(sid)
        if meta_row is None:
            short = extract_sample_key(sid)
            meta_row = meta_by_id.get(short)

        row: dict = {"sample_id": sid, "is_negative": is_neg}
        if meta_row is None:
            n_unmatched += 1
        else:
            for col in meta.columns:
                if col == "id":
                    continue
                row[col] = meta_row[col]

        if is_neg:
            row["DNA_yield"] = args.negative_dna_conc
            if has_log:
                row["DNA_yield_log"] = math.log10(args.negative_dna_conc)

        rows.append(row)

    if n_unmatched:
        print(f"[warn] {n_unmatched} samples had no metadata row "
              "(retained with NA metadata)", file=sys.stderr)

    sample_df = pd.DataFrame(rows)
    # Coerce is_negative to TRUE/FALSE strings R will read as logical.
    sample_df["is_negative"] = sample_df["is_negative"].map(
        {True: "TRUE", False: "FALSE"}
    )
    sample_path = args.output_dir / "sample_data.tsv"
    sample_df.to_csv(sample_path, sep="\t", index=False)
    print(f"[info] wrote {sample_path} ({len(sample_df)} samples; "
          f"{int((sample_df['is_negative'] == 'TRUE').sum())} negative)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
