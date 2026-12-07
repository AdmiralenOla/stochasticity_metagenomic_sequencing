#!/usr/bin/env python
"""
Inject the Zymobiomics community standard as an artificial sample
column (``ZYMO_STD``) into a unified abundance TSV.

For species-level files the ZYMO taxids are matched directly.  For
coarser ranks the ZYMO species are lifted to the target rank via ete3
and their abundances summed per ancestor.  The UNCLASSIFIED row is
set to 0.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

from ete3 import NCBITaxa

warnings.filterwarnings("error")

ncbi = NCBITaxa()

RANK_ALIAS = {"superkingdom": "domain"}

DEFAULT_ZYMO = Path(
    "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
    "RESULTS/CLASSIFICATION/UNIFIED_TSV/ZYMO_STD.tsv"
)


def read_zymo(path: Path) -> dict[int, float]:
    """Return {taxid: abundance} from ZYMO_STD.tsv, excluding UNCLASSIFIED."""
    zymo: dict[int, float] = {}
    with path.open() as fh:
        fh.readline()
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            tid = int(parts[0])
            if tid == -1:
                continue
            zymo[tid] = float(parts[3])
    return zymo


def get_ancestor_at_rank(taxid: int, target_rank: str) -> int | None:
    try:
        lineage = ncbi.get_lineage(taxid)
    except UserWarning as e:
        m = re.match(r"taxid (\d+) was translated into (\d+)", str(e))
        if m:
            try:
                lineage = ncbi.get_lineage(int(m[2]))
            except Exception:
                return None
        else:
            return None
    except Exception:
        return None
    if lineage is None:
        return None
    ranks = ncbi.get_rank(lineage)
    for tid, r in ranks.items():
        r = RANK_ALIAS.get(r, r)
        if r == target_rank:
            return tid
    return None


def lift_zymo_to_rank(zymo: dict[int, float], target_rank: str) -> dict[int, float]:
    lifted: dict[int, float] = {}
    for tid, abund in zymo.items():
        ancestor = get_ancestor_at_rank(tid, target_rank)
        if ancestor is None:
            print(f"[warn] could not lift taxid {tid} to {target_rank}",
                  file=sys.stderr)
            continue
        lifted[ancestor] = lifted.get(ancestor, 0.0) + abund
    return lifted


def detect_rank(rows: list[list[str]]) -> str:
    for row in rows:
        if int(row[0]) != -1:
            return row[2]
    return "species"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Unified abundance TSV to modify.")
    ap.add_argument(
        "--zymo-std", type=Path, default=DEFAULT_ZYMO,
        help="Path to ZYMO_STD.tsv (default: %(default)s).",
    )
    ap.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output path (default: modify input file in-place).",
    )
    args = ap.parse_args()

    zymo_species = read_zymo(args.zymo_std)

    with args.input.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        rows = []
        for line in fh:
            line = line.rstrip("\n")
            if line:
                rows.append(line.split("\t"))

    sample_names = header[3:]
    if "ZYMO_STD" in sample_names:
        print("[error] ZYMO_STD column already exists in input file",
              file=sys.stderr)
        sys.exit(1)

    file_rank = detect_rank(rows)
    print(f"[info] detected rank: {file_rank}", file=sys.stderr)

    if file_rank == "species":
        zymo = zymo_species
    else:
        zymo = lift_zymo_to_rank(zymo_species, file_rank)
        print(f"[info] lifted {len(zymo_species)} ZYMO species → "
              f"{len(zymo)} {file_rank}-level taxa", file=sys.stderr)

    matched: set[int] = set()
    new_header = header + ["ZYMO_STD"]
    for row in rows:
        tid = int(row[0])
        if tid == -1:
            row.append("0.000000")
        elif tid in zymo:
            row.append(f"{zymo[tid]:.6f}")
            matched.add(tid)
        else:
            row.append("0.000000")

    n_existing = len(sample_names)
    for tid, abund in sorted(zymo.items(), key=lambda x: -x[1]):
        if tid in matched:
            continue
        try:
            name = ncbi.get_taxid_translator([tid]).get(tid, "NA")
        except Exception:
            name = "NA"
        rows.append(
            [str(tid), name, file_rank]
            + ["0.000000"] * n_existing
            + [f"{abund:.6f}"]
        )
        print(f"[info] added new row for ZYMO taxid {tid} ({name})",
              file=sys.stderr)

    out_path = args.output or args.input
    with out_path.open("w") as fh:
        fh.write("\t".join(new_header) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")

    print(f"[info] wrote {out_path} "
          f"({len(matched)}/{len(zymo)} ZYMO taxa matched existing rows)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
