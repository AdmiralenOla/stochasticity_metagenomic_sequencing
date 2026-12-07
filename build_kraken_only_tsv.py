#!/usr/bin/env python3
"""
Build Kraken-only unified abundance TSVs from a directory of Kraken2 reports.

This is a path-parameterised variant of ``build_unified_tsv.py`` used for
subsampled runs (rarefaction analyses) where only Kraken2 output exists.
No Bracken, MetaPhlAn or Sylph paths.

Uses raw Kraken2 clade counts at every rank (species included) — i.e.
equivalent to ``build_unified_tsv.py --species-source kraken`` but limited
to Kraken and reading reports from an arbitrary directory / filename glob.

All taxonomy parsing, ``.k2rep`` parsing and TSV writing is imported from
``build_unified_tsv`` so there is one source of truth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_unified_tsv import (
    EXCLUDE_SAMPLES,
    RANKS,
    parse_k2rep,
    rank_of,
    resolve_taxid,
    sample_id_from_stem,
    write_table,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kraken-dir", type=Path, required=True,
                    help="Directory of Kraken2 report files.")
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="Where {output_prefix}_{rank}.tsv is written.")
    ap.add_argument("--report-glob", type=str, default="*.kraken2.report",
                    help="Glob pattern for report files. "
                         "Rarefied runs use '*.kraken2.report'; the primary "
                         "Kraken2/CORE-nt run uses '*.k2rep'.")
    ap.add_argument("--output-prefix", type=str, default="kraken",
                    help="Filename stem prefix; default 'kraken' produces "
                         "e.g. kraken_species.tsv.")
    args = ap.parse_args()

    if not args.kraken_dir.is_dir():
        print(f"[error] --kraken-dir does not exist: {args.kraken_dir}",
              file=sys.stderr)
        sys.exit(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Build the per-sample work list.
    entries: list[tuple[str, Path]] = []
    for path in sorted(args.kraken_dir.glob(args.report_glob)):
        # Strip trailing ".kraken2" if present so the stem reduces to the
        # sample stem the SAMPLE_RE regex expects.
        stem = path.name
        for suffix in (".kraken2.report", ".k2rep", ".report"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        try:
            sample = sample_id_from_stem(stem)
        except ValueError as e:
            print(f"[warn] {path.name}: {e}; skipping", file=sys.stderr)
            continue
        if sample in EXCLUDE_SAMPLES:
            continue
        entries.append((sample, path))

    if not entries:
        print(f"[error] no reports matched {args.kraken_dir}/{args.report_glob}",
              file=sys.stderr)
        sys.exit(1)
    print(f"[kraken] {len(entries)} samples from {args.kraken_dir}",
          file=sys.stderr)

    # Compute per-rank per-sample tables.
    tables: dict[str, dict[str, dict[int, float]]] = {r: {} for r in RANKS}
    unclass: dict[str, dict[str, float]] = {r: {} for r in RANKS}

    for sample, k2rep in entries:
        unclassified_reads, total_reads, k2rows = parse_k2rep(k2rep)
        if total_reads == 0:
            print(f"[warn] {sample}: total_reads == 0; skipping", file=sys.stderr)
            continue
        for rank in RANKS:
            rank_pct: dict[int, float] = {}
            for tid_raw, reads_clade in k2rows:
                tid = resolve_taxid(tid_raw)
                if tid is None:
                    continue
                if rank_of.get(tid) != rank:
                    continue
                pct = reads_clade / total_reads * 100.0
                rank_pct[tid] = rank_pct.get(tid, 0.0) + pct
            tables[rank][sample] = rank_pct
            unclass[rank][sample] = max(0.0, 100.0 - sum(rank_pct.values()))

    # Canonical sample list (union across ranks), sorted by leading run number.
    all_samples: set[str] = set()
    for r in RANKS:
        all_samples.update(tables[r].keys())
    all_samples -= EXCLUDE_SAMPLES
    samples = sorted(all_samples, key=lambda s: int(s.split("-", 1)[0]))

    for r in RANKS:
        out_path = args.output_dir / f"{args.output_prefix}_{r}.tsv"
        write_table(out_path, tables[r], unclass[r], r, samples)
        print(f"[write] {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
