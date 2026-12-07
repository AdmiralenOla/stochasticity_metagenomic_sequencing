#!/usr/bin/env python
"""
Remove contaminant taxa from unified abundance tables.

A taxon is flagged as a contaminant based on its abundance in the negative
controls listed in ``--negative-samples``:

  --negative-mode any  (default) — taxon flagged if abundance ≥ threshold in
                                   AT LEAST ONE negative control.  Aggressive
                                   MetaAir-style decontamination.
  --negative-mode all            — taxon flagged only if abundance ≥ threshold
                                   in EVERY negative control.  Stricter; keeps
                                   taxa that appear in only some negatives.

Identification is done per tool at species level; the same contaminant species
are then subtracted from all higher-rank tables belonging to that tool.

Output: a mirror of the input directory structure under ``--output-dir`` with
21 decontaminated TSVs plus a ``contaminant_species_list.txt`` summary.

Alternative mode: ``--taxid-list FILE`` supplies an explicit list of taxids
(one per line; blanks and ``#``-comments ignored) to remove.  In this mode the
negative-control identification step is skipped entirely; ``--threshold``,
``--negative-samples``, ``--negative-mode`` and ``--min-abundance`` are
ignored.  The listed taxids are treated as species; they are dropped from
each tool's species TSV and their abundances are subtracted from the matching
ancestor rows in higher-rank TSVs, then every column is renormalised to 100%.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

from ete3 import NCBITaxa

warnings.filterwarnings("error")

ncbi = NCBITaxa()

TOOLS = ("kraken_bracken", "kraken", "sylph", "metaphlan")
RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")

# Map NCBI rank strings to the canonical rank names used in filenames.
# NCBI uses "superkingdom" in older dumps; our files use "domain".
RANK_ALIAS = {"superkingdom": "domain"}


def read_tsv(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    """Return (header_fields, sample_names, data_rows).

    Each data_row is a list of strings: [taxid, scientific_name, rank, val1, ...].
    sample_names are the column headers after taxid/scientific_name/rank.
    """
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        sample_names = header[3:]
        rows = []
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            rows.append(line.split("\t"))
    return header, sample_names, rows


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")


def get_ancestor_at_rank(taxid: int, target_rank: str) -> int | None:
    """Return the ancestor taxid at *target_rank*, or None."""
    try:
        lineage = ncbi.get_lineage(taxid)
    except UserWarning as e:
        m = re.match(r"taxid (\d+) was translated into (\d+)", str(e))
        if m:
            taxid = int(m[2])
            try:
                lineage = ncbi.get_lineage(taxid)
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


def load_taxid_list(path: Path) -> set[int]:
    """Parse a plaintext taxid-per-line file (blanks / '#'-comments ignored)."""
    taxids: set[int] = set()
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            taxids.add(int(line))
        except ValueError:
            print(f"[warn] {path.name}: could not parse '{line}' as int; skipping",
                  file=sys.stderr)
    return taxids


def contaminants_from_taxid_list(
    species_tsv: Path,
    taxids: set[int],
) -> list[dict]:
    """Build the same contaminants list shape produced by identify_contaminants,
    but from an explicit set of taxids.  Only taxids actually present in the
    species TSV are returned; missing ones are silently dropped (they may
    simply not have been detected by this tool)."""
    _, _, rows = read_tsv(species_tsv)
    out: list[dict] = []
    for row in rows:
        taxid = int(row[0])
        if taxid == -1 or taxid not in taxids:
            continue
        out.append({
            "taxid": taxid,
            "name": row[1],
            "rank": row[2],
            "neg_abundance": float("nan"),
            "neg_abundances_per_sample": [],
            "abundances": [float(v) for v in row[3:]],
        })
    return out


def identify_contaminants(
    species_tsv: Path,
    neg_samples: list[str],
    threshold: float,
    mode: str = "any",
) -> list[dict]:
    """Return list of contaminant species dicts from species-level TSV.

    ``mode`` controls how the per-negative abundances are aggregated:
      - ``any``: flag if abundance in AT LEAST ONE negative ≥ threshold
                 (i.e. compare ``max`` of negatives to threshold).
      - ``all``: flag only if abundance in EVERY negative ≥ threshold
                 (i.e. compare ``min`` of negatives to threshold).
    """
    if mode not in ("any", "all"):
        raise ValueError(f"mode must be 'any' or 'all', got {mode!r}")

    header, sample_names, rows = read_tsv(species_tsv)
    neg_indices: list[int] = []
    for ns in neg_samples:
        if ns in sample_names:
            neg_indices.append(sample_names.index(ns))
        else:
            print(
                f"[warn] {species_tsv.name}: negative sample '{ns}' "
                f"not found in columns; ignoring",
                file=sys.stderr,
            )
    if not neg_indices:
        print(
            f"[warn] {species_tsv.name}: none of the negative samples found; skipping",
            file=sys.stderr,
        )
        return []

    aggregator = max if mode == "any" else min

    contaminants = []
    for row in rows:
        taxid = int(row[0])
        if taxid == -1:
            continue
        neg_vals = [float(row[3 + i]) for i in neg_indices]
        neg_val = aggregator(neg_vals)
        if neg_val >= threshold:
            contaminants.append(
                {
                    "taxid": taxid,
                    "name": row[1],
                    "rank": row[2],
                    "neg_abundance": neg_val,
                    "neg_abundances_per_sample": neg_vals,
                    # species-level abundances across all samples (floats)
                    "abundances": [float(v) for v in row[3:]],
                }
            )
    return contaminants


def build_ancestor_subtraction_map(
    contaminants: list[dict],
    target_rank: str,
    n_samples: int,
) -> dict[int, list[float]]:
    """For a given higher rank, sum contaminant species abundances per ancestor.

    Returns {ancestor_taxid: [sum_sample_0, sum_sample_1, ...]}.
    """
    sub_map: dict[int, list[float]] = defaultdict(lambda: [0.0] * n_samples)
    for c in contaminants:
        ancestor = get_ancestor_at_rank(c["taxid"], target_rank)
        if ancestor is None:
            continue
        for i, val in enumerate(c["abundances"]):
            sub_map[ancestor][i] += val
    return dict(sub_map)


def decontaminate_rank_file(
    input_path: Path,
    output_path: Path,
    rank: str,
    contaminant_taxids: set[int],
    contaminants: list[dict],
    n_samples: int,
    min_abundance: float = 0.0,
) -> None:
    """Decontaminate a single rank file and write output."""
    header, sample_names, rows = read_tsv(input_path)

    if rank == "species":
        # Simply remove contaminant rows
        rows = [r for r in rows if int(r[0]) not in contaminant_taxids]
    else:
        # Subtract contaminant abundances from ancestor rows
        sub_map = build_ancestor_subtraction_map(contaminants, rank, n_samples)
        new_rows = []
        for row in rows:
            taxid = int(row[0])
            if taxid in sub_map:
                vals = [float(v) for v in row[3:]]
                vals = [max(0.0, v - s) for v, s in zip(vals, sub_map[taxid])]
                # Drop row if all sample values are essentially zero
                if all(v < 1e-6 for v in vals):
                    continue
                row = row[:3] + [f"{v:.6f}" for v in vals]
            new_rows.append(row)
        rows = new_rows

    # Drop taxa below min_abundance in every sample (keep UNCLASSIFIED row)
    if min_abundance > 0:
        rows = [
            r for r in rows
            if int(r[0]) == -1
            or max(float(v) for v in r[3:]) >= min_abundance
        ]

    # Renormalize each sample column to sum to 100%
    n_cols = len(sample_names)
    col_sums = [0.0] * n_cols
    for row in rows:
        for i in range(n_cols):
            col_sums[i] += float(row[3 + i])

    for row in rows:
        for i in range(n_cols):
            if col_sums[i] > 0:
                row[3 + i] = f"{float(row[3 + i]) / col_sums[i] * 100.0:.6f}"
            else:
                row[3 + i] = "0.000000"

    write_tsv(output_path, header, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV"
        ),
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/DECONTAMINATED"
        ),
    )
    ap.add_argument(
        "--negative-samples",
        nargs="+",
        default=["95-SEA-C20", "32-TRJE-N1"],
        help="One or more negative-control sample IDs (default: 95-SEA-C20 32-TRJE-N1).",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Minimum %% abundance in the negative sample to flag as contaminant.",
    )
    ap.add_argument(
        "--negative-mode",
        choices=("any", "all"),
        default="any",
        help="'any' (default): flag if ≥ threshold in at least one negative. "
             "'all': flag only if ≥ threshold in every negative (stricter).",
    )
    ap.add_argument(
        "--min-abundance",
        type=float,
        default=0.01,
        help="Drop taxa whose abundance is below this %% in ALL samples (default 0.01).",
    )
    ap.add_argument(
        "--taxid-list",
        type=Path,
        default=None,
        help="Plaintext file of taxids (one per line) to remove.  When set, the "
             "negative-control identification is skipped and --threshold, "
             "--negative-samples, --negative-mode and --min-abundance are ignored.",
    )
    args = ap.parse_args()

    explicit_taxids: set[int] | None = None
    if args.taxid_list is not None:
        if not args.taxid_list.exists():
            print(f"[error] --taxid-list file not found: {args.taxid_list}",
                  file=sys.stderr)
            sys.exit(1)
        explicit_taxids = load_taxid_list(args.taxid_list)
        print(f"[info] --taxid-list: {len(explicit_taxids)} taxids loaded from "
              f"{args.taxid_list}", file=sys.stderr)
        # In explicit-list mode, suppress the per-sample abundance cutoff so
        # only the listed taxids are touched.
        args.min_abundance = 0.0

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_contaminants: dict[str, list[dict]] = {}

    for tool in TOOLS:
        species_path = args.input_dir / f"{tool}_species.tsv"
        if not species_path.exists():
            print(f"[warn] {species_path} not found; skipping {tool}", file=sys.stderr)
            continue

        if explicit_taxids is not None:
            contaminants = contaminants_from_taxid_list(
                species_path, explicit_taxids,
            )
        else:
            contaminants = identify_contaminants(
                species_path, args.negative_samples, args.threshold,
                mode=args.negative_mode,
            )
        all_contaminants[tool] = contaminants
        contaminant_taxids = {c["taxid"] for c in contaminants}

        print(
            f"[info] {tool}: {len(contaminants)} contaminant species identified",
            file=sys.stderr,
        )
        if explicit_taxids is not None:
            for c in sorted(contaminants, key=lambda x: x["taxid"]):
                print(
                    f"       taxid {c['taxid']:>10}  {c['name']}",
                    file=sys.stderr,
                )
        else:
            for c in sorted(contaminants, key=lambda x: -x["neg_abundance"]):
                print(
                    f"       taxid {c['taxid']:>10}  {c['neg_abundance']:7.3f}%  {c['name']}",
                    file=sys.stderr,
                )

        # Read the species file once to get n_samples
        _, sample_names, _ = read_tsv(species_path)
        n_samples = len(sample_names)

        for rank in RANKS:
            in_path = args.input_dir / f"{tool}_{rank}.tsv"
            out_path = args.output_dir / f"{tool}_{rank}.tsv"
            if not in_path.exists():
                print(f"[warn] {in_path} not found; skipping", file=sys.stderr)
                continue
            decontaminate_rank_file(
                in_path, out_path, rank, contaminant_taxids, contaminants,
                n_samples, min_abundance=args.min_abundance,
            )
            print(f"[info] wrote {out_path.name}", file=sys.stderr)

    # Write contaminant summary
    summary_path = args.output_dir / "contaminant_species_list.txt"
    with summary_path.open("w") as fh:
        if explicit_taxids is not None:
            fh.write(
                f"# Contaminant species (explicit list from {args.taxid_list})\n"
            )
            fh.write(f"# {len(explicit_taxids)} taxids supplied\n")
        else:
            neg_str = ", ".join(args.negative_samples)
            quantifier = "all of" if args.negative_mode == "all" else "any of"
            fh.write(
                f"# Contaminant species (>={args.threshold}% in {quantifier}: {neg_str})\n"
            )
            fh.write(f"# Mode: --negative-mode {args.negative_mode}\n")
        fh.write(f"# Generated by decontaminate_unified_tsv.py\n\n")
        for tool, contaminants in all_contaminants.items():
            fh.write(f"## {tool} ({len(contaminants)} species)\n")
            sort_key = (
                (lambda x: x["taxid"]) if explicit_taxids is not None
                else (lambda x: -x["neg_abundance"])
            )
            for c in sorted(contaminants, key=sort_key):
                if explicit_taxids is not None:
                    fh.write(f"  taxid {c['taxid']}\t{c['name']}\n")
                else:
                    fh.write(
                        f"  taxid {c['taxid']}\t{c['neg_abundance']:.6f}%\t{c['name']}\n"
                    )
            fh.write("\n")
    print(f"[info] wrote {summary_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
