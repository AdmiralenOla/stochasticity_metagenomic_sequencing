#!/usr/bin/env python
"""
Remove contaminant species flagged by the R ``decontam`` package from the
species-level unified abundance TSVs of all four tools (kraken_bracken,
kraken, sylph, metaphlan).

Per tool, takes a contaminants TSV that came out of decontam's
``isContaminant()`` (re-exported with rownames promoted to a ``taxid``
column).  Only the ``taxid`` and ``contaminant`` columns are read; any
other decontam output columns (freq, prev, p, …) are ignored.  Rows with
``contaminant == TRUE`` are removed from the species TSV, and the
abundance they contributed is *added to the UNCLASSIFIED row* (taxid −1)
in the same sample column — so each column still sums to its original
total (no renormalisation step, no inflation of the surviving signal).

Higher-rank tables (genus, family, …) are NOT touched.  Re-run with a
different output dir for each decontam parameter combination.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOLS = ("kraken_bracken", "kraken", "sylph", "metaphlan")


# ── TSV I/O (same shape as decontaminate_unified_tsv.py) ────────────


def read_tsv(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    """Return (header, sample_names, data_rows)."""
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        sample_names = header[3:]
        rows = [line.rstrip("\n").split("\t") for line in fh if line.strip()]
    return header, sample_names, rows


def write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")


# ── contaminants TSV parsing ────────────────────────────────────────


def parse_tool_path_tokens(tokens: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for t in tokens:
        if "=" not in t:
            print(f"[error] expected TOOL=PATH token: {t!r}", file=sys.stderr)
            sys.exit(1)
        tool, path = t.split("=", 1)
        if tool not in TOOLS:
            print(
                f"[error] unknown tool {tool!r}; expected one of {TOOLS}",
                file=sys.stderr,
            )
            sys.exit(1)
        out[tool] = Path(path)
    return out


def read_contaminants(path: Path) -> set[int]:
    """Return the set of taxids whose contaminant column is TRUE.

    Tolerates floats in the taxid column (R/readr coerces them on round-trip).
    """
    taxids: set[int] = set()
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if "taxid" not in header or "contaminant" not in header:
            raise ValueError(
                f"{path}: missing required columns 'taxid' and/or 'contaminant'; "
                f"got {header}"
            )
        tid_idx = header.index("taxid")
        con_idx = header.index("contaminant")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(tid_idx, con_idx):
                continue
            if parts[con_idx].strip().upper() != "TRUE":
                continue
            try:
                taxids.add(int(float(parts[tid_idx])))
            except ValueError:
                continue
    return taxids


# ── core operation ──────────────────────────────────────────────────


def reroute_to_unclassified(
    rows: list[list[str]],
    contaminant_taxids: set[int],
    n_samples: int,
) -> tuple[list[list[str]], list[float]]:
    """Drop contaminant rows; add their abundances to the UNCLASSIFIED row.

    Returns (new_rows, per_sample_removed_totals).  Column sums are unchanged
    because the moved mass lands in the UNCLASSIFIED bin.
    """
    removed_per_sample = [0.0] * n_samples
    new_rows: list[list[str]] = []
    unclassified_row: list[str] | None = None

    for row in rows:
        try:
            taxid = int(row[0])
        except ValueError:
            new_rows.append(row)
            continue

        if taxid == -1:
            unclassified_row = list(row)  # copy
            continue
        if taxid in contaminant_taxids:
            for i in range(n_samples):
                removed_per_sample[i] += float(row[3 + i])
            continue
        new_rows.append(row)

    if unclassified_row is None:
        unclassified_row = (
            ["-1", "UNCLASSIFIED", "no rank"]
            + [f"{v:.6f}" for v in removed_per_sample]
        )
    else:
        for i in range(n_samples):
            current = float(unclassified_row[3 + i])
            unclassified_row[3 + i] = f"{current + removed_per_sample[i]:.6f}"

    # Keep UNCLASSIFIED at the top, matching the convention in the
    # non-decontaminated unified TSVs.
    new_rows.insert(0, unclassified_row)
    return new_rows, removed_per_sample


# ── CLI ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/NON_DECONTAMINATED"
        ),
        help="Directory with the non-decontaminated species TSVs "
             "({tool}_species.tsv).",
    )
    ap.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory to write the decontaminated species TSVs.  Pick a "
             "name that encodes the decontam parameter combination, e.g. "
             "'UNIFIED_TSV/DECONTAM_combined_threshold0.1/'.",
    )
    ap.add_argument(
        "--contaminants", nargs="+", required=True,
        metavar="TOOL=PATH",
        help="One token per tool, e.g. "
             "'kraken_bracken=...kb.tsv kraken=...k.tsv "
             "sylph=...sylph.tsv metaphlan=...mp.tsv'.  Each TSV must have "
             "'taxid' and 'contaminant' columns (decontam isContaminant() "
             "output with rownames promoted).",
    )
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    contam_paths = parse_tool_path_tokens(args.contaminants)

    summary_lines = [
        f"# Decontam contaminants applied to species-level unified TSVs.\n",
        f"# Input dir:  {args.input_dir}\n",
        f"# Output dir: {args.output_dir}\n\n",
    ]

    for tool in TOOLS:
        if tool not in contam_paths:
            print(f"[warn] no contaminants TSV for {tool}; skipping",
                  file=sys.stderr)
            continue

        species_path = args.input_dir / f"{tool}_species.tsv"
        if not species_path.exists():
            print(f"[warn] {species_path} not found; skipping {tool}",
                  file=sys.stderr)
            continue

        contam_taxids = read_contaminants(contam_paths[tool])
        header, sample_names, rows = read_tsv(species_path)
        new_rows, removed_per_sample = reroute_to_unclassified(
            rows, contam_taxids, len(sample_names)
        )

        out_path = args.output_dir / f"{tool}_species.tsv"
        write_tsv(out_path, header, new_rows)

        print(
            f"[info] {tool}: {len(contam_taxids)} flagged contaminant taxids, "
            f"removed {sum(removed_per_sample):.2f}% of summed signal across "
            f"{len(sample_names)} samples → {out_path.name}",
            file=sys.stderr,
        )

        summary_lines.append(f"## {tool}\n")
        summary_lines.append(f"contaminants_source: {contam_paths[tool]}\n")
        summary_lines.append(f"n_contaminant_taxids: {len(contam_taxids)}\n")
        summary_lines.append(
            f"removed_pct_summed_across_samples: {sum(removed_per_sample):.4f}\n"
        )
        summary_lines.append("per_sample_pct_removed:\n")
        for s, r in zip(sample_names, removed_per_sample):
            summary_lines.append(f"  {s}\t{r:.4f}\n")
        summary_lines.append("\n")

    summary_path = args.output_dir / "decontam_application_summary.txt"
    summary_path.write_text("".join(summary_lines))
    print(f"[info] wrote {summary_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
