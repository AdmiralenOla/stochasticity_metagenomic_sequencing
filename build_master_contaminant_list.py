#!/usr/bin/env python
"""
Build a master contaminant table from every per-method/per-tool contaminant
list in CONTAMINANT_LISTS.

Output: one row per (taxid, tool); columns:

    taxid  scientific_name  tool  any  all  prev  freq  comb  min

The six method columns are binary (0/1): 1 means that taxid was flagged as
a contaminant by the (tool, method) combination this row encodes.  "tool"
identifies which tool, the column header identifies which method.

Sources combined:
- {any,all}_contaminant_species_list.txt   ← decontaminate_unified_tsv.py
- {tool}_{method}_contaminants.tsv         ← decontam (R) via apply_decontam_results.py

Tools:   kraken_bracken, kraken, metaphlan, sylph
Methods: any, all      (negative-mode, decontaminate_unified_tsv.py)
         prev, freq, comb, min  (decontam, R)
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


TOOLS = ("kraken_bracken", "kraken", "metaphlan", "sylph")

# Map decontam method (filename) → short column name in output.
DECONTAM_METHODS = {
    "prevalence": "prev",
    "frequency":  "freq",
    "combined":   "comb",
    "minimum":    "min",
}

METHOD_COLUMNS = ["any", "all", "prev", "freq", "comb", "min"]


# ── parsers ─────────────────────────────────────────────────────────


def parse_plaintext_list(
    path: Path,
) -> dict[str, dict[int, str]]:
    """Parse a {any,all}_contaminant_species_list.txt.

    Format is sections of "## <tool> (N species)" headings followed by
    "  taxid NNN\\tX.XXX%\\tScientific Name" lines.

    Returns ``{tool: {taxid: name}}``.
    """
    out: dict[str, dict[int, str]] = defaultdict(dict)
    current_tool: str | None = None
    for line in path.read_text().splitlines():
        stripped = line.rstrip()
        if not stripped:
            continue
        if stripped.startswith("##"):
            m = re.match(r"^##\s+(\S+)", stripped)
            if m:
                current_tool = m.group(1)
            continue
        if stripped.startswith("#"):
            continue
        if current_tool is None:
            continue
        # "  taxid NNN\tX.XXX%\tName" — split on tab.
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        m = re.match(r"\s*taxid\s+(\d+)\s*$", parts[0])
        if not m:
            continue
        tid = int(m.group(1))
        name = parts[2].strip()
        out[current_tool][tid] = name
    return out


def parse_decontam_tsv(path: Path) -> set[int]:
    """Return the set of taxids whose ``contaminant`` column is TRUE.

    Tolerates float-formatted taxids (R/readr round-trip artefact).
    """
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    if "taxid" not in df.columns or "contaminant" not in df.columns:
        return set()
    df = df[df["contaminant"].astype(str).str.upper() == "TRUE"]
    taxids: set[int] = set()
    for raw in df["taxid"]:
        if pd.isna(raw):
            continue
        try:
            taxids.add(int(float(raw)))
        except (ValueError, TypeError):
            continue
    return taxids


def extract_tool_method(path: Path) -> tuple[str, str] | None:
    """Parse '{tool}_{method}_contaminants.tsv' → (tool, decontam_method)."""
    stem = path.stem
    if not stem.endswith("_contaminants"):
        return None
    stem = stem[:-len("_contaminants")]
    for method in DECONTAM_METHODS:
        suffix = f"_{method}"
        if stem.endswith(suffix):
            tool = stem[:-len(suffix)]
            if tool in TOOLS:
                return tool, method
    return None


def build_name_lookup(unified_dir: Path) -> dict[int, str]:
    """Build a taxid→scientific_name dict from the {tool}_species.tsv files.

    Useful for filling in names for taxids that only appear in the decontam
    TSVs (which don't carry names).
    """
    names: dict[int, str] = {}
    for tool in TOOLS:
        path = unified_dir / f"{tool}_species.tsv"
        if not path.exists():
            continue
        try:
            df = pd.read_csv(
                path, sep="\t",
                dtype={"taxid": str},
                usecols=["taxid", "scientific_name"],
            )
        except Exception as e:
            print(f"[warn] could not read {path.name}: {e}", file=sys.stderr)
            continue
        for tid_raw, nm in zip(df["taxid"], df["scientific_name"]):
            try:
                tid = int(tid_raw)
            except (ValueError, TypeError):
                continue
            if tid == -1:
                continue
            if pd.notna(nm) and tid not in names:
                names[tid] = str(nm)
    return names


# ── main ────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--contaminant-lists-dir", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/CONTAMINANT_LISTS"
        ),
    )
    ap.add_argument(
        "--name-source-dir", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/NON_DECONTAMINATED"
        ),
        help="Directory holding {tool}_species.tsv files used to look up "
             "scientific names for taxids that only appear in decontam TSVs.",
    )
    ap.add_argument(
        "--output", type=Path, required=True,
        help="Output TSV path.",
    )
    args = ap.parse_args()

    # flags: {(taxid, tool): set of method codes}
    flags: dict[tuple[int, str], set[str]] = defaultdict(set)
    names_from_plaintext: dict[int, str] = {}

    # ── any / all plaintext lists ──
    for method_label, fname in (
        ("any", "any_contaminant_species_list.txt"),
        ("all", "all_contaminant_species_list.txt"),
    ):
        path = args.contaminant_lists_dir / fname
        if not path.exists():
            print(f"[warn] {path.name} not found", file=sys.stderr)
            continue
        parsed = parse_plaintext_list(path)
        total = 0
        for tool, tid_to_name in parsed.items():
            if tool not in TOOLS:
                print(f"[warn] {path.name}: unknown tool '{tool}' — skipping",
                      file=sys.stderr)
                continue
            for tid, nm in tid_to_name.items():
                flags[(tid, tool)].add(method_label)
                names_from_plaintext.setdefault(tid, nm)
                total += 1
        print(f"[info] {fname}: {total} flagged (taxid, tool) entries",
              file=sys.stderr)

    # ── decontam TSVs ──
    for path in sorted(args.contaminant_lists_dir.glob("*_contaminants.tsv")):
        parsed = extract_tool_method(path)
        if parsed is None:
            print(f"[warn] couldn't parse tool/method from {path.name}; skipping",
                  file=sys.stderr)
            continue
        tool, method_full = parsed
        method_short = DECONTAM_METHODS[method_full]
        taxids = parse_decontam_tsv(path)
        for tid in taxids:
            flags[(tid, tool)].add(method_short)
        print(f"[info] {path.name}: {len(taxids)} flagged taxids "
              f"({tool}, {method_full})", file=sys.stderr)

    if not flags:
        print("[error] no flagged contaminants found anywhere; aborting",
              file=sys.stderr)
        sys.exit(1)

    # ── names ──
    names_lookup = build_name_lookup(args.name_source_dir)
    print(f"[info] taxid→name lookup: {len(names_lookup)} taxids "
          f"from {args.name_source_dir}", file=sys.stderr)

    # ── assemble ──
    rows: list[dict] = []
    # Sort by taxid first, then by the TOOLS order for predictable output.
    tool_order = {t: i for i, t in enumerate(TOOLS)}
    keys = sorted(flags.keys(), key=lambda k: (k[0], tool_order.get(k[1], 99)))
    for tid, tool in keys:
        name = names_from_plaintext.get(tid) or names_lookup.get(tid, "")
        row = {
            "taxid":            tid,
            "scientific_name":  name,
            "tool":             tool,
        }
        for col in METHOD_COLUMNS:
            row[col] = 1 if col in flags[(tid, tool)] else 0
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df = out_df[["taxid", "scientific_name", "tool"] + METHOD_COLUMNS]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, sep="\t", index=False)

    n_taxids = out_df["taxid"].nunique()
    print(
        f"[info] wrote {args.output}  "
        f"({len(out_df):,} (taxid, tool) rows; {n_taxids:,} unique taxids)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
