#!/usr/bin/env python
"""
Score decontamination methods by sensitivity and specificity using only the
four control samples.

  Sensitivity = median across negative controls of
                (1 − sum_of_surviving_non-UNCLASSIFIED_signal /
                     sum_of_non-UNCLASSIFIED_signal_in_reference)  × 100.
                100 % = every classified read in the negative was removed.

  Specificity = median across positive controls of
                (#Zymo species still present in decon /
                 #Zymo species present in the non-decontaminated reference) × 100.
                Denominator is per-tool, so a tool that simply can't resolve
                a Zymo species pre-decontamination isn't penalised by it.

Reference for both metrics is the non-decontaminated unified TSV (taken from
``--reference-dir``).  "Surviving" abundance is looked up in the reference,
which makes the metric work uniformly for both decontamination styles
(renormalised in decontaminate_unified_tsv.py, UNCLASSIFIED-rerouted in
apply_decontam_results.py).

One TSV row per (method, tool); also includes per-sample values.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

TOOLS = ("kraken_bracken", "kraken", "sylph", "metaphlan")
DEFAULT_NEGATIVES = ("32-TRJE-N1", "95-SEA-C20")
DEFAULT_POSITIVES = ("41-KEY-P1", "96-SEA-C27")


# ── TSV helpers ─────────────────────────────────────────────────────


def parse_tsv_to_dict(
    path: Path,
) -> tuple[list[str], dict[int, list[float]]]:
    """Return (sample_names, {taxid: [abundance_per_sample]})."""
    with path.open() as fh:
        header = fh.readline().rstrip("\n").split("\t")
        sample_names = header[3:]
        taxid_to_abundance: dict[int, list[float]] = {}
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            try:
                tid = int(parts[0])
            except ValueError:
                continue
            taxid_to_abundance[tid] = [float(v) for v in parts[3:]]
    return sample_names, taxid_to_abundance


def find_sample_index(sample_names: list[str], sample_id: str) -> int | None:
    if sample_id in sample_names:
        return sample_names.index(sample_id)
    matches = [i for i, n in enumerate(sample_names) if sample_id in n]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(
            f"[warn] multiple columns match '{sample_id}'; using first",
            file=sys.stderr,
        )
        return matches[0]
    return None


def read_zymo_taxids(path: Path) -> set[int]:
    """Return the set of species taxids in ZYMO_STD.tsv (excluding -1)."""
    taxids: set[int] = set()
    with path.open() as fh:
        fh.readline()  # header
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if not parts:
                continue
            try:
                tid = int(parts[0])
            except ValueError:
                continue
            if tid != -1:
                taxids.add(tid)
    return taxids


# ── metrics ─────────────────────────────────────────────────────────


def compute_metrics(
    ref_samples: list[str], ref: dict[int, list[float]],
    decon_samples: list[str], decon: dict[int, list[float]],
    negative_samples: list[str], positive_samples: list[str],
    zymo_taxids: set[int],
) -> dict:
    ref_non_unc = set(ref.keys()) - {-1}
    decon_non_unc = set(decon.keys()) - {-1}
    surviving_taxids = ref_non_unc & decon_non_unc

    # Sensitivity per negative sample (signal-based).
    per_neg: dict[str, float] = {}
    for neg in negative_samples:
        ref_idx = find_sample_index(ref_samples, neg)
        if ref_idx is None:
            continue
        total = sum(ref[t][ref_idx] for t in ref_non_unc)
        if total <= 0:
            continue
        surviving = sum(ref[t][ref_idx] for t in surviving_taxids)
        per_neg[neg] = (1.0 - surviving / total) * 100.0

    # Specificity per positive sample (Zymo-presence-based).
    per_pos: dict[str, float] = {}
    for pos in positive_samples:
        ref_idx = find_sample_index(ref_samples, pos)
        if ref_idx is None:
            continue
        zymo_in_ref = {
            t for t in (zymo_taxids & ref_non_unc) if ref[t][ref_idx] > 0
        }
        if not zymo_in_ref:
            # Tool can't see any Zymo species — specificity undefined.
            per_pos[pos] = math.nan
            continue
        decon_idx = find_sample_index(decon_samples, pos)
        if decon_idx is None:
            zymo_in_decon: set[int] = set()
        else:
            zymo_in_decon = {
                t for t in zymo_in_ref
                if t in decon and decon[t][decon_idx] > 0
            }
        per_pos[pos] = len(zymo_in_decon) / len(zymo_in_ref) * 100.0

    sens_values = [v for v in per_neg.values() if not math.isnan(v)]
    spec_values = [v for v in per_pos.values() if not math.isnan(v)]
    return {
        "median_sensitivity_pct": (
            statistics.median(sens_values) if sens_values else math.nan
        ),
        "median_specificity_pct": (
            statistics.median(spec_values) if spec_values else math.nan
        ),
        "per_negative": per_neg,
        "per_positive": per_pos,
    }


# ── output formatting ───────────────────────────────────────────────


def fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "NA"
        return f"{v:.4f}"
    return str(v)


# ── CLI ─────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--reference-dir", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/NON_DECONTAMINATED"
        ),
        help="Directory with non-decontaminated {tool}_species.tsv files.",
    )
    ap.add_argument(
        "--decon-dirs", type=Path, nargs="+", required=True,
        help="One or more decontamination output directories.  Each "
             "directory's basename becomes the method label.",
    )
    ap.add_argument(
        "--zymo-std", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/UNIFIED_TSV/ZYMO_STD.tsv"
        ),
        help="Ground-truth ZYMO_STD.tsv.",
    )
    ap.add_argument(
        "--negative-samples", nargs="+", default=list(DEFAULT_NEGATIVES),
        help="Negative-control sample IDs (default: 32-TRJE-N1 95-SEA-C20).",
    )
    ap.add_argument(
        "--positive-samples", nargs="+", default=list(DEFAULT_POSITIVES),
        help="Positive-control sample IDs (default: 41-KEY-P1 96-SEA-C27).",
    )
    ap.add_argument(
        "--tools", nargs="+", default=list(TOOLS), choices=list(TOOLS),
        help="Restrict to specific tools (default: all four).",
    )
    ap.add_argument(
        "--include-reference-row", action="store_true",
        help="Include a 'None' row scoring the reference against itself "
             "(sensitivity 0, specificity 100) as a sanity-check baseline.",
    )
    ap.add_argument(
        "--output", type=Path, required=True,
        help="Output TSV — one row per (method, tool).",
    )
    args = ap.parse_args()

    zymo_taxids = read_zymo_taxids(args.zymo_std)
    print(f"[info] ZYMO_STD: {len(zymo_taxids)} species taxids",
          file=sys.stderr)

    # Cache reference TSVs once per tool to avoid re-parsing for every method.
    ref_cache: dict[str, tuple[list[str], dict[int, list[float]]]] = {}
    for tool in args.tools:
        ref_path = args.reference_dir / f"{tool}_species.tsv"
        if not ref_path.exists():
            print(f"[warn] {ref_path} not found; tool '{tool}' will be skipped",
                  file=sys.stderr)
            continue
        ref_cache[tool] = parse_tsv_to_dict(ref_path)

    methods: list[tuple[str, Path]] = []
    if args.include_reference_row:
        methods.append(("None", args.reference_dir))
    for d in args.decon_dirs:
        methods.append((d.name, d))

    cols = ["method", "tool", "median_sensitivity_pct", "median_specificity_pct"]
    cols.extend(f"sensitivity_{n}" for n in args.negative_samples)
    cols.extend(f"specificity_{p}" for p in args.positive_samples)

    rows: list[dict] = []
    for method_name, method_dir in methods:
        for tool in args.tools:
            if tool not in ref_cache:
                continue
            decon_path = method_dir / f"{tool}_species.tsv"
            if not decon_path.exists():
                print(f"[warn] {decon_path} not found; skipping "
                      f"{method_name}/{tool}", file=sys.stderr)
                continue

            decon_samples, decon = parse_tsv_to_dict(decon_path)
            ref_samples, ref = ref_cache[tool]

            metrics = compute_metrics(
                ref_samples, ref, decon_samples, decon,
                args.negative_samples, args.positive_samples,
                zymo_taxids,
            )

            row = {
                "method": method_name,
                "tool": tool,
                "median_sensitivity_pct": metrics["median_sensitivity_pct"],
                "median_specificity_pct": metrics["median_specificity_pct"],
            }
            for n in args.negative_samples:
                row[f"sensitivity_{n}"] = metrics["per_negative"].get(n, math.nan)
            for p in args.positive_samples:
                row[f"specificity_{p}"] = metrics["per_positive"].get(p, math.nan)
            rows.append(row)

            print(
                f"[info] {method_name}/{tool}: "
                f"sens = {fmt(metrics['median_sensitivity_pct'])}%, "
                f"spec = {fmt(metrics['median_specificity_pct'])}%",
                file=sys.stderr,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(fmt(r[c]) for c in cols) + "\n")
    print(f"[info] wrote {args.output} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
