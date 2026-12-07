#!/usr/bin/env python
"""
Visualise the magnitude of decontamination on negative-control samples.

Standard relative-abundance plots can't show how much signal decontamination
removed, because each sample column is renormalised to 100 % after dropping
contaminants.  This script reconstructs the *pre-renormalisation* scale by
using the non-decontaminated TSV's values as the reference for surviving
species.

For each negative-control sample, draws a stacked bar per decontamination
method (None / Any / All) showing how much signal survived and which species
make up the residual.  Y-axis is absolute reads if ``--total-reads`` is
provided, otherwise "% of original signal retained".

Run separately per tool — no within-figure tool stratification.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ── helpers (duplicated from plot_zymo_composition.py for self-containment) ──


def read_unified_tsv(path: Path) -> pd.DataFrame:
    """Read a unified abundance TSV, drop UNCLASSIFIED rows, keep metadata cols."""
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    return df[df["taxid"] != "-1"].copy()


def find_sample_column(columns: list[str], sample_id: str) -> str | None:
    """Locate a sample column by exact match or substring fallback."""
    if sample_id in columns:
        return sample_id
    matches = [c for c in columns if sample_id in c]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(
            f"[warn] multiple columns match '{sample_id}': {matches}; using first",
            file=sys.stderr,
        )
        return matches[0]
    return None


# ── display aliases ─────────────────────────────────────────────────


def extract_sample_key(s: str) -> str:
    """``48-SEA-13`` → ``SEA-13``; passthrough otherwise."""
    import re
    m = re.match(r"\d+-(.+)", s)
    return m.group(1) if m else s


def load_alias_map(metadata_path: Path | None) -> dict[str, str]:
    """Build ``{sample_id: Alias}`` for PLOT LABELS ONLY.

    Keyed on the metadata ``id`` verbatim and on its stripped form
    (``32-TRJE-N1`` and ``TRJE-N1``) so a lookup succeeds whether the caller
    passed a prefixed column name or a short substring.  Returns an empty
    dict — meaning "fall back to the original ids" — when the metadata is
    absent or carries no ``Alias`` column.

    Source data files are never renamed; this only affects what is drawn.
    """
    if metadata_path is None or not metadata_path.exists():
        return {}
    meta = pd.read_csv(metadata_path, sep="\t")
    if "Alias" not in meta.columns or "id" not in meta.columns:
        return {}
    out: dict[str, str] = {}
    for mid, alias in zip(meta["id"], meta["Alias"]):
        if pd.isna(mid) or pd.isna(alias):
            continue
        mid, alias = str(mid), str(alias)
        out[mid] = alias
        out.setdefault(extract_sample_key(mid), alias)
    return out


def display_name(alias_map: dict[str, str], *candidates: str | None) -> str:
    """First alias found for any candidate (or its stripped form); else the
    first non-empty candidate unchanged."""
    for cand in candidates:
        if not cand:
            continue
        if cand in alias_map:
            return alias_map[cand]
        key = extract_sample_key(cand)
        if key in alias_map:
            return alias_map[key]
    for cand in candidates:
        if cand:
            return cand
    return ""


# ── label inference & inputs ────────────────────────────────────────


_DIR_TO_LABEL = {
    "NON_DECONTAMINATED": "None",
    "DECONTAMINATED_ANY": "Any",
    "DECONTAMINATED_ALL": "All",
    "DECONTAM_PREV": "Prev",
    "DECONTAM_FREQ": "Freq",
    "DECONTAM_COMBINED": "Comb",
    "DECONTAM_MINIMUM": "Min",
    "DECONTAM_SUPER": "Comp"
}


def infer_label(path: Path) -> str:
    """Map a TSV path's parent directory name to a bar label."""
    parent = path.parent.name
    return _DIR_TO_LABEL.get(parent, parent)


def parse_total_reads(tokens: list[str]) -> dict[str, float]:
    """Parse ``--total-reads`` tokens of the form ``ID=N``."""
    out: dict[str, float] = {}
    for tok in tokens:
        if "=" not in tok:
            print(
                f"[error] --total-reads token must be 'ID=N': {tok!r}",
                file=sys.stderr,
            )
            sys.exit(1)
        sid, sval = tok.split("=", 1)
        out[sid] = float(sval)
    return out


# ── main ────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="One or more abundance TSVs (one per decontamination mode).  At "
             "least one must be the non-decontaminated TSV (labelled 'None').",
    )
    ap.add_argument(
        "--labels", type=str, nargs="+", default=None,
        help="Optional bar labels for each --tables entry (positional).  If "
             "omitted, inferred from each TSV's parent directory name.",
    )
    ap.add_argument(
        "--negative-samples", type=str, nargs="+",
        default=["32-TRJE-N1", "95-SEA-C20"],
        help="Negative-control sample IDs (column names or substrings).  "
             "Default: 32-TRJE-N1 95-SEA-C20.",
    )
    ap.add_argument(
        "--metadata", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/2026-10-15_METADATA.tsv"
        ),
        help="Metadata TSV used only to look up display aliases.  When it "
             "has an 'Alias' column, panel titles show the alias instead of "
             "the sample id; otherwise ids are used.  Source data files are "
             "never renamed.  Pass a non-existent path to disable.",
    )
    ap.add_argument(
        "--total-reads", type=str, nargs="+", default=[],
        metavar="ID=N",
        help="Per-sample CLASSIFIED-read counts (NOT total reads), e.g. "
             "'32-TRJE-N1=10507621'.  The 'None' bar height will equal this "
             "number.  If omitted, Y-axis is '%% of original signal retained' "
             "instead of absolute reads.",
    )
    ap.add_argument(
        "--top-n", type=int, default=20,
        help="Number of top species coloured individually before lumping the "
             "rest into 'Other' (default: 20).",
    )
    ap.add_argument(
        "--output", type=Path, required=True,
        help="Output figure path (.svg or .png).",
    )
    args = ap.parse_args()

    # Display aliases (plot labels only — source data is untouched).
    alias_map = load_alias_map(args.metadata)
    if alias_map:
        print(f"[info] display aliases: {len(alias_map)} keys from "
              f"{args.metadata.name}", file=sys.stderr)
    else:
        print(f"[info] no 'Alias' column found in {args.metadata}; "
              "using sample ids as labels", file=sys.stderr)

    # Resolve labels per table.
    if args.labels:
        if len(args.labels) != len(args.tables):
            print(
                f"[error] --labels has {len(args.labels)} entries but --tables "
                f"has {len(args.tables)}",
                file=sys.stderr,
            )
            sys.exit(1)
        labels = list(args.labels)
    else:
        labels = [infer_label(t) for t in args.tables]

    # Load TSVs keyed by label, preserving order of --tables.
    label_order: list[str] = []
    method_tsvs: dict[str, pd.DataFrame] = {}
    for label, path in zip(labels, args.tables):
        if label in method_tsvs:
            print(f"[error] duplicate label {label!r}", file=sys.stderr)
            sys.exit(1)
        method_tsvs[label] = read_unified_tsv(path)
        label_order.append(label)
        print(f"[info] loaded {path.name} as '{label}' "
              f"({len(method_tsvs[label])} rows)", file=sys.stderr)

    if "None" not in method_tsvs:
        print(
            "[error] one of --tables must be the non-decontaminated TSV "
            "(labelled 'None').  Either name its parent directory "
            "'NON_DECONTAMINATED' or pass --labels with 'None' for it.",
            file=sys.stderr,
        )
        sys.exit(1)

    reference = method_tsvs["None"]
    name_of: dict[str, str] = dict(
        zip(reference["taxid"], reference["scientific_name"])
    )
    # Pick up names from decontaminated tables too, just in case.
    for df in method_tsvs.values():
        for tid, nm in zip(df["taxid"], df["scientific_name"]):
            name_of.setdefault(tid, nm)

    total_reads = parse_total_reads(args.total_reads) if args.total_reads else {}
    use_abs = bool(total_reads)
    # Plain string, not a format string — a single '%' is what renders.
    y_label = "Reads (classified)" if use_abs else "% of original signal retained"

    # Build figure: one subplot per negative-control sample.
    n_panels = len(args.negative_samples)
    fig, axes = plt.subplots(
        1, n_panels, figsize=(max(5.0, 4.5 * n_panels), 7), squeeze=False,
    )
    axes = axes[0]

    for ax, neg in zip(axes, args.negative_samples):
        # 1. Locate the reference column.
        ref_col = find_sample_column(reference.columns.tolist(), neg)
        # Plot label: alias when available, else the id as given.  stderr
        # messages keep the original id so logs stay traceable to the TSVs.
        neg_label = display_name(alias_map, ref_col, neg)
        if ref_col is None:
            print(
                f"[warn] negative sample '{neg}' not found in reference TSV; "
                "skipping panel",
                file=sys.stderr,
            )
            ax.set_title(f"{neg_label} (not found)")
            ax.set_axis_off()
            continue

        ref_vals = pd.to_numeric(reference[ref_col], errors="coerce").fillna(0.0)
        orig_pct: dict[str, float] = {
            tid: v for tid, v in zip(reference["taxid"], ref_vals) if v > 0
        }
        sum_classified_pct = sum(orig_pct.values())
        if sum_classified_pct <= 0:
            print(
                f"[warn] '{neg}' has zero classified signal in reference; "
                "skipping panel",
                file=sys.stderr,
            )
            ax.set_title(f"{neg_label} (no signal)")
            ax.set_axis_off()
            continue

        # 2. For each method, get the surviving taxids and assign their
        # ORIGINAL % value (from the reference, not the renormalised one).
        method_to_pct: dict[str, dict[str, float]] = {}
        for label in label_order:
            df = method_tsvs[label]
            survivors = set(df["taxid"])
            method_to_pct[label] = {
                tid: pct for tid, pct in orig_pct.items() if tid in survivors
            }

        # 3. Convert to bar units (absolute reads or kept-%).
        # Note: the unified TSV's column values are percentages of TOTAL reads
        # (i.e. including the unclassified row at taxid -1, which was dropped
        # by read_unified_tsv).  So the classified species' percentages sum to
        # less than 100.  To make --total-reads (which the user supplies as
        # CLASSIFIED reads) the height of the None bar, scale by
        # total_reads / sum_classified_pct rather than total_reads / 100.
        if use_abs:
            tot_key = neg if neg in total_reads else None
            if tot_key is None:
                for k in total_reads:
                    if k == neg or k in neg or neg in k:
                        tot_key = k
                        break
            if tot_key is None:
                print(
                    f"[warn] no --total-reads value for '{neg}'; falling back "
                    "to % of original signal for this panel.",
                    file=sys.stderr,
                )
                scale = 1.0
                panel_y_label = "% of original signal retained"
            else:
                scale = total_reads[tot_key] / sum_classified_pct
                panel_y_label = "Reads (classified)"
        else:
            scale = 1.0
            panel_y_label = y_label

        print(
            f"[info] {neg}: classified-% sum = {sum_classified_pct:.2f}, "
            f"None bar height = {sum_classified_pct * scale:,.0f} "
            f"({panel_y_label})",
            file=sys.stderr,
        )

        method_to_height: dict[str, dict[str, float]] = {
            label: {tid: pct * scale for tid, pct in pcts.items()}
            for label, pcts in method_to_pct.items()
        }

        # 4. Top-N selection (rank by the non-decontaminated bar).
        none_heights = method_to_height["None"]
        top_n_taxids = [
            tid for tid, _ in sorted(
                none_heights.items(), key=lambda x: -x[1]
            )[: args.top_n]
        ]
        species_order = top_n_taxids + ["__OTHER__"]

        # 5. Build the height matrix (one column per method).
        heights = {sp: np.zeros(len(label_order)) for sp in species_order}
        for j, label in enumerate(label_order):
            for tid, h in method_to_height[label].items():
                key = tid if tid in top_n_taxids else "__OTHER__"
                heights[key][j] += h

        # 6. Colours: tab20 for top species, light grey for Other.
        cmap = plt.get_cmap("tab20" if len(top_n_taxids) > 10 else "tab10")
        color_of = {
            tid: cmap(i % cmap.N) for i, tid in enumerate(top_n_taxids)
        }
        color_of["__OTHER__"] = "#dcdcdc"

        # 7. Plot.
        x = np.arange(len(label_order))
        bottom = np.zeros(len(label_order))
        for sp in species_order:
            h = heights[sp]
            if h.sum() == 0:
                continue
            label = "Other" if sp == "__OTHER__" else name_of.get(sp, sp)
            ax.bar(
                x, h, bottom=bottom,
                color=color_of[sp], edgecolor="white",
                linewidth=0.4, width=0.75, label=label,
            )
            bottom += h

        ax.set_xticks(x)
        ax.set_xticklabels(label_order, fontsize=6)
        ax.set_xlabel("Decontamination procedure")
        ax.set_ylabel(panel_y_label)
        ax.set_title(neg_label)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5),
            fontsize=7, frameon=False, title="Species",
        )

    fig.suptitle("Effect of decontamination on negative-control composition")
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    plt.close()
    print(f"[info] wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
