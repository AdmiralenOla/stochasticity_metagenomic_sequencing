#!/usr/bin/env python
"""
Stacked-bar comparison of positive-control composition across classifiers,
benchmarked against the Zymobiomics community standard (ZYMO_STD).

For each tool, each positive-control sample is plotted as a single stacked
bar of relative abundances (summing to 1).  ZYMO standard species are
coloured with a distinct palette; off-target (non-ZYMO) taxa are collapsed
into a single "Other" block by default, since individually they sit far
below the resolution of a stacked bar — raise --top-other to colour the
largest of them separately.

The x-axis is two-level: replicate names on the ticks, and each tool drawn
once, centred beneath its own run of bars, with dividers at the boundaries.

This is a species-level comparison — pass species-rank abundance tables and
the species-level ZYMO_STD.  For a higher-rank version, supply genus/family
tables together with a ZYMO_STD already lifted to that rank
(see inject_zymo_std.py).
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory


# ── helpers ──────────────────────────────────────────────────────────


def extract_tool_from_filename(path: Path) -> str:
    stem = path.stem
    for rank in ("species", "genus", "family", "order", "class", "phylum", "domain"):
        idx = stem.find(f"_{rank}")
        if idx != -1:
            return stem[:idx]
    return stem


def read_unified_tsv(path: Path) -> pd.DataFrame:
    """Read a unified abundance TSV with metadata columns intact."""
    df = pd.read_csv(path, sep="\t", dtype={"taxid": str})
    return df[df["taxid"] != "-1"].copy()


def bray_curtis(u: np.ndarray, v: np.ndarray) -> float:
    s = u.sum() + v.sum()
    if s == 0:
        return float("nan")
    return float(np.abs(u - v).sum() / s)


def jaccard_distance(u: np.ndarray, v: np.ndarray) -> float:
    a = u > 0
    b = v > 0
    union = (a | b).sum()
    if union == 0:
        return float("nan")
    inter = (a & b).sum()
    return float(1.0 - inter / union)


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
    (``48-SEA-13`` and ``SEA-13``) so a lookup succeeds whether the caller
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


# ── main ────────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--tables", type=Path, nargs="+", required=True,
        help="Tool abundance TSVs (e.g., kraken_bracken_species.tsv).",
    )
    ap.add_argument(
        "--zymo-std", type=Path, required=True,
        help="Ground-truth ZYMO_STD.tsv (must contain taxid, scientific_name, "
             "and a numeric column with the standard composition).",
    )
    ap.add_argument(
        "--positive-samples", type=str, nargs="+", required=True,
        help="Positive-control sample IDs (column names or substrings).",
    )
    ap.add_argument(
        "--metadata", type=Path,
        default=Path(
            "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
            "RESULTS/CLASSIFICATION/2026-10-15_METADATA.tsv"
        ),
        help="Metadata TSV used only to look up display aliases.  When it "
             "has an 'Alias' column, bar labels show the alias instead of "
             "the sample id; otherwise ids are used.  Source data files are "
             "never renamed.  Pass a non-existent path to disable.",
    )
    ap.add_argument(
        "--output", type=Path, required=True,
        help="Output figure path (.svg or .png).",
    )
    ap.add_argument(
        "--top-other", type=int, default=0,
        help="Number of top non-ZYMO (off-target) species to colour "
             "individually before lumping the rest into 'Other'.  Default 0 "
             "collapses ALL off-target taxa into 'Other', since individually "
             "they are too small to resolve in a stacked bar.",
    )
    ap.add_argument(
        "--threshold", type=float, default=0.0,
        help="Drop taxa with abundance below this %% (raw scale, where each "
             "input sample column sums to 100%%) before plotting and distance "
             "calculation.  Surviving taxa are renormalized so each bar still "
             "sums to 1.  Applied uniformly to ZYMO_STD and all tool bars. "
             "Default: 0.0 (no filtering).",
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

    # 1. Load ZYMO_STD as ground truth.
    zymo_df = read_unified_tsv(args.zymo_std)
    sample_cols_zymo = [
        c for c in zymo_df.columns if c not in ("taxid", "scientific_name", "rank")
    ]
    zymo_col = "ZYMO_STD" if "ZYMO_STD" in sample_cols_zymo else sample_cols_zymo[0]
    zymo_vals = pd.to_numeric(zymo_df[zymo_col], errors="coerce").fillna(0.0)
    zymo_dict: dict[str, float] = {
        tid: v for tid, v in zip(zymo_df["taxid"], zymo_vals)
        if v > 0 and v >= args.threshold
    }
    name_of: dict[str, str] = dict(zip(zymo_df["taxid"], zymo_df["scientific_name"]))
    zymo_taxids = set(zymo_dict.keys())
    print(
        f"[info] ZYMO_STD: {len(zymo_taxids)} species "
        f"(threshold ≥ {args.threshold}%)",
        file=sys.stderr,
    )

    # 2. Build bars: ground truth + per-(tool, sample).
    # Each bar carries (group, tick_label, abundances).  The group is drawn
    # once, centred under its run of bars; the tick label is per-bar.
    bars: list[tuple[str, str, dict[str, float]]] = []
    total = sum(zymo_dict.values())
    bars.append((
        "Zymobiomics",
        display_name(alias_map, zymo_col, "ZYMO_STD") if alias_map
        else "Ground truth",
        {tid: v / total for tid, v in zymo_dict.items()},
    ))

    for table_path in args.tables:
        tool = extract_tool_from_filename(table_path)
        df = read_unified_tsv(table_path)
        for tid, nm in zip(df["taxid"], df["scientific_name"]):
            name_of.setdefault(tid, nm)
        for sample in args.positive_samples:
            col_name = find_sample_column(df.columns.tolist(), sample)
            if col_name is None:
                print(
                    f"[warn] {tool}: sample '{sample}' not found in {table_path.name}",
                    file=sys.stderr,
                )
                continue
            vals = pd.to_numeric(df[col_name], errors="coerce").fillna(0.0)
            n_raw = int((vals > 0).sum())
            tid_to_abund = {
                tid: v for tid, v in zip(df["taxid"], vals)
                if v > 0 and v >= args.threshold
            }
            total = sum(tid_to_abund.values())
            if total == 0:
                print(
                    f"[warn] {tool}/{sample}: bar empty after threshold "
                    f"≥ {args.threshold}%; skipping",
                    file=sys.stderr,
                )
                continue
            if args.threshold > 0:
                print(
                    f"[info] {tool}/{sample}: {n_raw} → {len(tid_to_abund)} taxa "
                    f"after threshold ≥ {args.threshold}%",
                    file=sys.stderr,
                )
            bars.append((
                tool,
                display_name(alias_map, col_name, sample),
                {tid: v / total for tid, v in tid_to_abund.items()},
            ))

    if len(bars) <= 1:
        print("[error] no tool bars constructed", file=sys.stderr)
        sys.exit(1)

    # 3. Pick which non-ZYMO species get individual colours.
    # With --top-other 0 (the default) every off-target taxon folds into
    # "Other": individually they sit far below the resolution of a stacked
    # bar, so colouring them adds legend entries without adding information.
    non_zymo_totals: dict[str, float] = {}
    for _, _, bar in bars:
        for tid, v in bar.items():
            if tid not in zymo_taxids:
                non_zymo_totals[tid] = non_zymo_totals.get(tid, 0.0) + v
    top_non_zymo = [
        t for t, _ in sorted(non_zymo_totals.items(), key=lambda x: -x[1])
    ][: args.top_other]
    if args.top_other == 0 and non_zymo_totals:
        print(f"[info] collapsing all {len(non_zymo_totals)} non-ZYMO taxa "
              "into 'Other'", file=sys.stderr)

    # ZYMO species ordered by ground-truth abundance (descending).
    zymo_order = sorted(zymo_taxids, key=lambda t: -zymo_dict.get(t, 0))
    species_order: list[str] = zymo_order + top_non_zymo + ["__OTHER__"]

    # 4. Colours: tab10 for ZYMO, gray gradient for non-ZYMO, light gray for Other.
    cmap_zymo = plt.get_cmap("tab10" if len(zymo_order) <= 10 else "tab20")
    color_of: dict[str, object] = {}
    for i, t in enumerate(zymo_order):
        color_of[t] = cmap_zymo(i % cmap_zymo.N)
    if top_non_zymo:
        grays = plt.get_cmap("Greys")(np.linspace(0.35, 0.75, len(top_non_zymo)))
        for c, t in zip(grays, top_non_zymo):
            color_of[t] = c
    color_of["__OTHER__"] = "#dcdcdc"

    # 5. Build per-species heights matrix.
    n_bars = len(bars)
    individual = set(zymo_order) | set(top_non_zymo)
    heights = {sp: np.zeros(n_bars) for sp in species_order}
    for j, (_, _, bar) in enumerate(bars):
        for tid, v in bar.items():
            heights[tid if tid in individual else "__OTHER__"][j] += v

    # 6. Plot.
    fig, ax = plt.subplots(figsize=(max(9.0, n_bars * 0.95) + 3.0, 7))
    x = np.arange(n_bars)
    bottom = np.zeros(n_bars)
    for sp in species_order:
        h = heights[sp]
        if h.sum() == 0:
            continue
        label = "Other" if sp == "__OTHER__" else name_of.get(sp, sp)
        ax.bar(
            x, h, bottom=bottom,
            label=label, color=color_of[sp],
            edgecolor="white", linewidth=0.4, width=0.85,
        )
        bottom += h

    # Upper tick level: the replicate name only (P-1, P-2, ...).
    ax.set_xticks(x)
    ax.set_xticklabels([b[1] for b in bars], rotation=0, ha="center",
                       fontsize=9)
    ax.set_ylabel("Relative abundance")
    ax.set_ylim(0, 1.0)
    ax.set_title("Positive-control composition vs Zymobiomics standard")

    # Lower level: each group (tool) drawn ONCE, centred under its run of
    # bars, with a divider at every group boundary.  Runs are contiguous
    # because bars are appended tool-by-tool.
    runs: list[tuple[str, list[int]]] = []
    for j, (group, _, _) in enumerate(bars):
        if runs and runs[-1][0] == group:
            runs[-1][1].append(j)
        else:
            runs.append((group, [j]))

    trans = blended_transform_factory(ax.transData, ax.transAxes)
    for group, idxs in runs:
        if not group:
            continue
        # Wrap at underscores when the name is wide relative to its run,
        # so a long tool name over few bars doesn't run into its neighbour.
        text = group
        if len(group) > 6 * len(idxs) and "_" in group:
            text = group.replace("_", "_\n")
        ax.text(
            float(np.mean(idxs)), -0.055, text,
            transform=trans, ha="center", va="top",
            fontsize=9, fontweight="semibold", linespacing=1.15,
        )
    for _, idxs in runs[:-1]:
        ax.axvline(idxs[-1] + 0.5, color="black", linewidth=0.5,
                   linestyle="--", alpha=0.5)
    ax.legend(
        loc="center left", bbox_to_anchor=(1.01, 0.5),
        fontsize=8, frameon=False, title="Species",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    # tight_layout does not account for text placed below the axes in axes
    # coordinates, so reserve the second label level's room explicitly.
    fig.subplots_adjust(bottom=max(0.16, fig.subplotpars.bottom))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    plt.close()
    print(f"[info] wrote {args.output}", file=sys.stderr)

    # 7. Pairwise distances on the aggregated (plotted) representation.
    # Each bar is represented by its individually-coloured species (ZYMO + top
    # non-ZYMO) plus a single "Other" bucket, exactly matching the visual
    # stacking.  This keeps the long tail of trace species — invisible in the
    # plot — from dominating Jaccard and Bray-Curtis.
    plot_matrix = np.vstack([heights[k] for k in species_order]).T  # (n_bars, n_keys)
    flat_labels = [f"{g} | {t}" if g else t for g, t, _ in bars]

    dist_rows = []
    for i, j in combinations(range(n_bars), 2):
        u = plot_matrix[i]
        v = plot_matrix[j]
        dist_rows.append({
            "bar_a": flat_labels[i],
            "bar_b": flat_labels[j],
            "bray_curtis": bray_curtis(u, v),
            "jaccard": jaccard_distance(u, v),
        })

    dist_path = args.output.with_name(args.output.stem + "_distances.tsv")
    pd.DataFrame(dist_rows).to_csv(dist_path, sep="\t", index=False)
    print(f"[info] wrote {dist_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
