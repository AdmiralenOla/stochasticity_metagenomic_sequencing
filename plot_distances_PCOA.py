#!/usr/bin/env python
"""
Cluster and plot a pairwise distance matrix produced by
``get_biom_distances.py within``.

Outputs (saved as PNGs under ``--output-prefix``):
  - Hierarchical clustering dendrogram (UPGMA)
  - Seaborn clustermap heatmap with metadata colour bars
  - PCoA ordination scatter (PC1 vs PC2)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import cm
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from skbio import DistanceMatrix
from skbio.stats.ordination import pcoa


NEGATIVE_KEYS = ("TRJE-N1", "SEA-C20")
POSITIVE_KEYS = ("KEY-P1", "SEA-C27")


def read_distance_matrix(path: Path) -> DistanceMatrix:
    """Read a TSV distance matrix (as written by get_biom_distances.py)."""
    df = pd.read_csv(path, sep="\t", index_col=0)
    return DistanceMatrix(df.values, ids=df.index.tolist())


def drop_negatives(dm: DistanceMatrix) -> DistanceMatrix:
    """Return a new DistanceMatrix with the negative-control samples removed.

    Matches by substring against NEGATIVE_KEYS so it works whether the IDs
    carry the run-prefix (e.g. ``32-TRJE-N1``) or not.
    """
    keep = [i for i in dm.ids if not any(k in i for k in NEGATIVE_KEYS)]
    dropped = [i for i in dm.ids if i not in keep]
    if dropped:
        print(f"[info] --no-negatives: dropping {len(dropped)} negative-control "
              f"sample(s): {dropped}", file=sys.stderr)
    return dm.filter(keep)

def drop_positives(dm: DistanceMatrix) -> DistanceMatrix:
    """Return a new DistanceMatrix with the positive-control samples removed.

    Matches by substring against POSITIVE_KEYS so it works whether the IDs
    carry the run-prefix (e.g. ``41-KEY-P1``) or not.
    """
    keep = [i for i in dm.ids if not any(k in i for k in POSITIVE_KEYS)]
    dropped = [i for i in dm.ids if i not in keep]
    if dropped:
        print(f"[info] --no-positives: dropping {len(dropped)} positive-control "
              f"sample(s): {dropped}", file=sys.stderr)
    return dm.filter(keep)


def extract_sample_key(col_name: str) -> str:
    """Extract the ``SEA-NN`` (or ``KEY-*``, ``TRJE-*``) substring from a
    UNIFIED_TSV column name like ``48-SEA-13`` to match metadata ``id``."""
    import re
    m = re.match(r"\d+-(.+)", col_name)
    return m.group(1) if m else col_name


def read_metadata(path: Path, dm_ids: list[str]) -> pd.DataFrame:
    """Read metadata TSV and reindex to match distance-matrix sample IDs.

    The metadata ``id`` column uses short names (``SEA-13``) while the
    distance matrix uses prefixed names (``48-SEA-13``).  Build a mapping
    and reindex accordingly.
    """
    meta = pd.read_csv(path, sep="\t")
    meta = meta.set_index("id")
    # Reindex metadata to dm_ids where a match exists.
    # Try the full dm_id first (e.g. "48-SEA-13"), then the stripped key
    # (e.g. "SEA-13") as a fallback for metadata with short IDs.
    rows = []
    for dm_id in dm_ids:
        if dm_id in meta.index:
            row = meta.loc[dm_id].copy()
            row.name = dm_id
            rows.append(row)
        else:
            key = extract_sample_key(dm_id)
            if key in meta.index:
                row = meta.loc[key].copy()
                row.name = dm_id
                rows.append(row)
    if rows:
        return pd.DataFrame(rows)
    return meta


def plot_dendrogram(dm: DistanceMatrix, prefix: str) -> None:
    condensed = dm.condensed_form()
    Z = linkage(condensed, method="average")

    plt.figure(figsize=(10, 6))
    dendrogram(
        Z,
        labels=dm.ids,
        leaf_rotation=90,
        leaf_font_size=10,
        link_color_func=lambda k: "gray",
    )
    plt.title("Sample clustering (UPGMA)")
    plt.ylabel("Weighted UniFrac distance")
    plt.tight_layout()
    #out = f"{prefix}_dendrogram.png"
    #plt.savefig(out, dpi=150)
    out = f"{prefix}_dendrogram.svg"
    plt.savefig(out)
    plt.close()
    print(f"[info] saved {out}", file=sys.stderr)


def plot_heatmap(
    dm: DistanceMatrix, metadata: pd.DataFrame, prefix: str,
    show_dna_conc: bool = True,
) -> None:
    df_dist = pd.DataFrame(dm.data, index=dm.ids, columns=dm.ids)

    # Only use samples present in both distance matrix and metadata
    common = [s for s in dm.ids if s in metadata.index]
    meta = metadata.loc[common]

    # Pair colours
    pair_palette = sns.color_palette("tab20", len(meta["Pair"].unique()))
    pair_colors = dict(zip(meta["Pair"].unique(), pair_palette))

    # Time colours
    # NOTE - SETTING THESE TO OFF SINCE THEY HAVE NOTHING TO DO WITH PAPER 1
    #tod_palette = sns.color_palette("Set2", len(meta["Time"].unique()))
    #tod_colors = dict(zip(meta["Time"].unique(), tod_palette))

    # DNA yield colour map (log scale if available, else raw)
    norm = None
    cmap = None
    dna_col = "DNA_yield_log" if "DNA_yield_log" in meta.columns else "DNA_yield"
    if show_dna_conc and dna_col in meta.columns:
        norm = Normalize(vmin=meta[dna_col].min(), vmax=meta[dna_col].max())
        cmap = plt.get_cmap("viridis")
        dna_colors = [cmap(norm(val)) for val in meta[dna_col]]
    else:
        dna_colors = None

    row_colors_dict = {"Pair": meta["Pair"].map(pair_colors)}
    if show_dna_conc and dna_colors is not None:
        row_colors_dict["Log DNA conc."] = dna_colors
    row_colors = pd.DataFrame(row_colors_dict, index=meta.index)

    # NEW - Using the linkage from the dendrograms, not "second-order" clustering:
    condensed = squareform(df_dist.values, checks=False)
    Z = linkage(condensed, method="average")

    g = sns.clustermap(
        df_dist,
        #metric="euclidean",
        #method="average",
        row_linkage=Z, col_linkage=Z,
        cmap="viridis",
        figsize=(12, 10),
        xticklabels=True,
        yticklabels=True,
        row_colors=row_colors,
        dendrogram_ratio=(0.2,0)
    )

    for label in g.ax_heatmap.get_xticklabels():
        label.set_fontsize(6)
    plt.setp(g.ax_heatmap.get_xticklabels(), rotation=90)

    for label in g.ax_heatmap.get_yticklabels():
        label.set_fontsize(6)

    # Categorical legends
    for category, color in pair_colors.items():
        g.ax_row_dendrogram.bar(0, 0, color=color, label=category, linewidth=0)
#    for category, color in tod_colors.items():
#        g.ax_row_dendrogram.bar(0, 0, color=color, label=category, linewidth=0)

    # DNA concentration colourbar — position relative to heatmap
    if cmap is not None and norm is not None:
        heatmap_pos = g.ax_heatmap.get_position()
        cbar_ax = g.fig.add_axes([
            heatmap_pos.x1 + 0.02,
            heatmap_pos.y0,
            0.015,
            heatmap_pos.height * 0.5,
        ])
        ColorbarBase(cbar_ax, cmap=cmap, norm=norm)
        cbar_ax.set_title("Log DNA\nconc.", fontsize=7)

    g.ax_row_dendrogram.legend(
        title="Metadata",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=3,
        fontsize=7,
    )

    plt.suptitle("Clustered distance heatmap")
    out = f"{prefix}_heatmap.svg"
    g.savefig(out)
    plt.close()
    print(f"[info] saved {out}", file=sys.stderr)


def plot_pcoa(
    dm: DistanceMatrix, metadata: pd.DataFrame, prefix: str,
    link_pairs: bool = False,
) -> None:
    ordination = pcoa(dm)
    coords = ordination.samples
    var_expl = ordination.proportion_explained * 100

    common = [s for s in dm.ids if s in metadata.index]
    plot_df = coords.loc[common].merge(
        metadata, left_index=True, right_index=True
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    if link_pairs:
        for pair_id, sub in plot_df.groupby("Pair"):
            if str(pair_id).lower() == "control" or len(sub) < 2:
                continue
            for i in range(len(sub)):
                for j in range(i + 1, len(sub)):
                    ax.plot(
                        [sub["PC1"].iloc[i], sub["PC1"].iloc[j]],
                        [sub["PC2"].iloc[i], sub["PC2"].iloc[j]],
                        color="gray", linewidth=0.8, alpha=0.6, zorder=1,
                    )

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Pair",
        #style="Time",
        s=80,
        ax=ax,
        zorder=2,
    )
    ax.set_xlabel(f"PC1 ({var_expl['PC1']:.1f}% var. explained)")
    ax.set_ylabel(f"PC2 ({var_expl['PC2']:.1f}% var. explained)")
    ax.set_title("Weighted UniFrac PCoA")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    #out = f"{prefix}_pcoa.png"
    out = f"{prefix}_pcoa.svg"
    plt.savefig(out)
    #plt.savefig(out, dpi=150)
    plt.close()
    print(f"[info] saved {out}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--distance-matrix",
        type=Path,
        required=True,
        help="Pairwise distance matrix TSV (from get_biom_distances.py within).",
    )
    ap.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Sample metadata TSV with columns: id, Pair, Time, DNA_yield.",
    )
    ap.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Prefix for output PNG/SVG files (e.g. 'results/kraken_species').",
    )
    ap.add_argument(
        "--no-negatives",
        action="store_true",
        help="Drop the negative-control samples (32-TRJE-N1 and 95-SEA-C20) "
             "from the distance matrix before plotting.",
    )
    ap.add_argument(
        "--no-positives",
        action="store_true",
        help="Drop the positive-control samples (41-KEY-P1 and 96-SEA-C27) "
             "from the distance matrix before plotting.",
    )
    ap.add_argument(
        "--no-dna-conc",
        action="store_true",
        help="Do not draw the DNA-concentration row colour-strip / colourbar "
             "on the heatmap.",
    )
    ap.add_argument(
        "--link-pairs-pcoa",
        action="store_true",
        help="Draw a straight line between paired samples in the PCoA scatter.",
    )
    args = ap.parse_args()

    dm = read_distance_matrix(args.distance_matrix)
    if args.no_negatives:
        dm = drop_negatives(dm)
    if args.no_positives:
        dm = drop_positives(dm)
    metadata = read_metadata(args.metadata, dm.ids)
    prefix = args.output_prefix
    # Ensure parent directory exists
    prefix_path = Path(prefix)
    if prefix_path.parent != Path("."):
        prefix_path.parent.mkdir(parents=True, exist_ok=True)

    plot_dendrogram(dm, prefix)
    plot_heatmap(dm, metadata, prefix, show_dna_conc=not args.no_dna_conc)
    plot_pcoa(dm, metadata, prefix, link_pairs=args.link_pairs_pcoa)


if __name__ == "__main__":
    main()
