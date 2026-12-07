#!/usr/bin/env python
"""
16S copy-number and DNA-yield analysis: within-pair equivalence, the
relationship between the two measures, and validation of the bacterial-load
interpretation against domain-level read classification.

Part 1 — within-pair equivalence (run for BOTH 16S copies and DNA yield)
    Per pair and per measure, reports:
      - fold-change and |log10 fold-change| between the two parallels
      - CV² = 2(x1-x2)²/(x1+x2)², the same n=2 statistic used for the
        taxonomic stochasticity analyses, so all three are comparable
      - the pair's mean log10 level
    Plus a one-way ICC(1) on log10 values: the fraction of total variance
    sitting BETWEEN pairs rather than within them.  ICC near 1 means the
    two parallels of a pair captured near-identical amounts of material,
    i.e. replicates are nominally equivalent and differences between
    timepoints are real.

Part 2 — 16S copies vs DNA yield
    Log-log scatter with Spearman (permutation p), Pearson, and an OLS fit,
    then per-sample residuals.  Negative residuals mark samples carrying
    less bacterial signal than their total DNA yield predicts, i.e. extracts
    dominated by non-bacterial (plant / fungal / host) DNA.

    NOTE: we deliberately do NOT regress log(copies/ng) on log(DNA_yield).
    Because copies/ng = copies / DNA, that ratio shares a term with the
    predictor and induces a spurious negative correlation (Pearson's classic
    ratio artefact).  Residuals from the log-log fit answer the same question
    without it.

Part 3 — validation against domain-level classification
    The Part-2 residual is an inference about bacterial content from qPCR.
    Here we test it against an orthogonal measurement: the bacterial share of
    reads from kraken_domain.tsv.  If the residual really tracks bacterial
    content, residual and bacterial read fraction should correlate positively
    — as should 16S copies per ng and bacterial read fraction.

    The DENOMINATOR matters a great deal and is selectable via
    --bacterial-denominator.  Default 'total' (Bacteria as % of all reads)
    matches the qPCR denominator, since qPCR counts bacterial molecules
    against everything in the extract.  'classified' instead divides by
    (100 - UNCLASSIFIED), which conditions on the reference database's
    classification success — in these air samples the unclassified fraction
    runs 69-96 % and swings ~7-fold, so that normalisation injects
    DB-driven variance and dilutes the biological signal.  Empirically the
    residual correlates at rho = +0.56 (p < 0.001) against 'total' but only
    rho = +0.22 (p = 0.21) against 'classified'.

Controls (Pair starting with "Control") and SEA-76 are excluded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, permutation_test, spearmanr


DEFAULT_METADATA = Path(
    "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
    "RESULTS/CLASSIFICATION/2026-10-15_METADATA.tsv"
)
DEFAULT_DOMAIN_TSV = Path(
    "/media/admiralenola/Vanaheim/KARI_STOKASTISITET/"
    "RESULTS/CLASSIFICATION/UNIFIED_TSV/kraken_domain.tsv"
)
EXCLUDE_SAMPLES = {"92-SEA-76", "SEA-76"}

BACTERIA_TAXID = "2"
UNCLASSIFIED_TAXID = "-1"


# ── helpers ────────────────────────────────────────────────────────


def load_metadata(path: Path, copies_col: str, dna_col: str) -> pd.DataFrame:
    """Non-control samples with usable 16S and DNA values, indexed by id."""
    meta = pd.read_csv(path, sep="\t")
    for col in ("id", "Pair", copies_col, dna_col):
        if col not in meta.columns:
            raise ValueError(
                f"metadata missing column '{col}' "
                f"(available: {list(meta.columns)})"
            )
    meta = meta.copy()
    meta["id"] = meta["id"].astype(str)
    meta = meta[~meta["id"].isin(EXCLUDE_SAMPLES)]
    meta = meta[~meta["Pair"].astype(str).str.startswith("Control")]

    out = pd.DataFrame({
        "pair":   meta["Pair"].astype(str).values,
        "copies": pd.to_numeric(meta[copies_col], errors="coerce").values,
        "dna":    pd.to_numeric(meta[dna_col], errors="coerce").values,
    }, index=meta["id"].values)
    out.index.name = "sample"

    n_before = len(out)
    out = out[(out["copies"] > 0) & (out["dna"] > 0)]
    if len(out) < n_before:
        print(f"[info] dropped {n_before - len(out)} sample(s) with "
              f"missing/non-positive 16S or DNA", file=sys.stderr)
    return out


def load_bacterial_fraction(domain_tsv: Path) -> pd.DataFrame:
    """Bacterial read share per sample, both normalisations, from a
    domain-level unified TSV.

    The TSV's values are already percent of TOTAL reads and include an
    UNCLASSIFIED (taxid = -1) row, so:
      - ``bacterial_pct_of_total``      = the Bacteria row as-is
      - ``bacterial_pct_of_classified`` = Bacteria / (100 - UNCLASSIFIED) * 100

    Prefer *of_total* as the comparator for 16S qPCR.  qPCR counts bacterial
    molecules against everything in the extract, and "of total" matches that
    denominator.  "Of classified" instead conditions on the database's
    classification success, which in these air samples varies from ~4 % to
    ~31 % of reads — a 7-fold swing that is a property of the reference DB,
    not of the sample, and which badly dilutes the signal.
    """
    df = pd.read_csv(domain_tsv, sep="\t", dtype={"taxid": str})
    df = df.set_index("taxid").drop(
        columns=["scientific_name", "rank"], errors="ignore",
    )
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if BACTERIA_TAXID not in df.index:
        raise ValueError(f"{domain_tsv} has no Bacteria row (taxid 2)")
    bact = df.loc[BACTERIA_TAXID]
    unclass = (
        df.loc[UNCLASSIFIED_TAXID] if UNCLASSIFIED_TAXID in df.index
        else pd.Series(0.0, index=df.columns)
    )
    classified = (100.0 - unclass).replace(0.0, np.nan)
    return pd.DataFrame({
        "bacterial_pct_of_total":      bact,
        "bacterial_pct_of_classified": 100.0 * bact / classified,
        "unclassified_pct":            unclass,
    })


def spearman_permutation_p(
    x: np.ndarray, y: np.ndarray, n_resamples: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-sided Spearman rho with a permutation-test p (pairings shuffled)."""
    def stat(a: np.ndarray, b: np.ndarray) -> float:
        return spearmanr(a, b).correlation
    res = permutation_test(
        (x, y), stat,
        permutation_type="pairings",
        n_resamples=n_resamples,
        alternative="two-sided",
        random_state=rng,
    )
    return float(res.statistic), float(res.pvalue)


def icc_one_way(groups: list[np.ndarray]) -> dict:
    """One-way random-effects ICC(1) for balanced groups of size n.

    ICC(1) = (MSB - MSW) / (MSB + (n-1)·MSW); with n = 2 this is
    (MSB - MSW) / (MSB + MSW).  Components are returned so the caller can
    report between/within mean squares directly.
    """
    sizes = {len(g) for g in groups}
    if len(sizes) != 1:
        raise ValueError(f"icc_one_way needs balanced groups, got sizes {sizes}")
    n = sizes.pop()
    k = len(groups)
    if k < 2 or n < 2:
        return {"icc1": float("nan"), "msb": float("nan"),
                "msw": float("nan"), "n_groups": k, "group_size": n}

    allv = np.concatenate(groups)
    grand = allv.mean()
    group_means = np.array([g.mean() for g in groups])

    ss_b = n * float(((group_means - grand) ** 2).sum())
    ss_w = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (k * (n - 1))

    denom = ms_b + (n - 1) * ms_w
    icc = (ms_b - ms_w) / denom if denom != 0 else float("nan")
    return {"icc1": float(icc), "msb": ms_b, "msw": ms_w,
            "n_groups": k, "group_size": n}


def cv2_n2(x1: float, x2: float) -> float:
    """CV² for a pair of values: 2(x1-x2)²/(x1+x2)², bounded in [0, 2]."""
    s = x1 + x2
    if s <= 0:
        return float("nan")
    return float(2.0 * (x1 - x2) ** 2 / s ** 2)


def within_pair_metrics(
    df: pd.DataFrame, value_col: str, measure: str,
) -> tuple[pd.DataFrame, dict, list[np.ndarray]]:
    """Per-pair fold-change / CV² / level for one measure, plus its ICC."""
    rows: list[dict] = []
    log_groups: list[np.ndarray] = []
    for pid, sub in df.groupby("pair"):
        if len(sub) != 2:
            print(f"[warn] {pid}: {len(sub)} member(s) for {measure}, need "
                  "exactly 2; skipping", file=sys.stderr)
            continue
        (s1, r1), (s2, r2) = list(sub.iterrows())
        x1, x2 = float(r1[value_col]), float(r2[value_col])
        l1, l2 = np.log10(x1), np.log10(x2)
        rows.append({
            "measure":        measure,
            "pair":           pid,
            "sample_a":       s1,
            "sample_b":       s2,
            "value_a":        x1,
            "value_b":        x2,
            "fold_change":    max(x1, x2) / min(x1, x2),
            "abs_log10_fc":   abs(l1 - l2),
            "cv2":            cv2_n2(x1, x2),
            "mean_log10":     (l1 + l2) / 2.0,
        })
        log_groups.append(np.array([l1, l2]))

    out = pd.DataFrame(rows).sort_values("mean_log10")
    icc = icc_one_way(log_groups) if log_groups else {
        "icc1": float("nan"), "msb": float("nan"), "msw": float("nan"),
        "n_groups": 0, "group_size": 0,
    }
    return out, icc, log_groups


def plot_within_pair_row(
    ax_paired, ax_fc, pairs_df: pd.DataFrame, icc: dict,
    measure_label: str, rho: float, pval: float,
) -> None:
    """Paired dot-and-line plot + discordance-vs-level panel for one measure."""
    for i, (_, row) in enumerate(pairs_df.iterrows()):
        ya, yb = np.log10(row["value_a"]), np.log10(row["value_b"])
        ax_paired.plot([i, i], [ya, yb], color="gray", lw=1.4,
                       zorder=1, alpha=0.8)
        ax_paired.scatter([i], [ya], s=45, color="#4c72b0", zorder=3,
                          edgecolor="white", linewidth=0.6)
        ax_paired.scatter([i], [yb], s=45, color="#dd8452", zorder=3,
                          edgecolor="white", linewidth=0.6)
    ax_paired.set_xticks(np.arange(len(pairs_df)))
    ax_paired.set_xticklabels(pairs_df["pair"].tolist(), rotation=90, fontsize=8)
    ax_paired.set_ylabel(f"log10({measure_label})")
    ax_paired.set_xlabel("Pair (sorted by mean level)")
    ax_paired.set_title(
        f"Within-pair {measure_label}\n"
        f"ICC(1) = {icc['icc1']:.3f}; median fold-change = "
        f"{pairs_df['fold_change'].median():.2f}×"
    )
    ax_paired.grid(True, alpha=0.25, axis="y")
    ax_paired.scatter([], [], s=45, color="#4c72b0", label="parallel A")
    ax_paired.scatter([], [], s=45, color="#dd8452", label="parallel B")
    ax_paired.legend(loc="upper left", fontsize=8, frameon=False)

    x = pairs_df["mean_log10"].to_numpy(dtype=float)
    y = pairs_df["abs_log10_fc"].to_numpy(dtype=float)
    ax_fc.scatter(x, y, s=45, color="steelblue", edgecolor="white",
                  linewidth=0.6, zorder=3)
    if len(x) >= 3:
        sl, ic = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        ax_fc.plot(xx, sl * xx + ic, color="black", ls="--", lw=1.2, zorder=2)
    ax_fc.text(
        0.97, 0.97,
        f"ρ = {rho:+.2f}\np = {pval:.2g} (perm)\nn = {len(x)}",
        transform=ax_fc.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  alpha=0.85, edgecolor="lightgray"),
    )
    ax_fc.set_xlabel(f"Pair mean log10({measure_label})")
    ax_fc.set_ylabel("|log10 fold-change|")
    ax_fc.set_title(f"Does {measure_label} discordance worsen at low level?")
    ax_fc.grid(True, alpha=0.25)


def annotate_corr(ax, rho, rho_p, r, r_p, n, extra: str = "",
                  loc: str = "upper left") -> None:
    txt = (f"ρ = {rho:+.2f}  (p = {rho_p:.2g} perm)\n"
           f"r = {r:+.2f}  (p = {r_p:.2g})\n"
           f"n = {n}")
    if extra:
        txt = f"{txt}\n{extra}"
    ha, va, xx, yy = (
        ("left", "top", 0.03, 0.97) if loc == "upper left"
        else ("right", "top", 0.97, 0.97)
    )
    ax.text(xx, yy, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      alpha=0.85, edgecolor="lightgray"))


# ── main ───────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ap.add_argument("--copies-column", type=str, default="16S_copy_number")
    ap.add_argument("--dna-column", type=str, default="DNA_yield")
    ap.add_argument(
        "--domain-tsv", type=Path, default=DEFAULT_DOMAIN_TSV,
        help="Domain-level unified TSV used to validate the bacterial-load "
             "interpretation (default: UNIFIED_TSV/kraken_domain.tsv).  "
             "Pass 'none' to skip Part 3.",
    )
    ap.add_argument(
        "--bacterial-denominator", choices=("total", "classified"),
        default="total",
        help="Which bacterial read share to correlate against (default: "
             "'total').  'total' = Bacteria %% of all reads, matching the "
             "qPCR denominator.  'classified' additionally conditions on the "
             "database's classification success, which swings ~7-fold across "
             "these samples and dilutes the signal.  Both columns are always "
             "written to the sample-metrics TSV.",
    )
    ap.add_argument("--output-prefix", type=Path, required=True)
    ap.add_argument(
        "--n-permutations", type=int, default=9999,
        help="Resamples for the Spearman permutation p (default: 9999).",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = load_metadata(args.metadata, args.copies_column, args.dna_column)
    df["log10_copies"] = np.log10(df["copies"])
    df["log10_dna"] = np.log10(df["dna"])
    df["copies_per_ng"] = df["copies"] / df["dna"]
    print(f"[info] {len(df)} samples across {df['pair'].nunique()} pairs",
          file=sys.stderr)

    # ── Part 1: within-pair, for both measures ──────────────────────
    measures = [
        ("copies", "16S copy number"),
        ("dna",    "DNA yield (ng/µL)"),
    ]
    pair_frames: list[pd.DataFrame] = []
    iccs: dict[str, dict] = {}
    fc_corrs: dict[str, tuple[float, float]] = {}

    for col, label in measures:
        pdf, icc, _ = within_pair_metrics(df, col, label)
        if pdf.empty:
            print(f"[warn] no complete pairs for {label}", file=sys.stderr)
            continue
        pair_frames.append(pdf)
        iccs[label] = icc
        x = pdf["mean_log10"].to_numpy(dtype=float)
        y = pdf["abs_log10_fc"].to_numpy(dtype=float)
        rho, pv = spearman_permutation_p(
            x, y, n_resamples=args.n_permutations, rng=rng,
        )
        fc_corrs[label] = (rho, pv)
        print(f"[info] {label}: ICC(1) = {icc['icc1']:.4f} "
              f"(between MS = {icc['msb']:.4f}, within MS = {icc['msw']:.4f}, "
              f"k = {icc['n_groups']}); median FC = "
              f"{pdf['fold_change'].median():.2f}×, max FC = "
              f"{pdf['fold_change'].max():.2f}×; median CV² = "
              f"{pdf['cv2'].median():.4f}", file=sys.stderr)
        print(f"[info] {label}: |log10 FC| vs level rho = {rho:+.3f}, "
              f"p = {pv:.4g} (perm)", file=sys.stderr)

    if not pair_frames:
        print("[error] no complete pairs for any measure", file=sys.stderr)
        sys.exit(1)

    pairs_all = pd.concat(pair_frames, ignore_index=True)
    pairs_path = args.output_prefix.with_name(
        args.output_prefix.name + "_pair_metrics.tsv"
    )
    pairs_all.to_csv(pairs_path, sep="\t", index=False)
    print(f"[info] wrote {pairs_path}  ({len(pairs_all)} rows)", file=sys.stderr)

    # ── Part 2: 16S vs DNA yield ────────────────────────────────────
    xd = df["log10_dna"].to_numpy(dtype=float)
    yc = df["log10_copies"].to_numpy(dtype=float)
    dna_rho, dna_rho_p = spearman_permutation_p(
        xd, yc, n_resamples=args.n_permutations, rng=rng,
    )
    pr = pearsonr(xd, yc)
    slope, intercept = np.polyfit(xd, yc, 1)
    fitted = slope * xd + intercept
    df["log10_copies_fitted"] = fitted
    df["residual_log10_copies"] = yc - fitted
    ss_res = float((df["residual_log10_copies"].to_numpy() ** 2).sum())
    ss_tot = float(((yc - yc.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    print(f"[info] log10(16S) ~ log10(DNA): slope = {slope:.3f}, "
          f"R² = {r2:.3f}, Spearman rho = {dna_rho:+.3f} "
          f"(p = {dna_rho_p:.4g} perm), Pearson r = {pr.statistic:+.3f} "
          f"(p = {pr.pvalue:.4g})", file=sys.stderr)

    # ── Part 3: validate against domain-level bacterial fraction ────
    do_part3 = str(args.domain_tsv).lower() not in ("none", "off")
    bact_stats: dict[str, tuple[float, float, float, float, int]] = {}
    bact_col = (
        "bacterial_pct_of_total"
        if args.bacterial_denominator == "total"
        else "bacterial_pct_of_classified"
    )
    bact_axis_label = (
        "Bacteria, % of all reads (kraken_domain)"
        if args.bacterial_denominator == "total"
        else "Bacteria, % of classified reads (kraken_domain)"
    )
    if do_part3:
        if not args.domain_tsv.exists():
            print(f"[warn] {args.domain_tsv} not found; skipping Part 3",
                  file=sys.stderr)
            do_part3 = False
        else:
            frac = load_bacterial_fraction(args.domain_tsv)
            for col in ("bacterial_pct_of_total",
                        "bacterial_pct_of_classified", "unclassified_pct"):
                df[col] = [
                    float(frac[col].get(s, np.nan)) for s in df.index
                ]
            n_matched = int(df[bact_col].notna().sum())
            print(f"[info] bacterial fraction matched for {n_matched}/"
                  f"{len(df)} samples from {args.domain_tsv.name}; "
                  f"using '{bact_col}' (unclassified "
                  f"{df['unclassified_pct'].min():.1f}–"
                  f"{df['unclassified_pct'].max():.1f} %)",
                  file=sys.stderr)
            if n_matched < 3:
                print("[warn] too few matched samples; skipping Part 3",
                      file=sys.stderr)
                do_part3 = False
            else:
                sub = df[df[bact_col].notna()]
                bf = sub[bact_col].to_numpy(dtype=float)
                for key, yv in (
                    ("residual", sub["residual_log10_copies"].to_numpy(float)),
                    ("copies_per_ng",
                     np.log10(sub["copies_per_ng"].to_numpy(float))),
                ):
                    rho_b, p_b = spearman_permutation_p(
                        bf, yv, n_resamples=args.n_permutations, rng=rng,
                    )
                    pr_b = pearsonr(bf, yv)
                    bact_stats[key] = (
                        rho_b, p_b, float(pr_b.statistic),
                        float(pr_b.pvalue), len(bf),
                    )
                    print(f"[info] bacterial% vs {key}: rho = {rho_b:+.3f} "
                          f"(p = {p_b:.4g} perm), r = {pr_b.statistic:+.3f} "
                          f"(p = {pr_b.pvalue:.4g})", file=sys.stderr)

    samples_path = args.output_prefix.with_name(
        args.output_prefix.name + "_sample_metrics.tsv"
    )
    df.reset_index().to_csv(samples_path, sep="\t", index=False)
    print(f"[info] wrote {samples_path}", file=sys.stderr)

    # ── stats summary ───────────────────────────────────────────────
    stats_rows: list[dict] = [
        {"metric": "n_samples", "value": float(len(df))},
    ]
    for col, label in measures:
        if label not in iccs:
            continue
        sub = pairs_all[pairs_all["measure"] == label]
        icc = iccs[label]
        rho, pv = fc_corrs[label]
        tag = "copies" if col == "copies" else "dna"
        stats_rows += [
            {"metric": f"n_pairs_{tag}", "value": float(len(sub))},
            {"metric": f"icc1_log10_{tag}", "value": icc["icc1"]},
            {"metric": f"icc_between_MS_{tag}", "value": icc["msb"]},
            {"metric": f"icc_within_MS_{tag}", "value": icc["msw"]},
            {"metric": f"median_fold_change_{tag}",
             "value": float(sub["fold_change"].median())},
            {"metric": f"max_fold_change_{tag}",
             "value": float(sub["fold_change"].max())},
            {"metric": f"mean_abs_log10_fc_{tag}",
             "value": float(sub["abs_log10_fc"].mean())},
            {"metric": f"median_abs_log10_fc_{tag}",
             "value": float(sub["abs_log10_fc"].median())},
            {"metric": f"median_cv2_{tag}",
             "value": float(sub["cv2"].median())},
            {"metric": f"mean_cv2_{tag}", "value": float(sub["cv2"].mean())},
            {"metric": f"fc_vs_level_spearman_rho_{tag}", "value": rho},
            {"metric": f"fc_vs_level_spearman_p_perm_{tag}", "value": pv},
        ]
    stats_rows += [
        {"metric": "dna_vs_16s_spearman_rho", "value": dna_rho},
        {"metric": "dna_vs_16s_spearman_p_perm", "value": dna_rho_p},
        {"metric": "dna_vs_16s_pearson_r", "value": float(pr.statistic)},
        {"metric": "dna_vs_16s_pearson_p", "value": float(pr.pvalue)},
        {"metric": "dna_vs_16s_ols_slope", "value": float(slope)},
        {"metric": "dna_vs_16s_ols_intercept", "value": float(intercept)},
        {"metric": "dna_vs_16s_r_squared", "value": float(r2)},
    ]
    for key, (rho_b, p_b, r_b, rp_b, n_b) in bact_stats.items():
        stats_rows += [
            {"metric": f"bacterialpct_vs_{key}_spearman_rho", "value": rho_b},
            {"metric": f"bacterialpct_vs_{key}_spearman_p_perm", "value": p_b},
            {"metric": f"bacterialpct_vs_{key}_pearson_r", "value": r_b},
            {"metric": f"bacterialpct_vs_{key}_pearson_p", "value": rp_b},
            {"metric": f"bacterialpct_vs_{key}_n", "value": float(n_b)},
        ]
    stats_path = args.output_prefix.with_name(
        args.output_prefix.name + "_stats.tsv"
    )
    pd.DataFrame(stats_rows).to_csv(stats_path, sep="\t", index=False)
    print(f"[info] wrote {stats_path}", file=sys.stderr)

    # ── figure 1: within-pair, one row per measure ──────────────────
    present = [(c, l) for c, l in measures if l in iccs]
    fig, axes = plt.subplots(
        len(present), 2, figsize=(13, 5.5 * len(present)), squeeze=False,
    )
    for i, (col, label) in enumerate(present):
        sub = pairs_all[pairs_all["measure"] == label].sort_values("mean_log10")
        rho, pv = fc_corrs[label]
        plot_within_pair_row(
            axes[i][0], axes[i][1], sub, iccs[label], label, rho, pv,
        )
    fig.suptitle(
        "Within-pair equivalence of captured material "
        "(are replicates nominally equivalent?)"
    )
    plt.tight_layout()
    f1 = Path(f"{args.output_prefix}_withinpair.svg")
    plt.savefig(f1)
    plt.close()
    print(f"[info] wrote {f1}", file=sys.stderr)

    # ── figure 2: 16S vs DNA yield + residuals ──────────────────────
    fig, (ax_s, ax_r) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax_s.scatter(xd, yc, s=45, color="seagreen", edgecolor="white",
                 linewidth=0.6, zorder=3)
    xx = np.array([xd.min(), xd.max()])
    ax_s.plot(xx, slope * xx + intercept, color="black", ls="--", lw=1.3,
              zorder=2, label=f"OLS: slope = {slope:.2f}")
    annotate_corr(ax_s, dna_rho, dna_rho_p, float(pr.statistic),
                  float(pr.pvalue), len(xd), extra=f"R² = {r2:.2f}")
    ax_s.set_xlabel("log10(DNA yield, ng/µL)")
    ax_s.set_ylabel("log10(16S copy number)")
    ax_s.set_title("16S copies vs DNA yield")
    ax_s.grid(True, alpha=0.25)
    ax_s.legend(loc="lower right", fontsize=8, frameon=False)

    resid_sorted = df.sort_values("residual_log10_copies")
    ry = resid_sorted["residual_log10_copies"].to_numpy()
    colors = ["#c44e52" if v < 0 else "#55a868" for v in ry]
    ax_r.barh(np.arange(len(ry)), ry, color=colors, edgecolor="white",
              linewidth=0.4)
    ax_r.set_yticks(np.arange(len(ry)))
    ax_r.set_yticklabels(resid_sorted.index.tolist(), fontsize=7)
    ax_r.axvline(0, color="black", lw=0.8)
    ax_r.set_xlabel("Residual log10(16S copies) from the DNA-yield fit")
    ax_r.set_title(
        "Bacterial load relative to total DNA\n"
        "(negative = less 16S than its DNA yield predicts)"
    )
    ax_r.grid(True, alpha=0.25, axis="x")
    plt.tight_layout()
    f2 = Path(f"{args.output_prefix}_dna_vs_16s.svg")
    plt.savefig(f2)
    plt.close()
    print(f"[info] wrote {f2}", file=sys.stderr)

    # ── figure 3: bacterial-fraction validation ─────────────────────
    if do_part3 and bact_stats:
        sub = df[df[bact_col].notna()]
        bf = sub[bact_col].to_numpy(dtype=float)
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.5))

        ya = sub["residual_log10_copies"].to_numpy(dtype=float)
        ax_a.scatter(bf, ya, s=45, color="#8172b3", edgecolor="white",
                     linewidth=0.6, zorder=3)
        if len(bf) >= 3:
            sa, ia = np.polyfit(bf, ya, 1)
            xxb = np.array([bf.min(), bf.max()])
            ax_a.plot(xxb, sa * xxb + ia, color="black", ls="--", lw=1.2,
                      zorder=2)
        rho_a, p_a, r_a, rp_a, n_a = bact_stats["residual"]
        annotate_corr(ax_a, rho_a, p_a, r_a, rp_a, n_a)
        ax_a.axhline(0, color="gray", lw=0.8, ls=":")
        ax_a.set_xlabel(bact_axis_label)
        ax_a.set_ylabel("Residual log10(16S copies)")
        ax_a.set_title(
            "Validation: does the qPCR residual track\n"
            "bacterial read fraction?"
        )
        ax_a.grid(True, alpha=0.25)

        yb = np.log10(sub["copies_per_ng"].to_numpy(dtype=float))
        ax_b.scatter(bf, yb, s=45, color="#937860", edgecolor="white",
                     linewidth=0.6, zorder=3)
        if len(bf) >= 3:
            sb, ib = np.polyfit(bf, yb, 1)
            xxb = np.array([bf.min(), bf.max()])
            ax_b.plot(xxb, sb * xxb + ib, color="black", ls="--", lw=1.2,
                      zorder=2)
        rho_c, p_c, r_c, rp_c, n_c = bact_stats["copies_per_ng"]
        annotate_corr(ax_b, rho_c, p_c, r_c, rp_c, n_c)
        ax_b.set_xlabel(bact_axis_label)
        ax_b.set_ylabel("log10(16S copies per ng DNA)")
        ax_b.set_title(
            "Two independent bacterial-content measures\n"
            "(qPCR per-ng vs read fraction)"
        )
        ax_b.grid(True, alpha=0.25)

        plt.tight_layout()
        f3 = Path(f"{args.output_prefix}_bacterial_fraction.svg")
        plt.savefig(f3)
        plt.close()
        print(f"[info] wrote {f3}", file=sys.stderr)


if __name__ == "__main__":
    main()
