#!/usr/bin/env python3
"""
Build unified abundance TSVs from Kraken2+Bracken and sylph outputs,
keyed on NCBI taxonomy IDs so tables are directly comparable.

For each classifier, one TSV per taxonomic rank is produced:
species, genus, family, order, class, phylum, domain.

Sources:
  * Kraken2 + Bracken
      - species level: from ``*.bracken`` (Bracken-redistributed counts)
      - genus and higher: directly from the raw Kraken2 ``*.k2rep``
        reports (no Bracken recalculation above species)
  * sylph
      - all ranks: from ``tax*.sylphmpa`` files, with GTDB taxon names
        mapped to NCBI taxids via the taxdump ``names.dmp``
  * MetaPhlAn (``--tax_lev a`` rerun)
      - all ranks: from ``*.metaphlan`` files; each row's deepest MPA
        prefix (k__/p__/c__/o__/f__/g__/s__) determines its rank and
        the trailing NCBI taxid in the ``NCBI_tax_id`` column is used
        directly. ``t__`` (SGB) rows are skipped. Rows with an empty
        taxid at the deepest level fold into the UNCLASSIFIED bucket
        for that rank.

Each table is wide-format (rows = taxa, columns = samples), values
are percent of total reads (0-100), and every table carries a special
row ``taxid = -1, name = UNCLASSIFIED`` so each column sums to ~100%.

Sample ID convention: ``<runnum>-<SAMPLEID>`` (e.g. ``48-SEA-13``).
``SEA-76`` is excluded because its paired parallel failed sequencing.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path("/media/admiralenola/Vanaheim/KARI_STOKASTISITET")
TAXDUMP = ROOT / "taxdump"
NODES_DMP = TAXDUMP / "nodes.dmp"
NAMES_DMP = TAXDUMP / "names.dmp"
MERGED_DMP = TAXDUMP / "merged.dmp"

CLASS_DIR = ROOT / "RESULTS" / "CLASSIFICATION"
BRACKEN_DIR = CLASS_DIR / "Bracken" / "CORE-nt"
KRAKEN_DIR = CLASS_DIR / "Kraken2" / "CORE-nt"
METAPHLAN_DIR = CLASS_DIR / "metaphlan" / "ABUNDANCE_TABLEs"
SYLPH_DIR = CLASS_DIR / "sylph" / "taxonomy_results_w_unknown"
SYLPH_UNCLASS_TSV = CLASS_DIR / "sylph" / "PERCENT_UNCLASSIFIED_PER_SAMPLE.tsv"

OUT_DIR = CLASS_DIR / "UNIFIED_TSV"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDE_SAMPLES = {"92-SEA-76"}  # unpaired, pair failed sequencing

# Ranks we produce tables for, from finest to coarsest. These are NCBI
# rank strings as they appear in nodes.dmp. NCBI renamed "superkingdom"
# to "domain" in the 2023+ taxdumps, so we use "domain" here.
RANKS = ["species", "genus", "family", "order", "class", "phylum", "domain"]

# Map sylph/MPA-style single-letter rank prefixes to NCBI rank names.
SYLPH_PREFIX_TO_RANK = {
    "s__": "species",
    "g__": "genus",
    "f__": "family",
    "o__": "order",
    "c__": "class",
    "p__": "phylum",
    "d__": "domain",
}

# MetaPhlAn uses 'k__' at the domain level (the MPA prefix is "kingdom"
# but the NCBI rank for Bacteria/Archaea/Eukaryota is "domain").
MPA_PREFIX_TO_RANK = {
    "s__": "species",
    "g__": "genus",
    "f__": "family",
    "o__": "order",
    "c__": "class",
    "p__": "phylum",
    "k__": "domain",
}

SAMPLE_RE = re.compile(r"^(\d+-[A-Z0-9-]+?)_S\d+")


def sample_id_from_stem(stem: str) -> str:
    """Given a file stem like '48-SEA-13_S5_L001_R1_001' return '48-SEA-13'."""
    m = SAMPLE_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognized sample stem: {stem}")
    return m.group(1)


# ---------------------------------------------------------------------------
# Taxonomy (NCBI taxdump)
# ---------------------------------------------------------------------------
print("[taxdump] loading nodes.dmp ...", file=sys.stderr)
parent_of: dict[int, int] = {}
rank_of: dict[int, str] = {}
with NODES_DMP.open() as fh:
    for line in fh:
        parts = [p.strip() for p in line.split("|")]
        tid = int(parts[0])
        parent_of[tid] = int(parts[1])
        rank_of[tid] = parts[2]

# Treat Viruses (taxid 10239, rank "acellular root") as an honorary
# domain so viral reads get their own row in the domain-level tables
# alongside Bacteria / Archaea / Eukaryota.
if 10239 in rank_of:
    rank_of[10239] = "domain"

print("[taxdump] loading names.dmp ...", file=sys.stderr)
sci_name_of: dict[int, str] = {}
# name -> taxid (scientific first, other names as fallback)
name_to_taxid_sci: dict[str, int] = {}
name_to_taxid_any: dict[str, int] = {}
with NAMES_DMP.open() as fh:
    for line in fh:
        parts = [p.strip() for p in line.split("|")]
        tid = int(parts[0])
        name = parts[1]
        kind = parts[3]
        if kind == "scientific name":
            sci_name_of[tid] = name
            name_to_taxid_sci.setdefault(name.lower(), tid)
        else:
            name_to_taxid_any.setdefault(name.lower(), tid)

print("[taxdump] loading merged.dmp ...", file=sys.stderr)
merged_of: dict[int, int] = {}
with MERGED_DMP.open() as fh:
    for line in fh:
        parts = [p.strip() for p in line.split("|")]
        merged_of[int(parts[0])] = int(parts[1])


def resolve_taxid(tid: int) -> int | None:
    """Return a live taxid, following merges; None if unknown."""
    if tid in rank_of:
        return tid
    if tid in merged_of:
        new = merged_of[tid]
        if new in rank_of:
            return new
    return None


def lift_to_rank(tid: int, target_rank: str) -> int | None:
    """Walk up the taxonomy tree from tid until we hit target_rank."""
    tid = resolve_taxid(tid) or 0
    seen = set()
    while tid and tid not in seen:
        seen.add(tid)
        if rank_of.get(tid) == target_rank:
            return tid
        parent = parent_of.get(tid)
        if parent is None or parent == tid:
            return None
        tid = parent
    return None


def lookup_name(name: str, rank_hint: str | None = None) -> int | None:
    """Map a scientific name (possibly a GTDB variant) to a live NCBI taxid.

    Tries: (1) exact scientific-name match, (2) any-name match,
    (3) stripped of trailing GTDB suffixes like '_A', (4) first two
    space-separated tokens (for species). When ``rank_hint`` is given,
    the candidate is only accepted if its rank matches.
    """
    if not name:
        return None
    candidates = [name]
    # GTDB sometimes suffixes lineage-split taxa: Bacillota_A, Enterococcus_B,
    # "Enterococcus_B faecium" (genus has suffix), etc.
    stripped = re.sub(r"_[A-Z]+(?=\b|$)", "", name)
    if stripped != name:
        candidates.append(stripped)
    # Species often look like 'Foo bar'; if there are >2 tokens (e.g. strain
    # designations) try the first two.
    toks = stripped.split()
    if len(toks) > 2:
        candidates.append(" ".join(toks[:2]))

    for cand in candidates:
        key = cand.lower()
        for table in (name_to_taxid_sci, name_to_taxid_any):
            tid = table.get(key)
            if tid is None:
                continue
            tid = resolve_taxid(tid)
            if tid is None:
                continue
            if rank_hint is None or rank_of.get(tid) == rank_hint:
                return tid

    # --- GTDB-to-NCBI manual renames ---
    _MANUAL_RENAMES: dict[tuple[str | None, str], int] = {
        ("order", "Staphylococcales"): 1385,       # → Bacillales
        ("order", "Oscillospirales"):  186802,      # → Eubacteriales
        ("species", "Rhodococcus fascians"): 1828,  # → Rhodococcoides fascians
    }
    key_rh = (rank_hint, name)
    if key_rh in _MANUAL_RENAMES:
        tid = resolve_taxid(_MANUAL_RENAMES[key_rh])
        if tid is not None:
            return tid

    # GTDB placeholder species: "Genusname sp012345678" → "Genusname sp."
    sp_match = re.match(r"^(\S+)\s+sp\d{6,}$", name)
    if sp_match:
        genus = sp_match.group(1)
        tid = lookup_name(f"{genus} sp.", rank_hint=rank_hint)
        if tid is not None:
            return tid

    return None


# ---------------------------------------------------------------------------
# Kraken2 + Bracken
# ---------------------------------------------------------------------------
def parse_k2rep(k2rep: Path) -> tuple[int, int, list[tuple[int, int]]]:
    """Parse a Kraken2 report.

    Returns (unclassified_reads, total_reads, rows) where ``rows`` is a
    list of ``(taxid, reads_clade)`` tuples for every non-U row (i.e.
    all classified nodes in the report). ``reads_clade`` is the number
    of reads assigned at that node or any of its descendants.
    """
    unclassified = 0
    classified_root = 0
    rows: list[tuple[int, int]] = []
    with k2rep.open() as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            try:
                reads_clade = int(parts[1])
                tid = int(parts[4])
            except ValueError:
                continue
            rank_code = parts[3]
            name = parts[5].strip()
            if rank_code == "U" or name == "unclassified":
                unclassified = reads_clade
                continue
            if name == "root":
                classified_root = reads_clade
            rows.append((tid, reads_clade))
    total = unclassified + classified_root
    return unclassified, total, rows


def parse_bracken_species(bracken_file: Path) -> dict[int, int]:
    """Return {species_taxid: new_est_reads} from a .bracken file."""
    out: dict[int, int] = {}
    with bracken_file.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row["taxonomy_lvl"] != "S":
                continue
            tid = int(row["taxonomy_id"])
            tid_live = resolve_taxid(tid) or tid
            out[tid_live] = out.get(tid_live, 0) + int(row["new_est_reads"])
    return out


def process_kraken_bracken(species_source: str = "bracken") -> tuple[
    dict[str, dict[str, dict[int, float]]], dict[str, dict[str, float]]
]:
    """Process Kraken2 (+ optionally Bracken) for all ranks.

    Parameters
    ----------
    species_source : ``"bracken"`` (default) uses Bracken-redistributed
        counts for species; ``"kraken"`` uses the raw Kraken2 report for
        all ranks including species.

    Returns
    -------
    tables : {rank: {sample: {taxid: pct_of_total}}}
    unclass : {rank: {sample: unclassified_pct}}
    """
    tables: dict[str, dict[str, dict[int, float]]] = {r: {} for r in RANKS}
    unclass: dict[str, dict[str, float]] = {r: {} for r in RANKS}

    # Build per-sample work list: (sample, k2rep, bracken_file_or_None).
    entries: list[tuple[str, Path, Path | None]] = []
    if species_source == "bracken":
        for bfile in sorted(BRACKEN_DIR.glob("*_0.005.bracken")):
            stem = bfile.name.replace("_0.005.bracken", "")
            sample = sample_id_from_stem(stem)
            if sample in EXCLUDE_SAMPLES:
                continue
            k2rep = KRAKEN_DIR / f"{stem}.k2rep"
            if not k2rep.exists():
                print(f"[warn] missing k2rep for {sample}", file=sys.stderr)
                continue
            entries.append((sample, k2rep, bfile))
    else:
        for k2rep in sorted(KRAKEN_DIR.glob("*.k2rep")):
            stem = k2rep.stem
            sample = sample_id_from_stem(stem)
            if sample in EXCLUDE_SAMPLES:
                continue
            entries.append((sample, k2rep, None))

    for sample, k2rep, bfile in entries:
        unclassified_reads, total_reads, k2rows = parse_k2rep(k2rep)
        if total_reads == 0:
            continue

        # ------ species ------
        if species_source == "bracken":
            species_reads = parse_bracken_species(bfile)
            sp_pct: dict[int, float] = {}
            for tid, reads in species_reads.items():
                sp_pct[tid] = sp_pct.get(tid, 0.0) + reads / total_reads * 100.0
            tables["species"][sample] = sp_pct
            unclass["species"][sample] = max(0.0, 100.0 - sum(sp_pct.values()))

        # ------ ranks from k2rep ------
        k2_ranks = RANKS[1:] if species_source == "bracken" else RANKS
        for rank in k2_ranks:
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

    return tables, unclass


# ---------------------------------------------------------------------------
# MetaPhlAn
# ---------------------------------------------------------------------------
def process_metaphlan() -> tuple[
    dict[str, dict[str, dict[int, float]]], dict[str, dict[str, float]]
]:
    """Process MetaPhlAn ``--tax_lev a`` outputs for all ranks.

    For every data row, the deepest MPA prefix (k__/p__/c__/o__/f__/g__/
    s__) determines the row's rank. The trailing NCBI taxid in the
    ``NCBI_tax_id`` column is used directly. ``t__`` (SGB) rows are
    skipped because they do not correspond to an NCBI rank we track.
    Rows whose deepest-level taxid is empty (common for GGB/SGB lineages
    that lack an NCBI entry) are added to the UNCLASSIFIED bucket for
    their rank, in addition to the file's own ``UNCLASSIFIED`` row
    which is applied uniformly across all ranks.

    Returns
    -------
    tables : {rank: {sample: {taxid: pct_of_total}}}
    unclass : {rank: {sample: unclassified_pct}}
    """
    tables: dict[str, dict[str, dict[int, float]]] = {r: {} for r in RANKS}
    unclass: dict[str, dict[str, float]] = {r: {} for r in RANKS}

    for mfile in sorted(METAPHLAN_DIR.glob("*.metaphlan")):
        stem = mfile.stem  # e.g. '48-SEA-13_S5'
        sample = sample_id_from_stem(stem)
        if sample in EXCLUDE_SAMPLES:
            continue

        # Per-rank buckets for this sample.
        per_rank: dict[str, dict[int, float]] = {r: {} for r in RANKS}
        per_rank_unmatched: dict[str, float] = {r: 0.0 for r in RANKS}
        file_unclassified = 0.0

        with mfile.open() as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                clade = parts[0]
                tax_ids = parts[1]
                try:
                    rel = float(parts[2])
                except ValueError:
                    continue

                if clade == "UNCLASSIFIED":
                    file_unclassified = rel
                    continue

                tokens = clade.split("|")
                tids = tax_ids.split("|")
                if len(tokens) != len(tids):
                    continue
                deepest = tokens[-1]
                prefix = deepest[:3]

                # Skip SGB (t__) rows: they are sub-species and would
                # double-count relative to the s__ parent row.
                if prefix == "t__":
                    continue
                rank = MPA_PREFIX_TO_RANK.get(prefix)
                if rank is None:
                    continue

                deepest_tid_str = tids[-1]
                if not deepest_tid_str:
                    per_rank_unmatched[rank] += rel
                    continue
                try:
                    tid_raw = int(deepest_tid_str)
                except ValueError:
                    per_rank_unmatched[rank] += rel
                    continue
                tid = resolve_taxid(tid_raw)
                if tid is None:
                    per_rank_unmatched[rank] += rel
                    continue
                per_rank[rank][tid] = per_rank[rank].get(tid, 0.0) + rel

        for r in RANKS:
            tables[r][sample] = per_rank[r]
            unclass[r][sample] = file_unclassified + per_rank_unmatched[r]

    return tables, unclass


# ---------------------------------------------------------------------------
# sylph
# ---------------------------------------------------------------------------
def load_sylph_unclassified() -> dict[str, float]:
    out: dict[str, float] = {}
    with SYLPH_UNCLASS_TSV.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get("id"):
                out[row["id"]] = float(row["perc_unclassified"])
    return out


# Strip rank prefix and normalize GTDB underscored species names.
def clean_gtdb_name(raw: str) -> str:
    if "__" in raw:
        raw = raw.split("__", 1)[1]
    # GTDB species often look like 'Acetatifactor sp945929965' or
    # 'Enterococcus_B faecium'. Replace underscores with spaces only in
    # species (two-token) names; for single-token genus names keep as-is
    # for the initial try and let lookup_name handle the _A suffix.
    return raw.strip()


def process_sylph(
    sylph_unclass: dict[str, float],
    unmatched_log: list[tuple[str, str, str, float]],
) -> tuple[dict[str, dict[str, dict[int, float]]], dict[str, dict[str, float]]]:
    """Process sylph sylphmpa files for all ranks.

    Returns
    -------
    tables : {rank: {sample: {taxid: pct_of_total}}}
    unclass : {rank: {sample: unclassified_pct}}
    """
    tables: dict[str, dict[str, dict[int, float]]] = {r: {} for r in RANKS}
    # per-sample unmatched-at-this-rank abundance we need to add to the
    # rank's unclassified bucket
    unmatched_by_rank: dict[str, dict[str, float]] = {r: {} for r in RANKS}

    for sfile in sorted(SYLPH_DIR.glob("tax*.sylphmpa")):
        fname = sfile.name[3:]  # drop 'tax' prefix
        stem = fname.split("_L001_")[0]  # '48-SEA-13_S5'
        sample = sample_id_from_stem(stem)
        if sample in EXCLUDE_SAMPLES:
            continue

        for r in RANKS:
            tables[r][sample] = {}
            unmatched_by_rank[r][sample] = 0.0

        with sfile.open() as fh:
            header_seen = False
            for line in fh:
                line = line.rstrip("\n")
                if not line or line.startswith("#"):
                    continue
                if not header_seen:
                    header_seen = True  # skip the column header line
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                clade = parts[0]
                try:
                    seq_abund = float(parts[2])  # % of total reads
                except ValueError:
                    continue

                tokens = clade.split("|")
                deepest = tokens[-1]
                if len(deepest) < 3 or deepest[:3] not in SYLPH_PREFIX_TO_RANK:
                    continue
                rank = SYLPH_PREFIX_TO_RANK[deepest[:3]]
                name = clean_gtdb_name(deepest)
                tid = lookup_name(name, rank_hint=rank)
                if tid is None:
                    unmatched_by_rank[rank][sample] += seq_abund
                    unmatched_log.append((sample, rank, name, seq_abund))
                    continue
                bucket = tables[rank][sample]
                bucket[tid] = bucket.get(tid, 0.0) + seq_abund

    # Assemble per-rank unclassified percentages: sylph base unknown +
    # rank-specific unmatched GTDB names.
    unclass: dict[str, dict[str, float]] = {r: {} for r in RANKS}
    for r in RANKS:
        for sample, unmatched in unmatched_by_rank[r].items():
            base = sylph_unclass.get(sample, 0.0)
            unclass[r][sample] = base + unmatched

    return tables, unclass


# ---------------------------------------------------------------------------
# Writing output
# ---------------------------------------------------------------------------
def write_table(
    path: Path,
    table: dict[str, dict[int, float]],
    unclass: dict[str, float],
    rank_label: str,
    samples: list[str],
) -> None:
    # Collect all taxids observed across samples.
    taxids: set[int] = set()
    for sd in table.values():
        taxids.update(sd.keys())

    # Order taxids by total abundance desc (stable, interpretable ordering).
    total_by_tid: dict[int, float] = defaultdict(float)
    for sd in table.values():
        for tid, v in sd.items():
            total_by_tid[tid] += v
    ordered = sorted(taxids, key=lambda t: (-total_by_tid[t], t))

    with path.open("w") as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(["taxid", "scientific_name", "rank"] + samples)
        # UNCLASSIFIED row first
        w.writerow(
            ["-1", "UNCLASSIFIED", rank_label]
            + [f"{unclass.get(s, 0.0):.6f}" for s in samples]
        )
        for tid in ordered:
            name = sci_name_of.get(tid, "NA")
            rank = rank_of.get(tid, "NA")
            row = [str(tid), name, rank]
            for s in samples:
                row.append(f"{table.get(s, {}).get(tid, 0.0):.6f}")
            w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build unified abundance TSVs keyed on NCBI taxids.",
    )
    ap.add_argument(
        "--species-source",
        choices=("bracken", "kraken"),
        default="bracken",
        help="Source for species-level Kraken2 abundances: "
             "'bracken' (default) uses Bracken-redistributed counts; "
             "'kraken' uses raw Kraken2 clade counts.",
    )
    args = ap.parse_args()

    species_src = args.species_source
    kb_prefix = "kraken_bracken" if species_src == "bracken" else "kraken"
    kb_label = "k+b" if species_src == "bracken" else "k2"

    print(f"[{kb_prefix}] processing samples (species from {species_src}) ...",
          file=sys.stderr)
    kb_tables, kb_unclass = process_kraken_bracken(species_source=species_src)

    print("[sylph] loading %unclassified table ...", file=sys.stderr)
    sy_unc_base = load_sylph_unclassified()
    print("[sylph] processing samples ...", file=sys.stderr)
    unmatched_log: list[tuple[str, str, str, float]] = []
    sy_tables, sy_unclass = process_sylph(sy_unc_base, unmatched_log)

    print(f"[metaphlan] reading from {METAPHLAN_DIR} ...", file=sys.stderr)
    mp_tables, mp_unclass = process_metaphlan()

    # Canonical sample list: union across tools and ranks, sorted by
    # the leading run number.
    all_samples: set[str] = set()
    for tab in (kb_tables, sy_tables, mp_tables):
        for r in RANKS:
            all_samples.update(tab[r].keys())
    all_samples -= EXCLUDE_SAMPLES
    samples = sorted(all_samples, key=lambda s: int(s.split("-", 1)[0]))

    print(f"[write] {len(samples)} samples across {len(RANKS)} ranks", file=sys.stderr)

    outputs: list[tuple[str, Path]] = []
    for r in RANKS:
        kb_path = OUT_DIR / f"{kb_prefix}_{r}.tsv"
        write_table(kb_path, kb_tables[r], kb_unclass[r], r, samples)
        outputs.append((f"{kb_label} {r}", kb_path))

        sy_path = OUT_DIR / f"sylph_{r}.tsv"
        write_table(sy_path, sy_tables[r], sy_unclass[r], r, samples)
        outputs.append((f"sylph {r}", sy_path))

        mp_path = OUT_DIR / f"metaphlan_{r}.tsv"
        write_table(mp_path, mp_tables[r], mp_unclass[r], r, samples)
        outputs.append((f"metaphlan {r}", mp_path))

    # Unmatched sylph names diagnostic (GTDB names with no NCBI hit)
    with (OUT_DIR / "sylph_unmatched_names.tsv").open("w") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["sample", "rank", "gtdb_name", "sequence_abundance_pct"])
        for row in unmatched_log:
            w.writerow(row)

    # Column-sum sanity check (each sample column should sum to ~100)
    print("\n[summary] column sums (should all be ~100):", file=sys.stderr)
    for label, path in outputs:
        with path.open() as fh:
            reader = csv.reader(fh, delimiter="\t")
            header = next(reader)
            nsamples = len(header) - 3
            sums = [0.0] * nsamples
            for row in reader:
                for i in range(nsamples):
                    sums[i] += float(row[3 + i])
        print(
            f"  {label:<22} min={min(sums):7.2f}  max={max(sums):7.2f}  "
            f"mean={sum(sums)/len(sums):7.2f}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
