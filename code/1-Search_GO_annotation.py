#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 - GO annotations with experimental evidence (GOA UniProt, GPA 1.1)

What this script does
---------------------
It scans ``goa_uniprot_all.gpa.gz`` once and keeps every annotation line whose ECO
evidence code maps to an experimental GAF evidence code (``gaf-eco-mapping-derived.txt``).

Outputs (all in ``data/raw_data/GOA_data/``)
--------------------------------------------
experimental_df_GO_full.pkl
    One row per retained annotation line. Nothing is thrown away that later stages may need:
    DB, DB_Object_ID, Qualifier (raw), Relation, Negated, GO_ID, Reference, ECO_Evidence_code,
    GAF_Evidence, With, Assigned_by, Annotation_Extension.
experimental_df_GO_UID.pkl
    The file that stages 3-RHEA, 4-1 and 7-1 already read (same four columns as before:
    "Uniprot ID", "GO Term", "ECO_Evidence_code", "evidence"). From this version on it is the
    POSITIVE view: UniProtKB only, not negated (no ``NOT|``), relation ``enables``, exact
    duplicates removed. Use ``--legacy-view all`` to write what the old script wrote.
    The previous file is copied once to ``experimental_df_GO_UID.pre_stage1_rewrite.pkl``.
eco_evidence_classification.json
    ECO code -> GAF evidence code(s) -> experimental yes/no, with the conflicts found in the
    mapping file. Stage 2-1 reads this file to classify the evidence of a reaction directly
    (``--eco-only`` writes just this file in a few seconds, no GOA scan needed).
experimental_df_GO_full.meta.json
    What was read and what came out (GOA header, file size, mapping file hash, counts, ECO codes
    that GOA uses but the mapping file does not know). It is written LAST: no meta file means the
    run did not finish.

Why it was rewritten (see AI_Agents/2026-12-24_Codex_to_Claude_GO_and_UniProt_review.md)
-----------------------------------------------------------------------------------------
* The old script dropped DB, the relation, the NOT qualifier, the reference and the assigning
  group. 4,100 UniProtKB lines carry NOT; they were counted as positive evidence downstream.
* ``skiprows=29`` for the mapping file only worked for the current snapshot, and ECO:0007295 is
  listed twice (EXP and IEA); the old dict silently kept the last one. Now: comment lines are
  recognised by prefix, and an ECO code with conflicting mappings is treated as NOT experimental
  (same outcome as before for ECO:0007295) and reported.
* It used a private Biopython function (``Bio.UniProt.GOA._gpa11iterator``) and built a record
  for each of the 671 million lines. This version reads the ECO column first and builds a row
  only for the lines it keeps.
* Paths depended on the working directory; now they are relative to this file.
* The column layout is checked on the data, not taken from the header: the real GOA file has no ``!gpa-version:`` line,
  and the first version of this script stopped on that. The first annotation line must have the GPA 1.1 layout
  (DB, DB_Object_ID, Qualifier, GO id, Reference, ECO id, ...) and none of the first 1,000 may have the GPAD 2.0 layout.
  A GPAD 2.0 file, a header that names another version, or anything else is refused, and the message shows the header lines and the first annotation line. The version line, when
  there is one, is recorded in the meta file as ``gpa_version`` (``null`` when absent).

Run:  python 1-Search_GO_annotation.py            (full scan, about 10-30 min)
      python 1-Search_GO_annotation.py --eco-only
      python 1-Search_GO_annotation.py --help
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_NAME = "1-Search_GO_annotation.py"
SCRIPT_VERSION = "2026-12-24-claude-stage1-v2"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw_data"
GOA_FILE = RAW_DATA_DIR / "goa_uniprot_all.gpa.gz"
GAF_MAPPING_FILE = RAW_DATA_DIR / "gaf-eco-mapping-derived.txt"
OUTPUT_DIR = RAW_DATA_DIR / "GOA_data"

# GAF evidence codes counted as experimental (unchanged from the old script).
EXP_EVIDENCE = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"})

LEGACY_COLUMNS = ["Uniprot ID", "GO Term", "ECO_Evidence_code", "evidence"]
FULL_COLUMNS = ["DB", "DB_Object_ID", "Qualifier", "Relation", "Negated", "GO_ID", "Reference",
                "ECO_Evidence_code", "GAF_Evidence", "With", "Assigned_by", "Annotation_Extension"]
CATEGORY_COLUMNS = ["DB", "Qualifier", "Relation", "ECO_Evidence_code", "GAF_Evidence", "Assigned_by"]
GPA11_NCOLS = 12
SUPPORTED_GPA_VERSION = "1.1"
LAYOUT_SAMPLE = 1000  # the first annotation lines are checked column by column
CHUNK_ROWS = 500_000

FILE_FULL = "experimental_df_GO_full.pkl"
FILE_LEGACY = "experimental_df_GO_UID.pkl"
FILE_LEGACY_BACKUP = "experimental_df_GO_UID.pre_stage1_rewrite.pkl"
FILE_ECO_JSON = "eco_evidence_classification.json"
FILE_META = "experimental_df_GO_full.meta.json"


# ----------------------------------------------------------------------------
# ECO -> GAF evidence mapping
# ----------------------------------------------------------------------------
def read_eco_mapping(path):
    """Read gaf-eco-mapping-derived.txt.

    Comment lines start with ``#`` (or ``!``). Data lines are tab separated; the file header says
    "GAF code, ECO id" but the lines really are "ECO id, GAF code, [Default]", so the column order
    is detected per line from the ``ECO:`` prefix.

    Returns ``(raw, info)``: ``raw`` maps ECO id -> {GAF code: [line numbers]};
    ``info`` has counts and the list of malformed lines.
    """
    raw = {}
    info = {"comment_lines": 0, "data_lines": 0, "malformed_lines": []}
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.rstrip("\r\n")
            if not text.strip():
                continue
            if text.startswith(("#", "!")):
                info["comment_lines"] += 1
                continue
            eco = gaf = None
            for field in text.split("\t")[:2]:
                field = field.strip()
                if field.startswith("ECO:"):
                    eco = field
                elif field:
                    gaf = field
            if eco is None or gaf is None:
                info["malformed_lines"].append(lineno)
                continue
            info["data_lines"] += 1
            raw.setdefault(eco, {}).setdefault(gaf, []).append(lineno)
    return raw, info


def classify_eco(raw, exp_codes=EXP_EVIDENCE):
    """ECO id -> {"gaf_codes", "gaf", "experimental", "conflict"}.

    An ECO term counts as experimental only if EVERY GAF code it is mapped to is experimental.
    A term mapped to both EXP and IEA (ECO:0007295) is therefore not experimental.
    """
    eco_info = {}
    for eco, codes in raw.items():
        gaf_codes = sorted(codes)
        eco_info[eco] = {
            "gaf_codes": gaf_codes,
            "gaf": "|".join(gaf_codes),
            "experimental": all(code in exp_codes for code in gaf_codes),
            "conflict": len(gaf_codes) > 1,
        }
    return eco_info


def sha256_of(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_iso(timestamp):
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def eco_classification_payload(mapping_path, raw, info, eco_info):
    return {
        "script": SCRIPT_NAME,
        "script_version": SCRIPT_VERSION,
        "source_file": str(mapping_path),
        "source_sha256": sha256_of(mapping_path),
        "source_size_bytes": os.path.getsize(mapping_path),
        "experimental_gaf_codes": sorted(EXP_EVIDENCE),
        "rule": "an ECO term is experimental only if every GAF code it maps to is experimental",
        "n_eco_terms": len(eco_info),
        "n_data_lines": info["data_lines"],
        "comment_lines": info["comment_lines"],
        "malformed_lines": info["malformed_lines"],
        "conflicts": {eco: raw[eco] for eco, v in eco_info.items() if v["conflict"]},
        "eco": {eco: {"gaf": v["gaf"], "experimental": v["experimental"]} for eco, v in sorted(eco_info.items())},
    }


# ----------------------------------------------------------------------------
# GPA 1.1 scan
# ----------------------------------------------------------------------------
def _open_text(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def split_qualifier(qualifier):
    """``NOT|enables`` -> (True, "enables"); ``enables`` -> (False, "enables")."""
    items = [item for item in qualifier.split("|") if item]
    negated = "NOT" in items
    relation = "|".join(item for item in items if item != "NOT")
    return negated, relation


_VERSION_RE = re.compile(r"gpad?[-_ ]?version\s*[:=]?\s*([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)


def gpa_layout(parts):
    """Which column layout a tab-split annotation line has: ``"1.1"``, ``"2.0"`` or ``None``.

    GPA 1.1:   DB | DB_Object_ID | Qualifier | GO ID | Reference | ECO ID | With | Taxon | Date | Assigned_by | Extension | Properties
    (only the first six columns are looked at, so a short line is still recognised)
    GPAD 2.0:  DB:DB_Object_ID | Negation | Relation (RO id) | GO ID | Reference | ECO ID | ...
    The layout is read from the data because the header does not have to say it: the first version of this script
    insisted on a ``!gpa-version:`` line and stopped on the real GOA file, which has none.
    """
    if len(parts) < 6 or not parts[3].startswith("GO:") or not parts[5].startswith("ECO:"):
        return None
    ro_like = parts[2].startswith(("RO:", "BFO:"))
    if ":" in parts[0] and (ro_like or parts[1] in ("", "NOT")):
        return "2.0"
    if parts[0] and ":" not in parts[0] and parts[1] not in ("", "NOT") and not ro_like:
        return "1.1"
    return None


def layout_error(path, declared, layout, header, first_line):
    """The message for a file this script does not read: what was found, and the lines to look at."""
    if declared not in (None, SUPPORTED_GPA_VERSION):
        what = f"the header says GPA version {declared}"
    elif layout == "2.0":
        what = "the annotation lines have the GPAD 2.0 layout (first column 'DB:ID', relation column with RO ids)"
    elif declared is not None:
        what = f"the header says GPA version {declared} but the annotation lines do not have that layout"
    else:
        what = ("the annotation lines do not have the GPA 1.1 layout (tab-separated: DB, DB_Object_ID, Qualifier, "
                "GO:id, Reference, ECO:id, ...)")
    shown = "\n".join("    " + h[:160] for h in header[:8]) or "    (no comment lines before the first annotation)"
    return (f"{path}: {what}; this script reads the GPA {SUPPORTED_GPA_VERSION} layout only.\n"
            f"  header lines:\n{shown}\n  first annotation line: {first_line[:200]!r}")


def scan_gpa(path, eco_info, max_lines=None, progress_every=50_000_000, log=print):
    """Stream the GPA file and return (DataFrame of retained rows, stats, header lines)."""
    exp_eco = frozenset(eco for eco, v in eco_info.items() if v["experimental"])
    gaf_of = {eco: v["gaf"] for eco, v in eco_info.items()}
    eco_counter = Counter()
    header = []
    declared = None  # the version the header states, if it states one
    n_lines = n_malformed = n_no_tab = 0
    chunks, rows = [], []
    t0 = time.time()
    with _open_text(path) as fh:
        for line in fh:
            if line[:1] in ("!", "#") or "\t" not in line:
                # header and comment lines, and anything without a tab (blank lines; header lines that lack the "!").
                # An annotation line always has tabs. The old reader skipped such lines too.
                if n_lines == 0:
                    if line.strip():
                        header.append(line.rstrip("\r\n"))
                        match = _VERSION_RE.search(line)
                        if match and declared is None:
                            declared = match.group(1)
                elif line.strip() and line[:1] not in ("!", "#"):
                    n_no_tab += 1
                continue
            n_lines += 1
            if max_lines and n_lines > max_lines:
                n_lines -= 1
                break
            text = line.rstrip("\r\n")
            parts = text.split("\t")
            if n_lines <= LAYOUT_SAMPLE:
                # the first line must have the 1.1 layout; a line of another layout (GPAD 2.0) among the first
                # LAYOUT_SAMPLE lines is refused too; an odd short line later on is counted as malformed below
                layout = gpa_layout(parts)
                if n_lines == 1 and (layout != "1.1" or declared not in (None, SUPPORTED_GPA_VERSION)):
                    raise ValueError(layout_error(path, declared, layout, header, text))
                if layout == "2.0":
                    raise ValueError(layout_error(path, declared, layout, header, text))
                if n_lines == LAYOUT_SAMPLE:
                    log(f"  layout check passed (GPA {SUPPORTED_GPA_VERSION}): the first line has it, none of the first {LAYOUT_SAMPLE:,} "
                        f"has another; {len(header)} header lines, version line: {declared if declared else 'none'}")
            if len(parts) < 6:
                n_malformed += 1
                continue
            eco = parts[5]
            eco_counter[eco] += 1
            if eco in exp_eco:
                if len(parts) < GPA11_NCOLS:
                    parts += [""] * (GPA11_NCOLS - len(parts))
                negated, relation = split_qualifier(parts[2])
                rows.append((parts[0], parts[1], parts[2], relation, negated, parts[3], parts[4], eco,
                             gaf_of[eco], parts[6], parts[9], parts[10]))
                if len(rows) >= CHUNK_ROWS:
                    chunks.append(pd.DataFrame(rows, columns=FULL_COLUMNS))
                    rows = []
            if progress_every and n_lines % progress_every == 0:
                elapsed = time.time() - t0
                kept = sum(len(c) for c in chunks) + len(rows)
                log(f"  {n_lines:,} lines read, {kept:,} kept, {n_lines / max(elapsed, 1e-9):,.0f} lines/s")
    if n_lines == 0:
        shown = "\n".join("    " + h[:160] for h in header[:8]) or "    (none)"
        raise ValueError(f"{path}: no annotation lines found (lines with tabs); {len(header)} header or comment lines.\n"
                         f"  header lines:\n{shown}")
    if n_lines < LAYOUT_SAMPLE:
        log(f"  layout check passed (GPA {SUPPORTED_GPA_VERSION}): the first line has it, none of the {n_lines:,} lines has another; "
            f"{len(header)} header lines, version line: {declared if declared else 'none'}")
    if rows:
        chunks.append(pd.DataFrame(rows, columns=FULL_COLUMNS))
    full = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=FULL_COLUMNS)
    full["Negated"] = full["Negated"].astype(bool)
    stats = {"gpa_version": declared, "layout": SUPPORTED_GPA_VERSION, "annotation_lines_read": n_lines, "malformed_lines": n_malformed,
             "lines_without_tab_skipped": n_no_tab, "eco_line_counts": dict(eco_counter), "seconds": round(time.time() - t0, 1)}
    return full, stats, header


# ----------------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------------
def positive_view(full, relations=("enables",)):
    """UniProtKB, not negated, relation in ``relations``; the four legacy columns, no duplicates."""
    keep = (full["DB"] == "UniProtKB") & (~full["Negated"]) & (full["Relation"].isin(list(relations)))
    sub = full.loc[keep, ["DB_Object_ID", "GO_ID", "ECO_Evidence_code"]].astype(str)
    sub.columns = LEGACY_COLUMNS[:3]
    sub["evidence"] = "exp"
    return sub.drop_duplicates().reset_index(drop=True)


def all_view(full):
    """Exactly what the pre-rewrite script wrote: every retained line, four columns, no filtering."""
    sub = full[["DB_Object_ID", "GO_ID", "ECO_Evidence_code"]].astype(str)
    sub.columns = LEGACY_COLUMNS[:3]
    sub["evidence"] = "exp"
    return sub.reset_index(drop=True)


def to_categories(full):
    for col in CATEGORY_COLUMNS:
        full[col] = full[col].astype("category")
    return full


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
def atomic_pickle(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_pickle(tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def summarize(full, positive, eco_info, stats):
    seen = stats["eco_line_counts"]
    unmapped = {eco: n for eco, n in seen.items() if eco not in eco_info}
    conflicted = {eco: n for eco, n in seen.items() if eco in eco_info and eco_info[eco]["conflict"]}
    non_exp = {eco: n for eco, n in seen.items() if eco in eco_info and not eco_info[eco]["experimental"]}
    pos_codes = set(positive["ECO_Evidence_code"].unique())
    full_codes = set(full["ECO_Evidence_code"].astype(str).unique())
    uniprot = full[full["DB"] == "UniProtKB"]
    return {
        "annotation_lines_read": stats["annotation_lines_read"],
        "malformed_lines": stats["malformed_lines"],
        "lines_without_tab_skipped": stats.get("lines_without_tab_skipped", 0),
        "retained_lines": int(len(full)),
        "retained_by_db": {str(k): int(v) for k, v in full["DB"].value_counts().items()},
        "retained_by_relation": {str(k): int(v) for k, v in full["Relation"].value_counts().items()},
        "retained_negated_lines": int(full["Negated"].sum()),
        "retained_uniprotkb_negated_lines": int(uniprot["Negated"].sum()),
        "retained_uniprotkb_not_enables_lines": int((uniprot["Negated"] & (uniprot["Relation"] == "enables")).sum()),
        "distinct_eco_codes_retained": len(full_codes),
        "positive_view_rows": int(len(positive)),
        "positive_view_distinct_accessions": int(positive["Uniprot ID"].nunique()),
        "eco_codes_in_positive_view": len(pos_codes),
        "eco_codes_retained_but_not_in_positive_view": sorted(full_codes - pos_codes),
        "eco_codes_in_goa_not_in_mapping_file": {"n_codes": len(unmapped), "n_lines": int(sum(unmapped.values())),
                                                 "codes": dict(sorted(unmapped.items(), key=lambda kv: -kv[1])[:50])},
        "eco_codes_in_goa_with_conflicting_mapping": conflicted,
        "n_distinct_eco_codes_in_goa": len(seen),
        "lines_with_non_experimental_mapped_eco": int(sum(non_exp.values())),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--goa", type=Path, default=GOA_FILE, help=f"GPA 1.1 file (default {GOA_FILE})")
    p.add_argument("--mapping", type=Path, default=GAF_MAPPING_FILE, help="gaf-eco-mapping-derived.txt")
    p.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="output folder")
    p.add_argument("--eco-only", action="store_true", help="only write eco_evidence_classification.json")
    p.add_argument("--positive-relations", default="enables",
                   help="comma separated relations kept in the positive view (default: enables)")
    p.add_argument("--legacy-view", choices=["positive", "all"], default="positive",
                   help="content of experimental_df_GO_UID.pkl (default: positive)")
    p.add_argument("--no-backup", action="store_true", help="do not copy the previous experimental_df_GO_UID.pkl")
    p.add_argument("--max-lines", type=int, default=None,
                   help="read only the first N annotation lines (test run; needs --out-dir other than the default)")
    return p


def main(argv=None, log=print):
    args = build_parser().parse_args(argv)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    if args.max_lines and out_dir.resolve() == OUTPUT_DIR.resolve():
        log("ERROR: --max-lines makes an incomplete result; give a different --out-dir so the real files are not replaced.")
        return 2
    if not Path(args.mapping).is_file():
        log(f"ERROR: mapping file not found: {args.mapping}")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    raw, map_info = read_eco_mapping(args.mapping)
    eco_info = classify_eco(raw)
    n_conflicts = sum(v["conflict"] for v in eco_info.values())
    log(f"ECO mapping: {len(eco_info)} terms, {sum(v['experimental'] for v in eco_info.values())} experimental, "
        f"{n_conflicts} with conflicting mappings (treated as not experimental)")
    if map_info["malformed_lines"]:
        log(f"WARNING: {len(map_info['malformed_lines'])} malformed mapping lines ignored: {map_info['malformed_lines'][:10]}")
    atomic_json(eco_classification_payload(args.mapping, raw, map_info, eco_info), out_dir / FILE_ECO_JSON)
    log(f"wrote {out_dir / FILE_ECO_JSON}")
    if args.eco_only:
        return 0

    if not Path(args.goa).is_file():
        log(f"ERROR: GOA file not found: {args.goa}")
        return 2
    relations = tuple(r.strip() for r in args.positive_relations.split(",") if r.strip())
    log(f"scanning {args.goa} (this reads the whole file) ...")
    try:
        full, stats, header = scan_gpa(args.goa, eco_info, max_lines=args.max_lines, log=log)
    except ValueError as exc:
        log(f"ERROR: {exc}")
        return 2
    except (EOFError, OSError, gzip.BadGzipFile) as exc:
        log(f"ERROR: the GOA file is truncated or corrupt ({exc.__class__.__name__}: {exc}). "
            "No annotation output was written or replaced.")
        return 3
    log(f"read {stats['annotation_lines_read']:,} lines in {stats['seconds']} s, kept {len(full):,}")

    positive = positive_view(full, relations)
    legacy = positive if args.legacy_view == "positive" else all_view(full)
    full = to_categories(full)

    legacy_path = out_dir / FILE_LEGACY
    backup_path = out_dir / FILE_LEGACY_BACKUP
    if legacy_path.exists() and not backup_path.exists() and not args.no_backup:
        shutil.copy2(legacy_path, backup_path)
        log(f"previous {legacy_path.name} copied to {backup_path.name}")

    atomic_pickle(full, out_dir / FILE_FULL)
    atomic_pickle(legacy, legacy_path)
    summary = summarize(full, positive, eco_info, stats)
    meta = {
        "script": SCRIPT_NAME,
        "script_version": SCRIPT_VERSION,
        "complete": not bool(args.max_lines),
        "run_finished_utc": utc_iso(time.time()),
        "run_seconds": round(time.time() - t_start, 1),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "goa_file": {"path": str(args.goa), "size_bytes": os.path.getsize(args.goa),
                     "mtime_utc": utc_iso(os.path.getmtime(args.goa)), "gpa_version": stats["gpa_version"], "layout": stats["layout"],
                     "header_lines": header[:30]},
        "eco_mapping_file": {"path": str(args.mapping), "sha256": sha256_of(args.mapping),
                             "size_bytes": os.path.getsize(args.mapping), "terms": len(eco_info),
                             "conflicting_terms": sorted(eco for eco, v in eco_info.items() if v["conflict"])},
        "options": {"positive_relations": list(relations), "legacy_view": args.legacy_view,
                    "max_lines": args.max_lines},
        "summary": summary,
        "outputs": {FILE_FULL: {"rows": int(len(full)), "sha256": sha256_of(out_dir / FILE_FULL)},
                    FILE_LEGACY: {"rows": int(len(legacy)), "sha256": sha256_of(legacy_path),
                                  "view": args.legacy_view, "columns": LEGACY_COLUMNS},
                    FILE_ECO_JSON: {"sha256": sha256_of(out_dir / FILE_ECO_JSON)}},
    }
    atomic_json(meta, out_dir / FILE_META)
    log(f"wrote {out_dir / FILE_FULL} ({len(full):,} rows) and {legacy_path} ({len(legacy):,} rows, "
        f"view: {args.legacy_view}), meta: {out_dir / FILE_META}")
    log(f"UniProtKB lines with NOT kept in the full table only: {summary['retained_uniprotkb_negated_lines']:,}")
    if summary["eco_codes_in_goa_not_in_mapping_file"]["n_codes"]:
        log("WARNING: GOA uses ECO codes the mapping file does not know "
            f"({summary['eco_codes_in_goa_not_in_mapping_file']['n_codes']} codes, "
            f"{summary['eco_codes_in_goa_not_in_mapping_file']['n_lines']:,} lines); see the meta file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
