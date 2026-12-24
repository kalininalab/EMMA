#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2-1 - UniProt: catalytic activities, cofactors, activity regulation and binding sites as evidence tables

Questions this stage answers
----------------------------
For every reviewed, annotation-score-5 UniProt enzyme:
  (a) which molecules take part in the reactions the protein catalyzes, on which side, and in which direction does the
      protein act (according to UniProt's curated physiological direction)?                    -> 2-1-uniprot_catalytic_evidence.pkl
  (b) which cofactors does UniProt list for it (COFACTOR comment, ChEBI-linked), where are its ligand binding sites,
      and which molecules does the ACTIVITY REGULATION text say inhibit or activate it?      -> 2-1-uniprot_annotation_evidence.pkl
Every statement carries its own UniProt evidence codes and the class of that evidence (experimental / curated / automatic),
so that stage 2-2 can give every protein x molecule x interaction-type row a confidence level.

Two phases (so that nothing is downloaded by accident and the parse can be repeated offline)
--------------------------------------------------------------------------------------------
1. DOWNLOAD (network, rest.uniprot.org). Same query as the old script (reviewed, protein existence 1,
   EC 1.* .. 7.*, annotationScore == 5.0). Only the parts later stages need are kept and written to
   data/raw_data/UniProt_catalytic/uniprot_catalytic_entries.jsonl.gz (+ a manifest with the query, the
   UniProt release headers and every accession that failed). If any accession failed, the manifest says
   ``complete: false`` and the parse refuses to run unless ``--allow-incomplete`` is given.
2. PARSE (offline). Reads that cache, rhea-reactions.txt, rhea2uniprot_sprot.tsv and the ECO
   classification written by stage 1, and writes the evidence table.

Output
------
data/processed_data/uniprot/2-1-uniprot_catalytic_evidence.pkl  (one row per protein x reaction x participant)
data/processed_data/uniprot/2-1-uniprot_annotation_evidence.pkl (one row per cofactor entry / binding site / regulation mention)
data/processed_data/uniprot/2-1-uniprot_proteins.pkl            (one row per protein: name, sequence, ECs; read by stage 2-2)
data/processed_data/uniprot/2-1-uniprot_catalytic_evidence.qc.json  (counts and parameters of all tables)

annotation table, Source_Kind:
  cofactor_comment    one row per cofactor of a COFACTOR comment (name, ChEBI id, evidence of that cofactor)
  binding_site        one row per "Binding site" feature (ligand name, ChEBI id, position, evidence)
  activity_regulation one row per molecule named in an ACTIVITY REGULATION sentence, with the polarity of the clause it stands in
                      (inhibition / activation), the clause, whether the clause is hedged ("may", "probably") and whether another
                      clause of the same sentence says the opposite without naming a molecule. Clauses that say "not inhibited by X",
                      "but not by X" are skipped. The text is read clause by clause; molecules are only NAMED here (candidate
                      strings), they get an identity and a structure in stage 2-2.

Key columns: Uni_SwissProt, Rhea_Master_ID, Direction (LR / RL / both / unknown), Side, Claim_Type
(substrate / product / participant), ChEBI_ID, Participant_Name, Compartment, Redox, EC_Number,
Evidence_Codes, Reaction_Evidence (exp / not_exp), GO_Exp_Support.
The old file 2-1-uniprot_enz_sub.pkl is no longer written; nothing but the old 2-2 read it.

What changed compared with the old script (AI_Agents/2026-12-24_Codex_to_Claude_GO_and_UniProt_review.md)
----------------------------------------------------------------------------------------------------
* The old script split the reaction NAME on every ``=``, kept the right-hand side only and called it
  "substrate". For P00352 that made acetate and NADH the "substrates". Now both sides come from Rhea's
  equation (ChEBI ids, stoichiometry), and the role comes from the PROTEIN-SPECIFIC direction:
    LR   left side = substrate, right side = product (equation of the directional Rhea entry)
    RL   the directional entry is already written input-first: left = substrate (no second flip)
    both LR and RL (reversible)  both sides are substrates
    unknown  no curated direction: role ``participant`` (kept as evidence, not a substrate)
* Direction comes from rhea2uniprot_sprot.tsv (release-matched with rhea-reactions.txt); UniProt's own
  physiologicalReactions block is read as a cross-check and as fallback for accessions missing there.
* Names are no longer parsed for identity. Compartments (``cholate(in)`` / ``cholate(out)``) and redox
  state (``oxidized`` / ``reduced`` ferredoxin) are kept. ``RHEA:16237`` (``omega=180``) no longer breaks.
* No name-substring filter (the "phosphate" rule dropped D-glucose 6-phosphate). Typing molecules by ChEBI id
  happens in stage 2-2.
* The reaction's own evidence is classified directly from the ECO mapping (stage 1 JSON), not through
  whichever ECO codes happen to occur in the GOA file. Positive GO evidence (UniProtKB, not NOT, enables)
  is added as a separate column, ``GO_Exp_Support``.
* EC number: the reaction's own EC; else the EC(s) of the protein that Rhea lists for that reaction; else
  the protein's only EC; else all of them with ``EC_Source = entry_all`` (ambiguous).
* Paths are relative to this file, requests have timeouts, failed accessions are written down.

Run:  python "2-1-Uniprot_Extract_Catalytic Activities.py"              (download if needed, then parse)
      python "2-1-Uniprot_Extract_Catalytic Activities.py" --parse-only   (never touches the network)
      python "2-1-Uniprot_Extract_Catalytic Activities.py" --refresh      (download again)
Needs stage 1 first:  python 1-Search_GO_annotation.py --eco-only   (seconds) or the full run.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_NAME = "2-1-Uniprot_Extract_Catalytic Activities.py"
SCRIPT_VERSION = "2026-12-24-stage2-1-v3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_data" / "uniprot"
CACHE_DIR = RAW_DATA_DIR / "UniProt_catalytic"
CACHE_FILE = CACHE_DIR / "uniprot_catalytic_entries.jsonl.gz"
MANIFEST_FILE = CACHE_DIR / "uniprot_catalytic_manifest.json"
RHEA_REACTIONS_FILE = RAW_DATA_DIR / "rhea-reactions.txt"
RHEA2UNIPROT_FILE = RAW_DATA_DIR / "rhea2uniprot_sprot.tsv"
RHEA2GO_FILE = RAW_DATA_DIR / "rhea2go.tsv"
GO_DIR = RAW_DATA_DIR / "GOA_data"
ECO_JSON_FILE = GO_DIR / "eco_evidence_classification.json"
GO_FULL_FILE = GO_DIR / "experimental_df_GO_full.pkl"
OUTPUT_FILE = PROCESSED_DIR / "2-1-uniprot_catalytic_evidence.pkl"
QC_FILE = PROCESSED_DIR / "2-1-uniprot_catalytic_evidence.qc.json"

SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
ENTRY_URL = "https://rest.uniprot.org/uniprotkb/{accession}"
EC_CLASSES = [f"{i}.*" for i in range(1, 8)]
MIN_ANNOTATION_SCORE = 5.0
KEPT_COMMENT_TYPES = ("CATALYTIC ACTIVITY", "COFACTOR", "ACTIVITY REGULATION")
KEPT_FEATURE_TYPES = ("Binding site",)
REQUEST_TIMEOUT = (10, 90)  # connect, read (seconds)
ANNOTATION_FILE = PROCESSED_DIR / "2-1-uniprot_annotation_evidence.pkl"
PROTEIN_FILE = PROCESSED_DIR / "2-1-uniprot_proteins.pkl"
PROTEIN_COLUMNS = ["Uni_SwissProt", "Protein_Name", "Protein_Sequence", "Sequence_Length", "EC_Numbers", "Annotation_Score"]

# UniProt evidence codes of statements that a curator asserted without an experiment behind them ("manual assertion" codes).
# Experimental codes are NOT listed here: they come from the ECO classification written by stage 1. Any code that is neither
# experimental nor listed here counts as automatic (ECO:0000256 / 0000259 / 0000313 / 0000501 ... = rule or import without a curator).
MANUAL_ASSERTION_ECO = frozenset({
    "ECO:0000250",  # sequence similarity evidence used in manual assertion ("By similarity")
    "ECO:0000255",  # match to sequence model evidence used in manual assertion (HAMAP / PROSITE rule, curator-checked)
    "ECO:0000305",  # curator inference used in manual assertion
    "ECO:0000303",  # non-traceable author statement used in manual assertion
    "ECO:0000312",  # imported information used in manual assertion
    "ECO:0000244",  # combinatorial evidence used in manual assertion
})

OUTPUT_COLUMNS = [
    "Uni_SwissProt", "Protein_Name", "Protein_Sequence", "Annotation_Score",
    "Reaction_Text", "Rhea_Master_ID", "Rhea_Directional_IDs", "Rhea_Comp_IDs",
    "Direction", "Applied_Direction", "Direction_Source", "Direction_JSON", "Equation_Source",
    "Side", "Claim_Type", "Participant_Token", "ChEBI_ID", "Stoichiometry",
    "Participant_Name", "Participant_Name_Raw", "Compartment", "Redox", "Participant_Kind",
    "Reaction_Is_Transport", "EC_Number", "EC_Source",
    "Evidence_Codes", "Evidence_References", "Direction_Evidence_Codes", "Reaction_Evidence", "Evidence_Class",
    "GO_Exp_Support", "Comment_Index",
]

ANNOTATION_COLUMNS = [
    "Uni_SwissProt", "Protein_Name", "Source_Kind", "Comment_Index", "Item_Index", "Clause_Index", "Polarity", "Pattern",
    "ChEBI_ID", "Molecule_Name_Raw", "Mention_Candidates", "Item_Text", "Clause_Text", "Evidence_Codes", "Evidence_References",
    "Evidence_Class", "Experimental", "Hedged", "Elided_Conflict", "Position_Start", "Position_End", "Detail",
]


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def atomic_json(obj, path):
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"))


def atomic_pickle(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_pickle(tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# Rhea: reactions, directions
# ----------------------------------------------------------------------------
_OP_RE = re.compile(r" (<=>|=>|=) ")
_TERM_RE = re.compile(r"^(?:(\d+) )?(\S+)$")
_CHEBI_RE = re.compile(r"^CHEBI:\d+$")
_COMP_RE = re.compile(r"\((in|out)\)$")
_REDOX_RE = re.compile(r"^(oxidized|reduced) ")


def _parse_equation_side(text):
    """'2 CHEBI:15378 + CHEBI:1,CHEBI:2' -> [(2, 'CHEBI:15378'), (1, 'CHEBI:1,CHEBI:2')]; None if a term does not parse."""
    out = []
    for term in text.split(" + "):
        m = _TERM_RE.match(term.strip())
        if not m:
            return None
        out.append((int(m.group(1) or 1), m.group(2)))
    return out


def _make_participant(side, stoich, token, name_raw):
    ids = token.split(",")
    if len(ids) == 1 and _CHEBI_RE.match(ids[0]):
        kind, chebi = "single", ids[0]
    elif all(_CHEBI_RE.match(i) for i in ids):
        kind, chebi = "composite", None  # several ChEBI parts make up one participant (residue sets, clusters)
    else:
        kind, chebi = "unparsed", None
    name = compartment = redox = None
    if name_raw is not None:
        m = _COMP_RE.search(name_raw)
        compartment = m.group(1) if m else None
        name = _COMP_RE.sub("", name_raw).strip()
        r = _REDOX_RE.match(name)
        redox = r.group(1) if r else None
    return {"side": side, "stoich": stoich, "token": token, "chebi_id": chebi, "kind": kind,
            "name_raw": name_raw, "name": name, "compartment": compartment, "redox": redox}


def parse_rhea_text(text):
    """Parse the text of rhea-reactions.txt -> {rhea_id(int): entry dict}.

    entry: id, op ('=', '=>', '<=>'), definition, equation, ec (list), left / right (participants),
    names_aligned (bool), transport (bool), problems (list).
    """
    entries = {}
    for block in text.split("\n///"):
        if not block.strip():
            continue
        fields, current = {}, None
        for line in block.split("\n"):
            if not line.strip():
                continue
            key, value = line[:12].strip(), line[12:].strip()
            if key:
                current = key
                fields[current] = value
            elif current:
                fields[current] += " " + value
        if "ENTRY" not in fields or "EQUATION" not in fields:
            continue
        m_id = re.search(r"RHEA:(\d+)", fields["ENTRY"])
        if not m_id:
            continue
        rid = int(m_id.group(1))
        equation, definition = fields["EQUATION"], fields.get("DEFINITION", "")
        problems = []
        m_op = _OP_RE.search(equation)
        if not m_op:
            entries[rid] = {"id": rid, "op": None, "definition": definition, "equation": equation, "ec": [],
                            "left": [], "right": [], "names_aligned": False, "transport": False,
                            "problems": ["no operator in equation"]}
            continue
        op = m_op.group(1)
        sep = f" {op} "
        left_eq = _parse_equation_side(equation.split(sep, 1)[0])
        right_eq = _parse_equation_side(equation.split(sep, 1)[1]) if equation.count(sep) == 1 else None
        if left_eq is None or right_eq is None:
            problems.append("equation terms do not parse")
            left_eq, right_eq = left_eq or [], right_eq or []
        names_left = names_right = None
        if definition.count(sep) == 1:
            dl, dr = definition.split(sep)
            names_left, names_right = dl.split(" + "), dr.split(" + ")
        aligned = (names_left is not None and len(names_left) == len(left_eq) and len(names_right) == len(right_eq))
        if not aligned:
            problems.append("definition and equation terms do not line up; names left empty")

        def build(side, eq_terms, names):
            parts = []
            for i, (stoich, token) in enumerate(eq_terms):
                raw = None
                if aligned:
                    raw = names[i].strip()
                    if stoich > 1:
                        raw = re.sub(rf"^{stoich} ", "", raw)
                parts.append(_make_participant(side, stoich, token, raw))
            return parts

        left, right = build("left", left_eq, names_left), build("right", right_eq, names_right)
        entries[rid] = {"id": rid, "op": op, "definition": definition, "equation": equation,
                        "ec": fields.get("ENZYME", "").split(), "left": left, "right": right,
                        "names_aligned": aligned, "transport": any(p["compartment"] for p in left + right),
                        "problems": problems}
    return entries


def load_rhea_reactions(path):
    with open(path, "r", encoding="utf-8") as fh:
        return parse_rhea_text(fh.read())


def load_direction_tables(path):
    """rhea2uniprot_sprot.tsv -> (pairs, rhea_to_master).

    pairs[(accession, master_id)] = {'UN': id, 'LR': id, 'RL': id} (only the directions present).
    """
    df = pd.read_csv(path, sep="\t", dtype={"RHEA_ID": "int64", "MASTER_ID": "int64", "DIRECTION": str, "ID": str})
    pairs = defaultdict(dict)
    for rid, direction, master, acc in zip(df["RHEA_ID"], df["DIRECTION"], df["MASTER_ID"], df["ID"]):
        pairs[(acc, int(master))][direction] = int(rid)
    rhea_to_master = dict(zip(df["RHEA_ID"].astype(int), df["MASTER_ID"].astype(int)))
    return dict(pairs), rhea_to_master


def derive_master_map(rhea):
    """Rhea numbers each reaction as master N, left-to-right N+1, right-to-left N+2, bidirectional N+3.

    True for all 18,558 masters in rhea-reactions.txt (checked when this was written). Returns
    {rhea id: master id} for every entry that follows the rule, so that a UniProt comment citing a
    directional id can still be mapped to its master even when no protein uses that id.
    """
    out = {}
    for rid, entry in rhea.items():
        if entry["op"] == "=":
            out[rid] = rid
            for k, op in ((1, "=>"), (2, "=>"), (3, "<=>")):
                other = rhea.get(rid + k)
                if other is not None and other["op"] == op:
                    out[rid + k] = rid
    return out


def load_master_to_go(path):
    df = pd.read_csv(path, sep="\t", dtype={"RHEA_ID": "int64", "MASTER_ID": "int64", "ID": str})
    out = defaultdict(set)
    for master, go in zip(df["MASTER_ID"], df["ID"]):
        out[int(master)].add(go)
    return dict(out)


def load_positive_go(path, accessions):
    """accession -> set(GO terms): UniProtKB, not negated, relation enables, experimental evidence."""
    if not Path(path).is_file():
        return None
    full = pd.read_pickle(path, compression=None)
    keep = (full["DB"].astype(str) == "UniProtKB") & (~full["Negated"].astype(bool)) & (full["Relation"].astype(str) == "enables")
    sub = full.loc[keep, ["DB_Object_ID", "GO_ID"]]
    sub = sub[sub["DB_Object_ID"].isin(set(accessions))]
    out = defaultdict(set)
    for acc, go in zip(sub["DB_Object_ID"], sub["GO_ID"]):
        out[str(acc)].add(str(go))
    return dict(out)


def load_eco_classification(path):
    """ECO id -> experimental (bool), from the JSON written by stage 1."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return {eco: bool(v["experimental"]) for eco, v in payload["eco"].items()}, payload


# ----------------------------------------------------------------------------
# UniProt JSON: trimming for the cache, tolerant readers for the comments
# ----------------------------------------------------------------------------
def trim_entry(detail):
    """Keep what the pipeline needs from a full UniProtKB JSON entry (raw comment JSON is kept untouched)."""
    desc = detail.get("proteinDescription", {}) or {}
    rec = desc.get("recommendedName", {}) or {}
    seq = detail.get("sequence", {}) or {}
    org = detail.get("organism", {}) or {}
    return {
        "accession": detail.get("primaryAccession"),
        "entry_name": detail.get("uniProtkbId"),
        "entry_type": detail.get("entryType"),
        "annotation_score": detail.get("annotationScore"),
        "protein_existence": detail.get("proteinExistence"),
        "organism": {"scientificName": org.get("scientificName"), "taxonId": org.get("taxonId")},
        "protein_name": (rec.get("fullName", {}) or {}).get("value"),
        "ec_numbers": sorted({ec.get("value") for ec in rec.get("ecNumbers", []) or [] if ec.get("value")}),
        "sequence": seq.get("value", ""),
        "sequence_length": seq.get("length"),
        "comments": [c for c in detail.get("comments", []) or [] if c.get("commentType") in KEPT_COMMENT_TYPES],
        "features": [f for f in detail.get("features", []) or [] if f.get("type") in KEPT_FEATURE_TYPES],
    }


_RHEA_RE = re.compile(r"^RHEA:(\d+)$")
_COMP_ID_RE = re.compile(r"^RHEA-COMP:\d+$")


def reaction_rhea_ids(reaction):
    """-> (list of Rhea reaction ids (int), list of RHEA-COMP ids (str)) from reactionCrossReferences."""
    ids, comps = [], []
    for xref in reaction.get("reactionCrossReferences", []) or []:
        if xref.get("database") != "Rhea":
            continue
        value = str(xref.get("id", ""))
        m = _RHEA_RE.match(value)
        if m:
            ids.append(int(m.group(1)))
        elif _COMP_ID_RE.match(value):
            comps.append(value)
    return ids, comps


def reaction_evidence(reaction):
    """Evidence codes and references of any UniProt JSON object that carries an ``evidences`` list."""
    evs = reaction.get("evidences", []) or []
    codes = sorted({e["evidenceCode"] for e in evs if e.get("evidenceCode")})
    refs = sorted({f"{e['source']}:{e['id']}" for e in evs if e.get("source") and e.get("id")})
    return codes, refs


def evidence_class(codes, eco_experimental):
    """experimental (any experimental ECO code, classified by stage 1) > curated (manual-assertion code) > automatic > none."""
    if any(eco_experimental.get(c, False) for c in codes):
        return "experimental"
    if any(c in MANUAL_ASSERTION_ECO for c in codes):
        return "curated"
    return "automatic" if codes else "none"


_DIRECTION_KEYS = ("physiologicalReactions", "physiologicalDirections", "physiologicalDirection")


def _norm_direction(value):
    v = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    return {"left-to-right": "LR", "right-to-left": "RL", "lr": "LR", "rl": "RL"}.get(v)


def json_directions(comment):
    """Physiological direction items of a catalytic comment, tolerant of the key names.

    Returns (list of (direction 'LR'/'RL', rhea id or None, [evidence codes])), n_items_not_understood).
    The live JSON could not be checked when this was written; unknown shapes are counted, not guessed.
    """
    items = None
    for key in _DIRECTION_KEYS:
        if key in comment:
            items = comment[key]
            break
    if items is None:
        return [], 0
    if isinstance(items, dict):
        items = [items]
    out, bad = [], 0
    for item in items or []:
        if not isinstance(item, dict):
            bad += 1
            continue
        direction = _norm_direction(item.get("directionType") or item.get("direction") or item.get("physiologicalDirection"))
        xrefs = item.get("reactionCrossReferences")
        if xrefs is None and item.get("reactionCrossReference") is not None:
            xrefs = [item["reactionCrossReference"]]
        rid = None
        for xref in xrefs or []:
            m = _RHEA_RE.match(str((xref or {}).get("id", "")))
            if m:
                rid = int(m.group(1))
                break
        codes = sorted({e["evidenceCode"] for e in item.get("evidences", []) or [] if e.get("evidenceCode")})
        if direction is None:
            bad += 1
            continue
        out.append((direction, rid, codes))
    return out, bad


def combine_directions(items):
    dirs = {d for d, _, _ in items}
    if dirs == {"LR", "RL"}:
        return "both"
    if dirs == {"LR"}:
        return "LR"
    if dirs == {"RL"}:
        return "RL"
    return ""


# ----------------------------------------------------------------------------
# Direction and participants
# ----------------------------------------------------------------------------
def determine_direction(accession, master, pairs, json_dir):
    """-> (direction, source, directional_ids dict {'LR': id, 'RL': id})."""
    rec = pairs.get((accession, master))
    if rec is not None:
        has_lr, has_rl = "LR" in rec, "RL" in rec
        if has_lr or has_rl:
            direction = "both" if has_lr and has_rl else "LR" if has_lr else "RL"
            return direction, "rhea2uniprot_sprot", {k: v for k, v in rec.items() if k in ("LR", "RL")}
    if json_dir:
        return json_dir, "uniprot_json", {}
    return "unknown", "rhea2uniprot_sprot" if rec is not None else "none", {}


def expand_reaction(master, direction, directional_ids, rhea):
    """-> (equation_source, [participant dict + role]) or (None, []) when the Rhea entry is missing."""
    master_entry = rhea.get(master)
    if master_entry is None or master_entry["op"] is None:
        return None, []

    def tag(parts, role):
        return [dict(p, role=role, applied_direction=direction) for p in parts]

    if direction == "LR":
        entry = rhea.get(directional_ids.get("LR"))
        source = "directional_entry"
        if entry is None or entry["op"] != "=>":
            entry, source = master_entry, "master_fallback"
        return source, tag(entry["left"], "substrate") + tag(entry["right"], "product")
    if direction == "RL":
        entry = rhea.get(directional_ids.get("RL"))
        if entry is not None and entry["op"] == "=>":
            return "directional_entry", tag(entry["left"], "substrate") + tag(entry["right"], "product")
        # fallback: master equation read right to left
        right_as_left = [dict(p, side="left") for p in master_entry["right"]]
        left_as_right = [dict(p, side="right") for p in master_entry["left"]]
        return "master_swapped", tag(right_as_left, "substrate") + tag(left_as_right, "product")
    if direction == "both":
        # Preserve the substrate and product of each orientation separately.
        return "bidirectional", (
            expand_reaction(master, "LR", directional_ids, rhea)[1]
            + expand_reaction(master, "RL", directional_ids, rhea)[1]
        )
    return "master", tag(master_entry["left"], "participant") + tag(master_entry["right"], "participant")


def resolve_ec(reaction, entry_ecs, rhea_entry):
    """-> (ec string, source)."""
    own = reaction.get("ecNumber")
    if own:
        return own, "reaction"
    entry_ecs = list(entry_ecs or [])
    rhea_ecs = set(rhea_entry["ec"]) if rhea_entry else set()
    both = sorted(set(entry_ecs) & rhea_ecs)
    if both:
        return ",".join(both), "entry_and_rhea"
    if len(entry_ecs) == 1:
        return entry_ecs[0], "entry_single"
    if entry_ecs:
        return ",".join(entry_ecs), "entry_all"
    return "", "none"


# ----------------------------------------------------------------------------
# Evidence table
# ----------------------------------------------------------------------------
def build_evidence_table(entries, rhea, pairs, rhea_to_master, eco_experimental, master_to_go=None, go_by_acc=None,
                         min_annotation_score=MIN_ANNOTATION_SCORE):
    """entries: iterable of trimmed entries. Returns (DataFrame, qc counters dict)."""
    qc = Counter()
    rows = []
    dir_pairs = {}
    master_of = derive_master_map(rhea)
    master_of.update(rhea_to_master)  # the explicit table wins where both exist
    for entry in entries:
        acc = entry["accession"]
        qc["entries"] += 1
        if entry.get("annotation_score") is not None and entry["annotation_score"] < min_annotation_score:
            qc["entries_below_score_skipped"] += 1
            continue
        comment_index = -1
        for comment in entry.get("comments", []):
            if comment.get("commentType") != "CATALYTIC ACTIVITY" or "reaction" not in comment:
                continue
            comment_index += 1
            qc["catalytic_comments"] += 1
            reaction = comment["reaction"]
            ids, comps = reaction_rhea_ids(reaction)
            if not ids:
                qc["comments_without_rhea_id"] += 1
                continue
            codes, refs = reaction_evidence(reaction)
            exp = any(eco_experimental.get(c, False) for c in codes)
            ev_class = evidence_class(codes, eco_experimental)
            unknown_codes = [c for c in codes if c not in eco_experimental]
            if unknown_codes:
                qc["comments_with_eco_code_missing_in_mapping"] += 1
            jitems, bad = json_directions(comment)
            if bad:
                qc["json_direction_items_not_understood"] += bad
            if jitems:
                qc["comments_with_json_direction"] += 1
            for cited in ids:
                master = master_of.get(cited, cited)
                matched_directions = [(d, rid, cs) for d, rid, cs in jitems
                                      if (rid is None and len(ids) == 1) or
                                      (rid is not None and master_of.get(rid, rid) == master)]
                json_dir = combine_directions(matched_directions)
                if master != cited:
                    qc["cited_rhea_id_was_directional_mapped_to_master"] += 1
                direction, dsource, dir_ids = determine_direction(acc, master, pairs, json_dir)
                if dsource == "rhea2uniprot_sprot" and json_dir and json_dir != direction:
                    qc["direction_tsv_vs_json_disagree"] += 1
                elif dsource == "rhea2uniprot_sprot" and json_dir:
                    qc["direction_tsv_vs_json_agree"] += 1
                equation_source, participants = expand_reaction(master, direction, dir_ids, rhea)
                if not participants:
                    qc["masters_missing_in_rhea_file"] += 1
                    continue
                if equation_source in ("master_fallback", "master_swapped"):
                    qc["equation_fallback_used"] += 1
                master_entry = rhea[master]
                ec, ec_source = resolve_ec(reaction, entry.get("ec_numbers"), master_entry)
                go_support = pd.NA
                if go_by_acc is not None and master_to_go is not None:
                    go_support = bool(master_to_go.get(master, set()) & go_by_acc.get(acc, set()))
                dir_pairs[(acc, master)] = direction
                for p in participants:
                    direction_codes = sorted({c for d, _, cs in matched_directions if d == p["applied_direction"] for c in cs})
                    rows.append({
                        "Uni_SwissProt": acc, "Protein_Name": entry.get("protein_name") or "No name available",
                        "Protein_Sequence": entry.get("sequence", ""), "Annotation_Score": entry.get("annotation_score"),
                        "Reaction_Text": reaction.get("name", ""), "Rhea_Master_ID": master,
                        "Rhea_Directional_IDs": ",".join(str(dir_ids[k]) for k in ("LR", "RL") if k in dir_ids),
                        "Rhea_Comp_IDs": ",".join(comps), "Direction": direction, "Applied_Direction": p["applied_direction"], "Direction_Source": dsource,
                        "Direction_JSON": json_dir, "Equation_Source": equation_source,
                        "Side": p["side"], "Claim_Type": p["role"], "Participant_Token": p["token"],
                        "ChEBI_ID": p["chebi_id"], "Stoichiometry": p["stoich"], "Participant_Name": p["name"],
                        "Participant_Name_Raw": p["name_raw"], "Compartment": p["compartment"], "Redox": p["redox"],
                        "Participant_Kind": p["kind"], "Reaction_Is_Transport": master_entry["transport"],
                        "EC_Number": ec, "EC_Source": ec_source, "Evidence_Codes": codes, "Evidence_References": refs,
                        "Direction_Evidence_Codes": direction_codes, "Reaction_Evidence": "exp" if exp else "not_exp",
                        "Evidence_Class": ev_class, "GO_Exp_Support": go_support, "Comment_Index": comment_index,
                    })
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if len(df):
        df["Rhea_Master_ID"] = df["Rhea_Master_ID"].astype("int64")
        df["GO_Exp_Support"] = df["GO_Exp_Support"].astype("boolean")
    qc["evidence_rows"] = len(df)
    qc["protein_reaction_pairs"] = len(dir_pairs)
    for d in ("LR", "RL", "both", "unknown"):
        qc[f"pairs_direction_{d}"] = sum(1 for v in dir_pairs.values() if v == d)
    return df, dict(qc)


# ----------------------------------------------------------------------------
# Annotation evidence: COFACTOR comments, binding sites, ACTIVITY REGULATION text
# ----------------------------------------------------------------------------
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ω": "omega", "κ": "kappa", "μ": "mu"}
_CHEBI_ANY = re.compile(r"CHEBI:(\d+)", re.IGNORECASE)


def normalize_name(value):
    """Key form of a molecule name. Stage 2-2 uses the same function for the name tables (a test keeps the two identical)."""
    s = unicodedata.normalize("NFKC", str(value))
    for ch, rep in _GREEK.items():
        s = s.replace(ch, rep)
    for ch in "\u2019\u2018`\u00b4":
        s = s.replace(ch, "'")
    for ch in "\u2010\u2011\u2012\u2013\u2014\u2212":
        s = s.replace(ch, "-")
    return re.sub(r"\s+", " ", s.casefold()).strip(" \t.,;:")


def chebi_from(value):
    """'ChEBI:CHEBI:57540', 'CHEBI:57540', 'chebi:57540' -> 'CHEBI:57540'; anything else -> None."""
    m = _CHEBI_ANY.search(str(value or ""))
    return f"CHEBI:{int(m.group(1))}" if m else None


# ---- ACTIVITY REGULATION text -> (polarity, molecule mention)
# What is read: "Inhibited by X, Y and Z", "X inhibits ...", "X is a competitive inhibitor", "feedback inhibition by X",
# "inhibitors include X", "Activated by X and inhibited by Y". What is NOT read: negated clauses ("not inhibited by X", "but not by X"),
# sentences without a named molecule, effects of phosphorylation / binding of a protein. A clause that names no molecule but states the
# opposite polarity of another clause ("... enhance the enzyme at low concentration, but inhibit it at high concentration") marks the
# molecules of the other clause as conflicting. Quality on the 6,133 inhibitor sentences of the old 7-1 file: see AI_Agents notes.
_REF_PAREN = re.compile(r"\s*\((?:PubMed|Ref\.|By similarity|Probable|Potential|Publication)[^)]*\)", re.I)
_SENT_SPLIT = re.compile(r"(?<=[a-z0-9\)\]])\.\s+(?=[A-Z])")
_CLAUSE_SPLIT = re.compile(
    r"\s*;\s*|,?\s+(?:but|whereas|while|although|though|however)\b,?\s*|,\s+(?:and\s+)?(?=not\b)|\s+and\s+(?=not\b)", re.I)
_ADV = (r"(?:is|are|was|were|also|strongly|weakly|partially|completely|competitively|allosterically|specifically|slightly|"
        r"moderately|reversibly|irreversibly|potently|synergistically|effectively|directly)")
_VERBS_PASSIVE = r"(?:inhibited|activated|stimulated|enhanced|potentiated|blocked|abolished|suppressed)"
_SPLIT_BEFORE_PASSIVE = re.compile(r",?\s+and\s+(?=(?:" + _ADV + r"\s+)*" + _VERBS_PASSIVE + r"\b)", re.I)
_NEGATED = re.compile(
    r"^(?:and\s+|or\s+)?(?:not|no|neither|nor|never)\b|\b(?:is|are|was|were|does|do|did|has|have|been)\s+not\b|n't\b|"
    r"\b(?:unaffected|insensitive|resistant|unchanged|not\s+affected|no\s+effect|without\s+effect|not\s+inhibited|not\s+activated)\b", re.I)
_HEDGE = re.compile(
    r"\b(?:may|might|could|possibly|probably|presumably|likely|potentially|putatively|suggest\w*|appears?|seems?|"
    r"thought\s+to|expected\s+to|predicted|perhaps|speculat\w+)\b", re.I)
_POLARITY = {
    "inhibited": "inhibition", "blocked": "inhibition", "abolished": "inhibition", "suppressed": "inhibition",
    "inhibition": "inhibition", "inhibit": "inhibition", "inhibits": "inhibition", "blocks": "inhibition", "block": "inhibition",
    "abolish": "inhibition", "abolishes": "inhibition", "suppress": "inhibition", "suppresses": "inhibition",
    "inhibitor": "inhibition", "inhibitors": "inhibition", "antagonist": "inhibition", "antagonists": "inhibition",
    "blocker": "inhibition", "blockers": "inhibition",
    "activated": "activation", "stimulated": "activation", "enhanced": "activation", "potentiated": "activation",
    "activation": "activation", "stimulation": "activation", "potentiation": "activation",
    "activate": "activation", "activates": "activation", "stimulate": "activation", "stimulates": "activation",
    "enhance": "activation", "enhances": "activation", "potentiate": "activation", "potentiates": "activation",
    "activator": "activation", "activators": "activation", "agonist": "activation", "agonists": "activation",
}
_PASSIVE = re.compile(r"\b(?P<verb>" + _VERBS_PASSIVE + r")\b(?P<gap>[^,;:()]{0,48}?)\s+by\s+(?P<list>.+)$", re.I)
_NOMINAL = re.compile(r"\b(?P<verb>inhibition|activation|stimulation|potentiation)\b(?P<gap>[^,;:()]{0,30}?)\s+by\s+(?P<list>.+)$", re.I)
_COPULAR = re.compile(
    r"^(?P<list>.+?)\s+(?:is|are|acts?|functions?|serves?|behaves?)(?:\s+also)?(?:\s+as)?\s+(?:an?\s+|the\s+)?"
    r"(?:[\w\-/]+\s+){0,3}?(?P<verb>inhibitors?|activators?|antagonists?|agonists?|blockers?)\b", re.I)
_INCLUDE = re.compile(r"\b(?P<verb>inhibitors?|activators?)\s+(?:include|including|such\s+as|like|are|is)\s+(?P<list>.+)$", re.I)
_AGENT_VERB = r"(?:inhibits?|activates?|stimulates?|enhances?|blocks?|potentiates?|abolish(?:es)?|suppress(?:es)?)"
_AGENT_ADV = (r"(?:also|can|may|might|could|strongly|weakly|potently|moderately|specifically|competitively|allosterically|"
              r"reversibly|irreversibly|slightly|partially|completely|synergistically|effectively|directly|indirectly|probably|possibly)")
_AGENTIVE = re.compile(r"^(?P<list>.+?)\s+(?:" + _AGENT_ADV + r"\s+)*(?P<verb>" + _AGENT_VERB + r")\b", re.I)
_ELIDED_AGENT = re.compile(r"^(?:(?:" + _AGENT_ADV + r"|and|or|but)\s+)*" + _AGENT_VERB + r"\b", re.I)
_STOP = re.compile(
    r"\s+(?:in|at|with|when|while|whereas|since|because|which|that|through|via|due|thereby|thus|leading|resulting|likely|"
    r"probably|only|during|after|before|from|as|for|on|upon|than|if|unless|except|where|whose|though|although|but|not|to|"
    r"into|within|without|under|over|between|toward|towards|against|by)\b", re.I)
_CONTINUE_BY = re.compile(r"(?:,|\band\b|\bor\b|\band\s+also\b|\bas\s+well\s+as\b)\s+(?:also\s+)?by\s+", re.I)
_SUCH_AS = re.compile(r"\b(?:such\s+as|including|like|e\.g\.?|especially|notably|particularly|namely)\s+(?P<rest>.+)$", re.I)
_SPLIT_ITEMS = re.compile(r",\s+(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+|\s*;\s*|\s+&\s+|\s+plus\s+", re.I)
_DESCRIPTOR = re.compile(
    r"^(?:(?:the|a|an|some|various|several|other|both|either|these|those|high|low)\s+)?(?:[\w\-]+\s+){0,3}?"
    r"(?:inhibitors?|activators?|compounds?|drugs?|antibiotics?|antagonists?|agonists?|agents?|molecules?|reagents?|"
    r"chelators?|analogs?|analogues?|derivatives?)\s+(?P<name>\S.*)$", re.I)
_LEAD_WORDS = re.compile(r"^(?:the|a|an|some|excess|elevated|saturating|millimolar|micromolar|nanomolar|increasing|increased|"
                         r"high|low|both|either|also|all|any|these|those|only|mainly|mostly|particularly)\s+", re.I)
_LEAD_CONC = re.compile(r"^(?:concentrations?|levels?|amounts?)\s+of\s+", re.I)
_QUANTITY = re.compile(r"^\d+(?:[.,]\d+)?\s*(?:[mµun]M|M|mg/ml|%)\s+", re.I)
_NEG_START = re.compile(r"^(?:not|but|except|excluding|other\s+than|without|no)\b", re.I)
_NOISE_ITEM = re.compile(r"=|\d+(?:[.,]\d+)?\s*(?:[mµun]M|%|mg|µg|ug|°C|h|min|s|fold)\b|^\([^()]*\)$|^\W+$", re.I)
_PREPOSITIONS = {"of", "in", "for", "to", "from", "on", "at", "with", "by", "into", "within", "without", "than", "as"}
_VERBISH = {"is", "are", "was", "were", "binds", "bind", "has", "have", "can", "may", "will", "does", "do", "being", "been",
            "inhibits", "inhibit", "activates", "activate"}
_GENERIC = {"and", "or", "also", "both", "either", "interaction", "interactions", "its", "their", "derivatives", "analogs", "analogues",
            "other", "others", "metal ions", "metal ion", "divalent cations", "divalent metal ions", "heavy metals", "cations", "salts",
            "salt", "detergents", "substrate", "substrates", "product", "products", "inhibitors", "inhibitor", "reducing agents",
            "compounds", "compound", "ligand", "ligands", "excess substrate", "excess product", "high concentrations", "the enzyme",
            "enzyme", "itself", "phosphorylation", "dephosphorylation", "ubiquitination", "binding", "protein", "proteins", "light",
            "heat", "temperature", "oxidation", "reduction", "acidic ph", "alkaline ph", "ph", "low ph", "high ph", "it", "them",
            "this", "that", "inhibited", "activated", "moderately", "partially", "modestly", "slightly", "weakly", "strongly", "such",
            "its derivatives", "their derivatives", "acetylation", "methylation", "glycosylation", "different", "divalent cations different"}
_BLANK = "\x07"
_TRAILING_CONJUNCTION = re.compile(r"\s+(?:and|or|and/or)$", re.I)
_LEADING_REMARK = re.compile(r"^\((?=[^()]*\s)[^()]*[A-Za-z][^()]*\)\s+(?=\S)")  # "(to a lesser extent) Zn(2+)"; not "(2S,3R)-..." or "(+)-catechin"
_ION_WORD = re.compile(r"^(?P<ion>\S*\((?:\d+)?[+-]\)|[A-Z][a-z]?\d*[+-])\s+(?:ions?|cations?|anions?)$")


def _strip_item(item):
    item = item.strip(" \t.,;:")
    item = _QUANTITY.sub("", item)
    for _ in range(4):
        before = item
        item = _LEAD_WORDS.sub("", item)
        item = _LEAD_CONC.sub("", item)
        if item == before:
            break
    m = _DESCRIPTOR.match(item)
    if m:  # "the serine protease inhibitor PMSF" -> "PMSF"
        item = m.group("name")
        for _ in range(3):
            before = item
            item = _LEAD_WORDS.sub("", item)
            if item == before:
                break
    item = item.strip(" \t.,;:")
    item = _TRAILING_CONJUNCTION.sub("", item)  # "Cu(2+) and" (the list continues in a clause that has no molecule)
    item = _LEADING_REMARK.sub("", item)
    while item.endswith(")") and item.count(")") > item.count("("):  # the closing bracket of "(such as A, B and C)"
        item = item[:-1].rstrip(" \t.,;:")
    while item.startswith("(") and item.count("(") > item.count(")"):
        item = item[1:].lstrip()
    return item


def mention_candidates(item):
    """Strings to look the mention up with, most specific first: the item itself, the item without a trailing parenthesis, and the
    parenthesis when it looks like an abbreviation or identifier ("N-ethylmaleimide (NEM)" -> NEM). "Zn(2+)" keeps its charge."""
    base = alias = None
    m = re.search(r"\s\(([^()]*[A-Za-z][^()]*)\)\s*$", item)
    if m:
        base, alias = item[:m.start()].strip(), m.group(1).strip()
        if " " in alias or len(alias) > 24 or not re.search(r"[A-Z0-9]", alias):
            alias = None  # remarks such as "(mixed inhibitor)" are not names
    ion = _ION_WORD.match(item)  # "Zn(2+) ions" -> also "Zn(2+)"
    out = []
    for text in (item, ion.group("ion") if ion else None, base, alias):
        if text:
            n = normalize_name(text)
            if n and n not in out:
                out.append(n)
    return out


def _blank_parens(text):
    """Same length as ``text`` with everything inside parentheses replaced by a placeholder: separators and stop words that sit inside
    "(SAM, Pi and PPi)" or "(but not ADP)" are then invisible to the regular expressions that cut the text."""
    out, depth = [], 0
    for ch in text:
        if ch == "(":
            out.append("(" if depth == 0 else _BLANK)
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            out.append(")" if depth == 0 else _BLANK)
        else:
            out.append(ch if depth == 0 else _BLANK)
    return "".join(out)


def _split_outside_parens(text, rx):
    pieces, prev = [], 0
    for m in rx.finditer(_blank_parens(text)):
        pieces.append(text[prev:m.start()])
        prev = m.end()
    pieces.append(text[prev:])
    return pieces


def _clean_item(raw):
    item = _strip_item(raw)
    if not item or not re.search(r"[A-Za-z]", item):
        return None
    words = item.split()
    if words[0].lower() in _PREPOSITIONS or _NEG_START.match(item) or _NOISE_ITEM.search(item):
        return None
    if len(words) > 8 or normalize_name(item) in _GENERIC or any(w.lower() in _VERBISH for w in words):
        return None
    return item


def split_list(text):
    """Text after the trigger -> cleaned molecule mentions. Members of a parenthetical list that follows a general head
    ("substrate analogs (cycloleucine and ethionine)") become mentions of their own and replace the head."""
    text = _CONTINUE_BY.sub(", ", text)
    m = _SUCH_AS.search(text)
    if m:
        text = m.group("rest")
    stop = _STOP.search(_blank_parens(text))
    if stop:
        text = text[:stop.start()]
    items = []
    for raw in _split_outside_parens(text, _SPLIT_ITEMS):
        inner = re.search(r"\s\(([^()]*)\)\s*$", raw)
        members = []
        if inner:
            members = [mm for mm in (_clean_item(part) for part in _SPLIT_ITEMS.split(inner.group(1))) if mm]
        if len(members) >= 2:
            items.extend(members)
            continue
        item = _clean_item(raw)
        if item:
            items.append(item)
    return items


def extract_regulation(text):
    """ACTIVITY REGULATION text -> (list of mention dicts, info counters).

    Mention keys: clause_index, clause, polarity ('inhibition' | 'activation'), pattern, hedged, item, candidates, elided_conflict."""
    cleaned = re.sub(r"\s+", " ", _REF_PAREN.sub("", str(text or ""))).strip()
    mentions = []
    info = {"clauses": 0, "clauses_with_trigger": 0, "clauses_negated": 0, "clauses_without_mention": 0}
    clause_polarity = []  # (clause index, polarity, number of mentions)
    ci = -1
    for sentence in _SENT_SPLIT.split(cleaned):
        for part in _CLAUSE_SPLIT.split(sentence):
            if not part or not part.strip():
                continue
            for clause in _SPLIT_BEFORE_PASSIVE.split(part):
                clause = (clause or "").strip(" ,")
                if not clause:
                    continue
                ci += 1
                info["clauses"] += 1
                if _NEGATED.search(clause):
                    info["clauses_negated"] += 1
                    continue
                hit = None
                for pattern, rx in (("passive", _PASSIVE), ("nominal", _NOMINAL), ("copular", _COPULAR), ("include", _INCLUDE),
                                    ("agentive", _AGENTIVE)):
                    m = rx.search(clause)
                    if m:
                        hit = (pattern, m)
                        break
                if hit is None:
                    continue
                pattern, m = hit
                polarity = _POLARITY[m.group("verb").lower()]
                info["clauses_with_trigger"] += 1
                subject_too_long = pattern in ("copular", "agentive") and (len(m.group("list")) > 160 or len(m.group("list").split()) > 25)
                if (pattern == "agentive" and _ELIDED_AGENT.match(clause)) or subject_too_long:
                    clause_polarity.append((ci, polarity, 0))  # the subject is elided or is not a molecule list
                    info["clauses_without_mention"] += 1
                    continue
                items = split_list(m.group("list"))
                hedged = bool(_HEDGE.search(clause))
                clause_polarity.append((ci, polarity, len(items)))
                if not items:
                    info["clauses_without_mention"] += 1
                for item in items:
                    mentions.append({"clause_index": ci, "clause": clause, "polarity": polarity, "pattern": pattern,
                                     "hedged": hedged, "item": item, "candidates": mention_candidates(item), "elided_conflict": False})
    opposite_elided = {p for _, p, n in clause_polarity if n == 0}
    if opposite_elided:
        for mn in mentions:
            if any(p != mn["polarity"] for p in opposite_elided):
                mn["elided_conflict"] = True
    return mentions, info


# ---- COFACTOR comments and binding sites
def parse_cofactor_comment(comment):
    """-> list of dicts (item_index, name, chebi, note, codes, refs) from a COFACTOR comment."""
    note = " ".join(str(t.get("value", "")) for t in ((comment.get("note") or {}).get("texts") or []))
    out = []
    for j, cof in enumerate(comment.get("cofactors") or []):
        xref = cof.get("cofactorCrossReference") or {}
        chebi = chebi_from(xref.get("id")) if str(xref.get("database", "")).lower() == "chebi" else None
        codes, refs = reaction_evidence(cof)
        out.append({"item_index": j, "name": cof.get("name") or "", "chebi": chebi, "note": note, "codes": codes, "refs": refs})
    return out


def parse_binding_feature(feature):
    """-> dict (name, chebi, start, end, detail, codes, refs) from a 'Binding site' feature."""
    lig = feature.get("ligand") or {}
    part = feature.get("ligandPart") or {}
    loc = feature.get("location") or {}
    start = (loc.get("start") or {}).get("value")
    end = (loc.get("end") or {}).get("value")
    codes, refs = reaction_evidence(feature)
    detail = "; ".join(x for x in (f"part: {part['name']}" if part.get("name") else "", str(feature.get("description") or "")) if x)
    return {"name": lig.get("name") or "", "chebi": chebi_from(lig.get("id")), "start": start, "end": end,
            "detail": detail, "codes": codes, "refs": refs}


def build_annotation_table(entries, eco_experimental, min_annotation_score=MIN_ANNOTATION_SCORE):
    """entries: trimmed entries. -> (DataFrame with ANNOTATION_COLUMNS, qc dict)."""
    qc = Counter()
    rows = []

    def base(entry, kind, comment_index, item_index, clause_index, polarity, pattern, chebi, raw, candidates, item_text, clause_text,
             codes, refs, hedged=False, conflict=False, start=None, end=None, detail=""):
        cls = evidence_class(codes, eco_experimental)
        if [c for c in codes if c not in eco_experimental and c not in MANUAL_ASSERTION_ECO]:
            qc["annotation_rows_with_unlisted_eco_code"] += 1
        return {"Uni_SwissProt": entry["accession"], "Protein_Name": entry.get("protein_name") or "No name available",
                "Source_Kind": kind, "Comment_Index": comment_index, "Item_Index": item_index, "Clause_Index": clause_index,
                "Polarity": polarity, "Pattern": pattern, "ChEBI_ID": chebi, "Molecule_Name_Raw": raw,
                "Mention_Candidates": candidates, "Item_Text": item_text, "Clause_Text": clause_text, "Evidence_Codes": codes,
                "Evidence_References": refs, "Evidence_Class": cls, "Experimental": cls == "experimental", "Hedged": hedged,
                "Elided_Conflict": conflict, "Position_Start": start, "Position_End": end, "Detail": detail}

    for entry in entries:
        qc["entries"] += 1
        if entry.get("annotation_score") is not None and entry["annotation_score"] < min_annotation_score:
            qc["entries_below_score_skipped"] += 1
            continue
        n_cof = n_reg = 0
        for comment in entry.get("comments", []):
            ctype = comment.get("commentType")
            if ctype == "COFACTOR":
                qc["cofactor_comments"] += 1
                for cof in parse_cofactor_comment(comment):
                    qc["cofactor_entries"] += 1
                    if cof["chebi"] is None:
                        qc["cofactor_entries_without_chebi"] += 1
                    rows.append(base(entry, "cofactor_comment", n_cof, cof["item_index"], -1, "cofactor", "cofactor_comment", cof["chebi"],
                                     cof["name"], [normalize_name(cof["name"])] if cof["name"] else [], cof["name"], cof["note"],
                                     cof["codes"], cof["refs"]))
                n_cof += 1
            elif ctype == "ACTIVITY REGULATION":
                qc["regulation_comments"] += 1
                for t, item in enumerate(comment.get("texts") or []):
                    text = str(item.get("value", ""))
                    codes, refs = reaction_evidence(item)
                    mentions, info = extract_regulation(text)
                    qc["regulation_text_items"] += 1
                    qc["regulation_clauses"] += info["clauses"]
                    qc["regulation_clauses_negated_skipped"] += info["clauses_negated"]
                    qc["regulation_clauses_with_trigger"] += info["clauses_with_trigger"]
                    qc["regulation_clauses_trigger_without_mention"] += info["clauses_without_mention"]
                    if info["clauses_with_trigger"]:
                        qc["regulation_items_with_trigger"] += 1
                    if mentions:
                        qc["regulation_items_with_mention"] += 1
                    for mn in mentions:
                        qc["regulation_mentions"] += 1
                        qc[f"regulation_mentions_{mn['polarity']}"] += 1
                        if mn["hedged"]:
                            qc["regulation_mentions_hedged"] += 1
                        if mn["elided_conflict"]:
                            qc["regulation_mentions_elided_conflict"] += 1
                        rows.append(base(entry, "activity_regulation", n_reg, t, mn["clause_index"], mn["polarity"], mn["pattern"], None,
                                         mn["item"], mn["candidates"], text, mn["clause"], codes, refs, hedged=mn["hedged"],
                                         conflict=mn["elided_conflict"]))
                n_reg += 1
        for k, feature in enumerate(entry.get("features") or []):
            if feature.get("type") not in KEPT_FEATURE_TYPES:
                continue
            qc["binding_sites"] += 1
            b = parse_binding_feature(feature)
            if b["chebi"] is None:
                qc["binding_sites_without_chebi"] += 1
            rows.append(base(entry, "binding_site", -1, k, -1, "binder", "binding_site", b["chebi"], b["name"],
                             [normalize_name(b["name"])] if b["name"] else [], b["name"], "", b["codes"], b["refs"],
                             start=b["start"], end=b["end"], detail=b["detail"]))
    df = pd.DataFrame(rows, columns=ANNOTATION_COLUMNS)
    if len(df):
        df["Position_Start"] = pd.to_numeric(df["Position_Start"], errors="coerce").astype("Int64")
        df["Position_End"] = pd.to_numeric(df["Position_End"], errors="coerce").astype("Int64")
    qc["annotation_rows"] = len(df)
    return df, dict(qc)


def build_protein_table(entries, min_annotation_score=MIN_ANNOTATION_SCORE):
    """One row per entry that passes the annotation-score filter: the sequence and name for every protein that stage 2-2 may
    write a row for (a protein with a cofactor or regulation statement but without a Rhea-linked reaction has no row in the
    evidence table, so the sequence cannot come from there)."""
    rows = []
    for entry in entries:
        score = entry.get("annotation_score")
        if score is not None and score < min_annotation_score:
            continue
        seq = entry.get("sequence", "") or ""
        rows.append({"Uni_SwissProt": entry["accession"], "Protein_Name": entry.get("protein_name") or "No name available",
                     "Protein_Sequence": seq, "Sequence_Length": len(seq), "EC_Numbers": ",".join(entry.get("ec_numbers") or []),
                     "Annotation_Score": score})
    return pd.DataFrame(rows, columns=PROTEIN_COLUMNS)


# ----------------------------------------------------------------------------
# Download phase (network)
# ----------------------------------------------------------------------------
def make_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["HEAD", "GET", "OPTIONS"])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def search_accessions(session, ec_pattern, log=print):
    """All reviewed, protein-existence-1 accessions with an EC number in the class. -> (list, release headers)."""
    url = (f"{SEARCH_URL}?query=ec:{ec_pattern}+AND+reviewed:true+AND+existence:1"
           "&fields=id,protein_name,sequence&format=json&size=500")
    accessions, release = [], {}
    while url:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        for key in ("X-UniProt-Release", "X-UniProt-Release-Date"):
            if key in response.headers:
                release[key] = response.headers[key]
        data = response.json()
        accessions += [r["primaryAccession"] for r in data.get("results", [])]
        match = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
        url = match.group(1) if match else None
        log(f"  EC {ec_pattern}: {len(accessions)} accessions so far")
    return accessions, release


def fetch_entry(session, accession):
    response = session.get(ENTRY_URL.format(accession=accession), headers={"Accept": "application/json"},
                           timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def download_cache(cache_file=CACHE_FILE, manifest_file=MANIFEST_FILE, workers=10, ec_classes=EC_CLASSES,
                   min_score=MIN_ANNOTATION_SCORE, log=print, session=None):
    """Download -> cache. Returns the manifest. Any failure marks the manifest incomplete."""
    session = session or make_session()
    cache_file, manifest_file = Path(cache_file), Path(manifest_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    found, releases, failed_searches = set(), [], []
    for pattern in ec_classes:
        try:
            accs, release = search_accessions(session, pattern, log=log)
            found.update(accs)
            releases.append(release)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            failed_searches.append({"ec_class": pattern, "error": f"{exc.__class__.__name__}: {exc}"})
            log(f"  search for EC {pattern} FAILED: {exc}")
    kept, failed, below = {}, {}, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_entry, session, a): a for a in sorted(found)}
        for i, future in enumerate(as_completed(futures), 1):
            acc = futures[future]
            try:
                detail = future.result()
            except Exception as exc:  # noqa: BLE001
                failed[acc] = f"{exc.__class__.__name__}: {exc}"
                continue
            if detail.get("annotationScore") is not None and detail["annotationScore"] >= min_score:
                kept[acc] = trim_entry(detail)
            else:
                below += 1
            if i % 1000 == 0:
                log(f"  {i}/{len(found)} entries fetched, {len(kept)} kept, {len(failed)} failed, {time.time() - t0:.0f} s")
    lines = [json.dumps(kept[a], separators=(",", ":"), ensure_ascii=False) for a in sorted(kept)]
    tmp = Path(str(cache_file) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, cache_file)
    manifest = {
        "script": SCRIPT_NAME, "script_version": SCRIPT_VERSION, "created_utc": utc_now(),
        "query": {"search_url": SEARCH_URL, "ec_classes": ec_classes, "reviewed": True, "protein_existence": 1,
                  "min_annotation_score": min_score, "kept_comment_types": list(KEPT_COMMENT_TYPES),
                  "kept_feature_types": list(KEPT_FEATURE_TYPES)},
        "uniprot_release_headers": releases, "n_accessions_found": len(found), "n_entries_kept": len(kept),
        "n_below_score": below, "n_failed_entries": len(failed), "failed_entries": failed,
        "failed_searches": failed_searches, "complete": not failed and not failed_searches,
        "cache_file": cache_file.name, "cache_sha256": sha256_of(cache_file),
    }
    atomic_json(manifest, manifest_file)
    return manifest


def iter_cache(cache_file=CACHE_FILE):
    with gzip.open(cache_file, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="UniProt catalytic activities -> protein x participant evidence table")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--parse-only", action="store_true", help="never use the network; fail if the cache is missing")
    mode.add_argument("--refresh", action="store_true", help="download again even if the cache exists")
    p.add_argument("--allow-incomplete", action="store_true", help="parse a cache whose manifest says complete: false")
    p.add_argument("--no-go", action="store_true", help="skip the GO_Exp_Support column")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--cache", type=Path, default=CACHE_FILE)
    p.add_argument("--manifest", type=Path, default=MANIFEST_FILE)
    p.add_argument("--rhea", type=Path, default=RHEA_REACTIONS_FILE)
    p.add_argument("--rhea2uniprot", type=Path, default=RHEA2UNIPROT_FILE)
    p.add_argument("--rhea2go", type=Path, default=RHEA2GO_FILE)
    p.add_argument("--eco-json", type=Path, default=ECO_JSON_FILE)
    p.add_argument("--go-full", type=Path, default=GO_FULL_FILE)
    p.add_argument("--output", type=Path, default=OUTPUT_FILE)
    p.add_argument("--annotation-output", type=Path,
                   help=f"cofactors, binding sites and activity-regulation mentions (default: {ANNOTATION_FILE.name} beside --output)")
    p.add_argument("--protein-output", type=Path,
                   help=f"one row per protein with its sequence (default: {PROTEIN_FILE.name} beside --output)")
    p.add_argument("--no-annotations", action="store_true", help="skip the cofactor / binding-site / regulation table")
    p.add_argument("--qc", type=Path, help=f"QC report (default: {QC_FILE.name} beside --output)")
    return p


def main(argv=None, log=print):
    args = build_parser().parse_args(argv)
    args.annotation_output = args.annotation_output or args.output.with_name(ANNOTATION_FILE.name)
    args.protein_output = args.protein_output or args.output.with_name(PROTEIN_FILE.name)
    args.qc = args.qc or args.output.with_name(QC_FILE.name)
    t0 = time.time()
    for label, path in (("Rhea reactions", args.rhea), ("rhea2uniprot_sprot", args.rhea2uniprot),
                        ("ECO classification (run stage 1, --eco-only is enough)", args.eco_json)):
        if not Path(path).is_file():
            log(f"ERROR: {label} not found: {path}")
            return 2
    if not args.no_go and not Path(args.rhea2go).is_file():
        log(f"ERROR: rhea2go not found: {args.rhea2go} (or use --no-go)")
        return 2

    manifest = None
    if args.refresh or not Path(args.cache).is_file():
        if args.parse_only:
            log(f"ERROR: --parse-only but the cache does not exist: {args.cache}")
            return 2
        log("downloading UniProt entries (network) ...")
        manifest = download_cache(args.cache, args.manifest, workers=args.workers, log=log)
        log(f"downloaded: {manifest['n_entries_kept']} entries kept, {manifest['n_failed_entries']} failed, "
            f"{len(manifest['failed_searches'])} failed searches")
    elif Path(args.manifest).is_file():
        manifest = json.load(open(args.manifest, encoding="utf-8"))
    if manifest is not None and not manifest.get("complete", False) and not args.allow_incomplete:
        log("ERROR: the cache is marked incomplete (see failed_entries in the manifest). Run with --refresh to retry, "
            "or --allow-incomplete to parse it anyway.")
        return 3
    if manifest is None:
        log("WARNING: no manifest next to the cache; cannot tell whether the download was complete.")
    elif not args.no_annotations:
        kept = set((manifest.get("query") or {}).get("kept_comment_types") or [])
        missing_types = [t for t in KEPT_COMMENT_TYPES if t not in kept]
        if missing_types or "kept_feature_types" not in (manifest.get("query") or {}):
            log(f"ERROR: the cache was written by an older version and does not hold {missing_types or 'the binding-site features'}. "
                "Run with --refresh to download again, or with --no-annotations to build the catalytic table only.")
            return 3

    log("reading Rhea files ...")
    rhea = load_rhea_reactions(args.rhea)
    pairs, rhea_to_master = load_direction_tables(args.rhea2uniprot)
    eco_experimental, eco_payload = load_eco_classification(args.eco_json)
    entries = list(iter_cache(args.cache))
    master_to_go = go_by_acc = None
    if not args.no_go:
        go_by_acc = load_positive_go(args.go_full, [e["accession"] for e in entries])
        if go_by_acc is None:
            log(f"WARNING: {args.go_full} not found (run stage 1); GO_Exp_Support will be empty.")
        else:
            master_to_go = load_master_to_go(args.rhea2go)
    df, qc = build_evidence_table(entries, rhea, pairs, rhea_to_master, eco_experimental, master_to_go, go_by_acc)
    log(f"evidence rows: {len(df):,} for {df['Uni_SwissProt'].nunique():,} proteins, "
        f"{qc.get('protein_reaction_pairs', 0):,} protein x reaction pairs")
    for key in ("pairs_direction_LR", "pairs_direction_RL", "pairs_direction_both", "pairs_direction_unknown"):
        log(f"  {key}: {qc.get(key, 0):,}")
    for key in ("comments_without_rhea_id", "masters_missing_in_rhea_file", "equation_fallback_used",
                "json_direction_items_not_understood", "direction_tsv_vs_json_disagree"):
        if qc.get(key):
            log(f"  NOTE {key}: {qc[key]:,}")

    ann = ann_qc = None
    if not args.no_annotations:
        ann, ann_qc = build_annotation_table(entries, eco_experimental)
        log(f"annotation rows: {len(ann):,} ({ann['Source_Kind'].value_counts().to_dict() if len(ann) else {}})")
        log(f"  regulation texts {ann_qc.get('regulation_text_items', 0):,}: with a trigger {ann_qc.get('regulation_items_with_trigger', 0):,}, "
            f"with a named molecule {ann_qc.get('regulation_items_with_mention', 0):,}; mentions {ann_qc.get('regulation_mentions', 0):,}")
        if ann_qc.get("cofactor_entries_without_chebi"):
            log(f"  NOTE cofactor entries without ChEBI id: {ann_qc['cofactor_entries_without_chebi']:,}")
        if ann_qc.get("annotation_rows_with_unlisted_eco_code"):
            log(f"  NOTE rows with an evidence code that is neither experimental nor a manual-assertion code (counted as automatic): "
                f"{ann_qc['annotation_rows_with_unlisted_eco_code']:,}")
        Path(args.annotation_output).parent.mkdir(parents=True, exist_ok=True)
        atomic_pickle(ann, args.annotation_output)

    proteins = build_protein_table(entries)
    Path(args.protein_output).parent.mkdir(parents=True, exist_ok=True)
    atomic_pickle(proteins, args.protein_output)
    log(f"protein table: {len(proteins):,} proteins -> {args.protein_output}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    atomic_pickle(df, args.output)
    report = {
        "script": SCRIPT_NAME, "script_version": SCRIPT_VERSION, "finished_utc": utc_now(),
        "seconds": round(time.time() - t0, 1), "python": platform.python_version(), "pandas": pd.__version__,
        "inputs": {"cache_sha256": sha256_of(args.cache), "manifest": manifest, "rhea_reactions_sha256": sha256_of(args.rhea),
                   "rhea2uniprot_sha256": sha256_of(args.rhea2uniprot), "eco_json_sha256": sha256_of(args.eco_json),
                   "eco_mapping_sha256": eco_payload.get("source_sha256")},
        "counts": qc,
        "rhea_entries": len(rhea), "rhea_entries_with_problems": sum(1 for e in rhea.values() if e["problems"]),
        "rows_by_claim_type": df["Claim_Type"].value_counts().to_dict() if len(df) else {},
        "rows_by_direction": df["Direction"].value_counts().to_dict() if len(df) else {},
        "rows_by_reaction_evidence": df["Reaction_Evidence"].value_counts().to_dict() if len(df) else {},
        "rows_by_ec_source": df["EC_Number"].groupby(df["EC_Source"]).size().to_dict() if len(df) else {},
        "rows_by_evidence_class": df["Evidence_Class"].value_counts().to_dict() if len(df) else {},
        "output_sha256": sha256_of(args.output),
        "protein_table": {"rows": int(len(proteins)), "output_sha256": sha256_of(args.protein_output)},
        "annotation": None if ann is None else {
            "counts": ann_qc, "rows_by_source_kind": ann["Source_Kind"].value_counts().to_dict() if len(ann) else {},
            "rows_by_polarity": ann["Polarity"].value_counts().to_dict() if len(ann) else {},
            "rows_by_evidence_class": ann.groupby("Source_Kind")["Evidence_Class"].value_counts().rename("n").reset_index().to_dict(orient="records") if len(ann) else [],
            "output_sha256": sha256_of(args.annotation_output)},
    }
    atomic_json(report, args.qc)
    written = [str(args.output), str(args.protein_output)] + ([] if args.no_annotations else [str(args.annotation_output)]) + [str(args.qc)]
    log("wrote " + ", ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
