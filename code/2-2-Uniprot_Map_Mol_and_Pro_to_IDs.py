#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2-2 - give every UniProt reaction participant a structure (SMILES), flag cofactors, write two tables

Input
-----
data/processed_data/uniprot/2-1-uniprot_catalytic_evidence.pkl   (stage 2-1: protein x reaction x participant, with
                                                                   ChEBI ids, side, direction and role)
Structures
----------
Rhea names its participants with ChEBI ids, so molecules are identified by ChEBI id and no longer by a
name -> PubChem lookup (the old script took the first PubChem hit for a name and mapped KEGG ids through a helper that
mixed up PubChem SIDs and CIDs). SMILES come, in this order, from
  1. the tables given with --chebi-table (default data/processed_data/chebi2smiles.parquet, columns ChEBI_ID, SMILES),
  2. the lookup cache of this stage (data/processed_data/uniprot/2-2-chebi_lookup_cache.json),
  3. with --live-chebi: ChEBI itself through libchebipy (needs network; results go to the cache, so a rerun
     only asks for what is still missing; failures are written down, not hidden).
ChEBI ids without a structure are listed in 2-2-chebi_ids_without_smiles.tsv (most frequent first); add them to a table
and rerun.  SMILES are used exactly as delivered (no neutralisation: Rhea's ChEBI ids are mostly the charged
species at pH 7.3, for example ATP(4-), while the old pipeline mostly had neutral PubChem forms).

Outputs (data/processed_data/uniprot/)
--------------------------------------
2-2-uniprot_catalytic_pairs.pkl   one row per protein x molecule x claim type (substrate / product / participant) with
                                  SMILES, RDKit flags (generic ``*`` atoms, multi-component, parse failure), the pooled
                                  Rhea ids, directions, ECs, evidence flags and the cofactor / common-small flags.
                                  This is the table to use for the interaction-type dataset.
2-2-uniprot_enz-sub.pkl           the OLD schema for 12-Pooling_All_Data.py: Uni_SwissProt, molecule_ID, Protein_Sequence,
                                  SMILES, EC_ID, Evidence ("EEC"), activity_comment ("CAS"); substrates only.
2-2-uniprot_catalytic_pairs.qc.json, 2-2-chebi_ids_without_smiles.tsv, 2-2-chebi_lookup_cache.json
2-2-uniprot_interactions_typed.pkl, 2-2-uniprot_interactions_high_confidence.pkl, 2-2-uniprot_interactions_unresolved.tsv   (see "Typed interaction tables")

What goes into the old-schema file (and what no longer does)
------------------------------------------------------------
* claim type ``substrate`` only. That is: the side the protein consumes in its curated physiological direction
  (LR: left side; RL: the input side; reversible: both sides). The old script exported the right-hand side of the
  UniProt reaction text, which is the PRODUCT side for 94 % of the left-to-right reactions.
* reactions without a curated direction (about 45 % of protein x reaction pairs) give role ``participant`` and are
  not exported by default. --unspecified-policy both-sides (or left-side) exports them anyway; the QC file shows the
  numbers for all three policies so the decision can be made with data.
* experimental evidence only (the ECO classification of stage 1; --include-nonexperimental to lift).
* molecules whose id is in data/processed_data/cofactors_list.txt (cofactors and energy molecules; see
  additional_code/3-map_cofactor_molecule_2AllIds.py) and the "common small" set below. The set is the old name
  filter (water, H2O2, H+, CO2, O2, phosphate, Na+, K+, Ca2+, Mg2+, Mn2+, Zn2+, Cd2+, Cu+, Cu2+) written as ChEBI ids, so
  D-glucose 6-phosphate is no longer lost because its NAME contains "phosphate".
* molecules without a structure, and molecules whose structure is generic (``*`` atoms: "L-seryl-[protein]", "an acyl-CoA",
  "a 1,2-diacyl-sn-glycero-3-phosphocholine", "an organic molecule", RNA(n) ...). These are classes, not small molecules.
  The old file kept 1,989 of them (8 % of its rows); with the right substrate side and the ChEBI ids of Rhea they would be
  28 % of the rows, mostly protein residues and lipid classes, so they are left out of this file by default (--keep-generic
  puts them back). They stay in the pairs table, flagged Smiles_Generic, for the interaction-type dataset.

Typed interaction tables (stage 2-2 version 2026-12-24-claude-stage2-2-v2 and later)
--------------------------------------------------------------------------------------
The old-schema file above stays what 12-Pooling_All_Data.py expects (substrates only). The new typed tables carry every UniProt interaction
type, one row per protein x molecule x type, each with a confidence level, so the dataset can be cut at "high confidence" instead of at
"substrate":

  2-2-uniprot_interactions_typed.pkl            all claims, all confidence levels (columns: TYPED_COLUMNS)
  2-2-uniprot_interactions_high_confidence.pkl  Confidence == high, a structure RDKit reads, a protein sequence, no generic (*) structure
  2-2-uniprot_interactions_unresolved.tsv       what could not become a row, most proteins first: molecule names that no table knows or that
                                                 name several structures, ChEBI ids without a structure (add names / SMILES, or --live-chebi)

Interaction_Type is one of Catalytic, Energy molecule, Cofactor, Activation, Inhibition ("DTI" is not produced here: UniProt has no drug-target
statements; ChEMBL, BindingDB, IUPHAR and PubChem stages deliver them).
  * Catalytic          substrate side of a reaction with a curated direction
  * Energy molecule    a consumed nucleotide triphosphate converted to its matching diphosphate, or ATP to AMP plus PPi,
                       in the same protein-specific reaction orientation
  * Cofactor           a ligand explicitly identified in the protein's COFACTOR comment
  * Inhibition / Activation   ACTIVITY REGULATION sentences (stage 2-1 annotation table), after the molecule name has been resolved to ONE structure
Confidence (the evidence class of the statement itself, stage 2-1 Evidence_Class): experimental -> high, curated -> medium, automatic -> low.
Caps: hedged wording and chelators (EDTA, EGTA, phenanthroline ...) at most medium; a clause that says the opposite without naming a molecule at
most low; a reaction without curated direction at most low (and no Catalytic claim unless --unspecified-policy). Binding-site evidence
is recorded without promoting the functional role. Macromolecule participants ("L-seryl-[protein]", "Fe(II)-[cytochrome b5]")
and common small molecules (water, H+, O2 ...) are excluded from reaction claims. A pair with several supported high types retains its roles and
has an empty Pair_Label.
Name resolution compares the UniProt vocabulary with the lab tables, including the notebook's competing IDs.
Several ids for one name are accepted only when all have the same structure key (connectivity + stereo, independent
of charge). The optional --ion-aliases setting marks inferred ion identities and caps their confidence at medium.
The local ChEBI OBO supplies structures when available. The optional --smiles-repair marks heuristic aromatic nitrogen repairs in the
typed table and caps their confidence at medium. These repairs are excluded from the high-confidence export and from identity resolution.

Inputs of the typed layer (stage 2-1 version 2026-12-24-claude-stage2-1-v2 or later): 2-1-uniprot_catalytic_evidence.pkl (must have Evidence_Class),
2-1-uniprot_annotation_evidence.pkl, 2-1-uniprot_proteins.pkl. --no-typed skips the layer.

Run:  python 2-2-Uniprot_Map_Mol_and_Pro_to_IDs.py                       (offline: uses the tables and the cache)
      python 2-2-Uniprot_Map_Mol_and_Pro_to_IDs.py --live-chebi          (also asks ChEBI for what is missing: needed for most ions and many
                                                                         molecules that only a regulation text names)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import pandas as pd

SCRIPT_NAME = "2-2-Uniprot_Map_Mol_and_Pro_to_IDs.py"
SCRIPT_VERSION = "2026-12-24-stage2-2-v3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_data"
UNIPROT_DIR = PROCESSED_DIR / "uniprot"
EVIDENCE_FILE = UNIPROT_DIR / "2-1-uniprot_catalytic_evidence.pkl"
DEFAULT_CHEBI_TABLES = [PROCESSED_DIR / "chebi2smiles.parquet"]
DEFAULT_CHEBI_OBO = RAW_DIR / "molecule_name_to_ids" / "chebi.obo"
LOOKUP_CACHE_FILE = UNIPROT_DIR / "2-2-chebi_lookup_cache.json"
COFACTOR_LIST_FILE = PROCESSED_DIR / "cofactors_list.txt"
CLASS_TABLE_FILE = PROCESSED_DIR / "cofactor_energy_ids.tsv"  # optional, written by additional_code/3-map_cofactor_molecule_2AllIds.py
PAIRS_FILE = UNIPROT_DIR / "2-2-uniprot_catalytic_pairs.pkl"
LEGACY_FILE = UNIPROT_DIR / "2-2-uniprot_enz-sub.pkl"
QC_FILE = UNIPROT_DIR / "2-2-uniprot_catalytic_pairs.qc.json"
UNRESOLVED_FILE = UNIPROT_DIR / "2-2-chebi_ids_without_smiles.tsv"
ANNOTATION_FILE = UNIPROT_DIR / "2-1-uniprot_annotation_evidence.pkl"      # stage 2-1: cofactors, binding sites, regulation mentions
PROTEIN_FILE = UNIPROT_DIR / "2-1-uniprot_proteins.pkl"                    # stage 2-1: name and sequence of every protein
TYPED_FILE = UNIPROT_DIR / "2-2-uniprot_interactions_typed.pkl"            # every protein x molecule x interaction type, all confidence levels
HIGH_FILE = UNIPROT_DIR / "2-2-uniprot_interactions_high_confidence.pkl"   # the high-confidence rows that are ready to use
TYPED_UNRESOLVED_FILE = UNIPROT_DIR / "2-2-uniprot_interactions_unresolved.tsv"
DEFAULT_NAME_TABLES = [RAW_DIR / "molecule_name_to_ids" / "mol2ids.pkl",
                       RAW_DIR / "molecule_name_to_ids" / "mol2ids_ambiguous.pkl", PROCESSED_DIR / "molname2cid.parquet",
                       PROCESSED_DIR / "cid2name.parquet"]
DEFAULT_CID_TABLE = PROCESSED_DIR / "cid2smiles.parquet"
DEFAULT_KEGG_TABLE = PROCESSED_DIR / "kegg2smiles.parquet"

LEGACY_COLUMNS = ["Uni_SwissProt", "molecule_ID", "Protein_Sequence", "SMILES", "EC_ID", "Evidence", "activity_comment"]
POLICIES = ("exclude", "both-sides", "left-side")

# The old name filter of 2-1 (H2O, H2O2, H+, CO2, O2, Ca2, Mn2, Na+, Zn2+, K+, Mg2+, Mg+, Cd2+, Cu+, phosphate, Cu2+)
# expressed as ChEBI ids as Rhea writes them.
COMMON_SMALL = {
    "CHEBI:15377": "H2O", "CHEBI:16240": "hydrogen peroxide", "CHEBI:15378": "H(+)", "CHEBI:16526": "CO2",
    "CHEBI:15379": "O2", "CHEBI:29108": "Ca(2+)", "CHEBI:29035": "Mn(2+)", "CHEBI:29101": "Na(+)",
    "CHEBI:29105": "Zn(2+)", "CHEBI:29103": "K(+)", "CHEBI:18420": "Mg(2+)", "CHEBI:48775": "Cd(2+)",
    "CHEBI:49552": "Cu(+)", "CHEBI:29036": "Cu(2+)", "CHEBI:43474": "phosphate (HPO4 2-)", "CHEBI:18367": "phosphate (3-)",
}

REQUIRED_EVIDENCE_COLUMNS = [
    "Uni_SwissProt", "Protein_Name", "Protein_Sequence", "Rhea_Master_ID", "Direction", "Side", "Claim_Type", "ChEBI_ID",
    "Participant_Name", "Participant_Kind", "Reaction_Is_Transport", "EC_Number", "Evidence_Codes", "Reaction_Evidence",
    "GO_Exp_Support",
]

_CHEBI_RE = re.compile(r"^\s*(?:CHEBI:)?(\d+)\s*$", re.IGNORECASE)


# ------------------------------------------------------------------------------------------------ small helpers
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_pickle(df, path):
    _atomic(path, lambda tmp: df.to_pickle(tmp))


def atomic_json(obj, path):
    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True, default=str)
    _atomic(path, write)


def atomic_tsv(df, path):
    _atomic(path, lambda tmp: df.to_csv(tmp, sep="\t", index=False))


def normalize_chebi(value):
    """'CHEBI:57540', 'chebi:57540', 57540, '57540', 57540.0 -> 'CHEBI:57540'; anything else -> None."""
    if value is None:
        return None
    if isinstance(value, float):
        if value != value or value != int(value):
            return None
        value = int(value)
    m = _CHEBI_RE.match(str(value))
    return f"CHEBI:{int(m.group(1))}" if m else None


def join_unique(values, split_commas=False):
    out = set()
    for v in values:
        if v is None or (isinstance(v, float) and v != v):
            continue
        s = str(v)
        parts = s.split(",") if split_commas else [s]
        out.update(p.strip() for p in parts if p.strip())
    return ",".join(sorted(out))


# ------------------------------------------------------------------------------------------------ id lists
def read_id_list(path):
    """cofactors_list.txt: one id per line. Returns (set of ids as strings, Counter of namespaces)."""
    ids, spaces = set(), Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            token = line.strip()
            if not token:
                continue
            chebi = normalize_chebi(token) if token.upper().startswith("CHEBI") else None
            if chebi:
                ids.add(chebi)
                spaces["chebi"] += 1
            else:
                ids.add(token)
                spaces["pubchem_cid" if token.isdigit() else "kegg" if re.fullmatch(r"C\d{5}", token) else "other"] += 1
    return ids, spaces


def read_class_table(path):
    """Optional table from the cofactor-list builder: molecule_id, group (cofactor | energy). energy wins on conflict."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    need = {"molecule_id", "group"}
    if not need <= set(df.columns):
        raise ValueError(f"{path}: needs columns {sorted(need)}, has {list(df.columns)}")
    out, conflicts = {}, 0
    for mid, group in zip(df["molecule_id"], df["group"]):
        mid = normalize_chebi(mid) or str(mid).strip()
        group = str(group).strip().lower()
        if mid in out and out[mid] != group:
            conflicts += 1
            group = "energy" if "energy" in (out[mid], group) else group
        out[mid] = group
    return out, conflicts


# ------------------------------------------------------------------------------------------------ SMILES sources
def read_chebi_obo_smiles(path, wanted):
    """Read the structures attached to current ChEBI terms and their alternative IDs."""
    out, ambiguous = {}, set()
    ids, structures, obsolete = [], set(), False
    with Path(path).open(encoding="utf-8") as fh:
        for line in chain(fh, ("[end]",)):
            if line.startswith("["):
                if len(structures) == 1 and not obsolete:
                    smiles = next(iter(structures))
                    for mid in ids:
                        if mid in wanted and mid not in ambiguous:
                            if mid in out and out[mid] != smiles:
                                del out[mid]
                                ambiguous.add(mid)
                            else:
                                out[mid] = smiles
                ids, structures, obsolete = [], set(), False
            elif line.startswith(("id: CHEBI:", "alt_id: CHEBI:")):
                ids.append(line.split()[1])
            elif line.startswith("is_obsolete: true"):
                obsolete = True
            elif line.startswith('property_value: chemrof:smiles_string "'):
                structures.add(line.split('"', 1)[1].rsplit('"', 1)[0])
    return out, len(ambiguous)


def read_smiles_table(path):
    """Table with columns ChEBI_ID and SMILES (parquet, csv or tsv). Returns ({chebi: smiles}, stats)."""
    path = Path(path)
    if path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".tsv" or path.name.lower().endswith(".tsv.gz"):
        df = pd.read_csv(path, sep="\t", dtype=str)
    else:
        df = pd.read_csv(path, dtype=str)
    if not {"ChEBI_ID", "SMILES"} <= set(df.columns):
        raise ValueError(f"{path}: needs columns ChEBI_ID and SMILES, has {list(df.columns)}")
    out, stats = {}, Counter(rows=len(df))
    for raw_id, smiles in zip(df["ChEBI_ID"], df["SMILES"]):
        cid = normalize_chebi(raw_id)
        if cid is None:
            stats["bad_id"] += 1
            continue
        if smiles is None or (isinstance(smiles, float) and smiles != smiles) or not str(smiles).strip():
            stats["empty_smiles"] += 1
            continue
        smiles = str(smiles).strip()
        if cid in out and out[cid] != smiles:
            stats["conflicting_duplicate_id_first_kept"] += 1
            continue
        out[cid] = smiles
    stats["usable"] = len(out)
    return out, dict(stats)


def load_lookup_cache(path):
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {normalize_chebi(k) or k: v for k, v in data.items()}


def save_lookup_cache(cache, path):
    atomic_json(cache, path)


def libchebipy_fetch():
    """Returns fetch(chebi_id) -> SMILES or None. Imports libchebipy only when live lookups are requested."""
    from libchebipy import ChebiEntity  # noqa: WPS433 (lazy on purpose: the offline run must not need it)

    def fetch(chebi_id):
        smiles = ChebiEntity(chebi_id).get_smiles()
        return smiles if smiles else None
    return fetch


def live_lookup(ids, cache, fetch, log=print, limit=0, retry_not_found=False, max_consecutive_errors=15,
                save_cb=None, save_every=200):
    """Ask ``fetch`` for every id the cache has no answer for. Never raises for a single id.

    cache entries: {"status": "ok" | "not_found" | "error", "smiles": str | None, "queried_utc": ..., "error": ...}
    ``not_found`` (ChEBI answered, no structure) is kept and not asked again unless retry_not_found;
    ``error`` is retried on the next run. After max_consecutive_errors failures in a row the loop stops (the network is
    probably down) instead of writing a thousand errors.
    """
    todo = [i for i in ids
            if i not in cache or cache[i].get("status") == "error" or (retry_not_found and cache[i].get("status") == "not_found")]
    stats = Counter(requested=len(todo))
    consecutive = 0
    for n, chebi_id in enumerate(todo, 1):
        if limit and n > limit:
            stats["left_for_next_run"] = len(todo) - n + 1
            break
        try:
            smiles = fetch(chebi_id)
        except Exception as exc:  # noqa: BLE001 - every kind of failure must be counted, not raised
            cache[chebi_id] = {"status": "error", "smiles": None, "queried_utc": utc_now(),
                               "error": f"{type(exc).__name__}: {exc}"[:300]}
            stats["error"] += 1
            consecutive += 1
            if consecutive >= max_consecutive_errors:
                stats["aborted_after_consecutive_errors"] = 1
                stats["left_for_next_run"] = len(todo) - n
                log(f"  live ChEBI lookup stopped after {consecutive} errors in a row (last: {cache[chebi_id]['error']})")
                break
            continue
        consecutive = 0
        if smiles is not None and str(smiles).strip():
            cache[chebi_id] = {"status": "ok", "smiles": str(smiles).strip(), "queried_utc": utc_now()}
            stats["ok"] += 1
        else:
            cache[chebi_id] = {"status": "not_found", "smiles": None, "queried_utc": utc_now()}
            stats["not_found"] += 1
        if save_cb and n % save_every == 0:
            save_cb(cache)
    if save_cb:
        save_cb(cache)
    return dict(stats)


def resolve_smiles(chebi_ids, tables, cache):
    """tables: list of (label, {chebi: smiles}); earlier tables win. Returns ({chebi: (smiles, source)}, conflict count)."""
    out, conflicts = {}, 0
    for label, table in tables:
        for cid, smiles in table.items():
            if cid in out:
                if out[cid][0] != smiles:
                    conflicts += 1
                continue
            out[cid] = (smiles, label)
    for cid, entry in cache.items():
        if entry.get("status") == "ok" and entry.get("smiles") and cid not in out:
            out[cid] = (entry["smiles"], "chebi_live_cache")
    return {cid: out[cid] for cid in chebi_ids if cid in out}, conflicts


# ------------------------------------------------------------------------------------------------ structure flags
def _chem():
    """RDKit's Chem module with its log silenced (a failed parse is an answer here, not a message), or None without RDKit."""
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:  # noqa: BLE001
        return None
    return Chem


def _rdkit_version():
    try:
        from rdkit import rdBase
        return rdBase.rdkitVersion
    except Exception:  # noqa: BLE001
        return None


def annotate_smiles(smiles_values):
    """RDKit flags per unique SMILES. Returns DataFrame indexed by SMILES. RDKit missing -> flags are None."""
    rows = {}
    Chem = _chem()
    for smi in sorted(set(smiles_values)):
        rec = {"Smiles_Generic": "*" in smi, "Smiles_Multi_Component": "." in smi,
               "Smiles_Parse_OK": None, "Heavy_Atoms": None, "SMILES_Canonical": None, "Single_Atom_Symbol": None, "Structure_Key": None}
        if Chem is not None:
            mol = Chem.MolFromSmiles(smi)
            rec["Smiles_Parse_OK"] = mol is not None
            if mol is not None:
                rec["Heavy_Atoms"] = mol.GetNumHeavyAtoms()
                rec["SMILES_Canonical"] = Chem.MolToSmiles(mol)
                rec["Single_Atom_Symbol"] = mol.GetAtomWithIdx(0).GetSymbol() if mol.GetNumAtoms() == 1 else None
                rec["Structure_Key"] = structure_key(smi)
        rows[smi] = rec
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "SMILES"
    return df


# ------------------------------------------------------------------------------------------------ tables
def single_participants(evidence):
    """Rows that are one molecule with a ChEBI id; the rest (composites such as residue sets, unparsed) is counted."""
    ev = evidence
    kind_ok = ev["Participant_Kind"].eq("single")
    chebi = ev["ChEBI_ID"].map(normalize_chebi)
    keep = kind_ok & chebi.notna()
    skipped = ev.loc[~keep, ["Participant_Kind", "Claim_Type"]].value_counts().rename("rows").reset_index()
    out = ev.loc[keep].copy()
    out["ChEBI_ID"] = chebi[keep].values
    return out, skipped


def molecule_table(ids, names, smiles_map, listed_ids, class_map, default_energy=None):
    """One row per molecule id (ChEBI; CID / KEGG for molecules that only a text names) with SMILES, RDKit flags and the class flags.
    Molecule_Class: common_small | energy | cofactor | cofactor_or_energy (on the list, no split known) | '' (see molecule_class)."""
    mol = pd.DataFrame({"molecule_ID": list(ids)})
    mol["Molecule_Name"] = mol["molecule_ID"].map(names).fillna("")
    mol["SMILES"] = mol["molecule_ID"].map(lambda c: smiles_map.get(c, (None, None))[0])
    mol["SMILES_Source"] = mol["molecule_ID"].map(lambda c: smiles_map.get(c, (None, None))[1])
    flags = annotate_smiles(mol["SMILES"].dropna().unique())
    mol = mol.merge(flags.reset_index(), on="SMILES", how="left")
    mol["In_Cofactor_Energy_List"] = mol["molecule_ID"].map(class_key).isin(listed_ids)
    mol["Is_Common_Small"] = mol["molecule_ID"].isin(COMMON_SMALL)
    mol["Molecule_Class"] = [molecule_class(m, listed_ids, class_map, default_energy) for m in mol["molecule_ID"]]
    for col in ("Smiles_Generic", "Smiles_Multi_Component"):
        mol[col] = mol[col].map(lambda v: bool(v) if v == v and v is not None else False)
    mol["Is_Metal_Ion"] = (mol["molecule_ID"].isin(ION_IDS)
                           | mol["Single_Atom_Symbol"].map(lambda sym: isinstance(sym, str) and sym not in _NON_METAL_ELEMENTS)).astype(bool)
    return mol


def build_pairs(single, mol):
    """One row per protein x molecule x claim type."""
    key = ["Uni_SwissProt", "ChEBI_ID", "Claim_Type"]
    s = single.copy()
    s["_exp"] = s["Reaction_Evidence"].eq("exp")
    s["_go"] = s["GO_Exp_Support"].map({True: 1.0, False: 0.0})
    grp = s.groupby(key, sort=True)
    first = grp.agg(Protein_Name=("Protein_Name", "first"), Protein_Sequence=("Protein_Sequence", "first"),
                    Experimental=("_exp", "any"), Transport_Only=("Reaction_Is_Transport", "all"),
                    N_Reactions=("Rhea_Master_ID", "nunique"), _go=("_go", "max"))
    first["GO_Exp_Support"] = first.pop("_go").map({1.0: True, 0.0: False})
    first["GO_Exp_Support"] = first["GO_Exp_Support"].astype(object).where(first["GO_Exp_Support"].notna(), None)
    first["Directions"] = grp["Direction"].agg(join_unique)
    first["Rhea_Master_IDs"] = grp["Rhea_Master_ID"].agg(join_unique)
    first["EC_IDs"] = grp["EC_Number"].agg(lambda v: join_unique(v, split_commas=True))
    first["Evidence_Codes"] = grp["Evidence_Codes"].agg(lambda v: sorted(set(chain.from_iterable(c for c in v if c is not None))))
    out = first.reset_index()
    roles = s.groupby(["Uni_SwissProt", "ChEBI_ID"])["Claim_Type"].agg(join_unique).rename("Pair_Roles").reset_index()
    out = out.merge(roles, on=["Uni_SwissProt", "ChEBI_ID"], how="left")
    out = out.rename(columns={"ChEBI_ID": "molecule_ID"}).merge(mol, on="molecule_ID", how="left")
    cols = ["Uni_SwissProt", "Protein_Name", "Protein_Sequence", "molecule_ID", "Molecule_Name", "SMILES", "SMILES_Source",
            "SMILES_Canonical", "Smiles_Parse_OK", "Smiles_Generic", "Smiles_Multi_Component", "Heavy_Atoms",
            "Claim_Type", "Pair_Roles", "Directions", "Rhea_Master_IDs", "N_Reactions", "EC_IDs", "Experimental",
            "Evidence_Codes", "Transport_Only", "GO_Exp_Support", "Molecule_Class", "In_Cofactor_Energy_List", "Is_Common_Small"]
    return out[cols].reset_index(drop=True)


def role_mask(df, policy):
    sub = df["Claim_Type"].eq("substrate")
    if policy == "exclude":
        return sub
    unknown = df["Claim_Type"].eq("participant")  # only reactions without a curated direction have this role
    if policy == "both-sides":
        return sub | unknown
    if policy == "left-side":
        return sub | (unknown & df["Side"].eq("left"))
    raise ValueError(f"unknown policy {policy!r}")


def legacy_steps(rows, policy, include_nonexperimental, exclude_generic):
    """Sequential filters of the old-schema export. Returns list of (step, boolean mask) applied cumulatively."""
    steps = [("role_is_substrate" if policy == "exclude" else f"role_is_substrate_or_unspecified_{policy}", role_mask(rows, policy))]
    if not include_nonexperimental:
        steps.append(("experimental_evidence", rows["Reaction_Evidence"].eq("exp")))
    steps.append(("has_smiles", rows["SMILES"].notna()))
    steps.append(("not_in_cofactor_energy_list", ~rows["In_Cofactor_Energy_List"]))
    steps.append(("not_common_small", ~rows["Is_Common_Small"]))
    if exclude_generic:
        steps.append(("not_generic_structure", ~rows["Smiles_Generic"]))
    return steps


def legacy_export(rows, policy="exclude", include_nonexperimental=False, exclude_generic=True):
    mask = pd.Series(True, index=rows.index)
    for _, step_mask in legacy_steps(rows, policy, include_nonexperimental, exclude_generic):
        mask &= step_mask
    sel = rows.loc[mask]
    out = pd.DataFrame({
        "Uni_SwissProt": sel["Uni_SwissProt"].astype(str), "molecule_ID": sel["ChEBI_ID"].astype(str),
        "Protein_Sequence": sel["Protein_Sequence"].astype(str), "SMILES": sel["SMILES"].astype(str),
        "EC_ID": sel["EC_Number"].fillna("").astype(str)})
    out["Evidence"] = "EEC"  # EEC = Experimental Evidence Code (kept from the old file; with --include-nonexperimental it is not true any more)
    out["activity_comment"] = "CAS"  # CAS = Classified As Substrate
    out = out[LEGACY_COLUMNS].drop_duplicates().sort_values(["Uni_SwissProt", "molecule_ID", "EC_ID"]).reset_index(drop=True)
    return out


def waterfall(rows, policy, include_nonexperimental, exclude_generic):
    """Rows and distinct protein x molecule pairs left after each filter (cumulative)."""
    out = [{"step": "all_single_molecule_rows", "rows": int(len(rows)),
            "pairs": int(rows[["Uni_SwissProt", "ChEBI_ID"]].drop_duplicates().shape[0])}]
    mask = pd.Series(True, index=rows.index)
    for name, step_mask in legacy_steps(rows, policy, include_nonexperimental, exclude_generic):
        mask &= step_mask
        sel = rows.loc[mask]
        out.append({"step": name, "rows": int(len(sel)), "pairs": int(sel[["Uni_SwissProt", "ChEBI_ID"]].drop_duplicates().shape[0])})
    return out


# ------------------------------------------------------------------------------------------------ interaction types
# One row per protein x molecule x interaction type. DTI (drug-target interaction, no more specific type known) is part of
# the vocabulary but is NOT produced from UniProt: it comes from the ChEMBL / BindingDB / IUPHAR / PubChem stages.
TYPE_CATALYTIC = "Catalytic"
TYPE_DTI = "DTI"
TYPE_ENERGY = "Energy molecule"
TYPE_COFACTOR = "Cofactor"
TYPE_ACTIVATION = "Activation"
TYPE_INHIBITION = "Inhibition"
INTERACTION_TYPES = (TYPE_CATALYTIC, TYPE_DTI, TYPE_ENERGY, TYPE_COFACTOR, TYPE_ACTIVATION, TYPE_INHIBITION)
UNIPROT_TYPES = (TYPE_CATALYTIC, TYPE_ENERGY, TYPE_COFACTOR, TYPE_ACTIVATION, TYPE_INHIBITION)
CONFIDENCE_LEVELS = ("low", "medium", "high")  # the rank of a level is its position
CONF_OF_EVIDENCE = {"experimental": 2, "curated": 1, "automatic": 0, "none": 0}  # evidence class of the statement -> confidence rank
EVIDENCE_ORDER = {"experimental": 3, "curated": 2, "automatic": 1, "none": 0}
EVIDENCE_BY_ORDER = {v: k for k, v in EVIDENCE_ORDER.items()}
# Conjugate forms of the nucleotide triphosphates and their diphosphates.
# These IDs identify participants. The role requires a net conversion in a
# protein-specific orientation of one reaction.
PHOSPHATE_TRANSFER = (
    ({"CHEBI:15422", "CHEBI:30616"}, {"CHEBI:16761", "CHEBI:456216"}),
    ({"CHEBI:15996", "CHEBI:37565"}, {"CHEBI:17552", "CHEBI:58189"}),
    ({"CHEBI:17677", "CHEBI:37563"}, {"CHEBI:17239", "CHEBI:58069"}),
    ({"CHEBI:15713", "CHEBI:46398"}, {"CHEBI:17659", "CHEBI:58223"}),
)

# Energy molecules when the lab's class table (cofactor_energy_ids.tsv) has no entry for an id. Ids as Rhea / UniProt write them
# (charged forms) plus the neutral forms of the lab's seed list (additional_code/3-map_cofactor_molecule_2AllIds.py, ENERGY_SEEDS).
# The seeds put NAD(P)(H) into the energy group, so this default does too. The class table wins where it has an entry.
DEFAULT_ENERGY_IDS = frozenset({
    "CHEBI:30616", "CHEBI:456216", "CHEBI:456215", "CHEBI:37565", "CHEBI:58189", "CHEBI:46398", "CHEBI:58223",
    "CHEBI:37563", "CHEBI:58069", "CHEBI:33019", "CHEBI:57540", "CHEBI:57945", "CHEBI:58349", "CHEBI:57783",
    "CHEBI:15422", "CHEBI:16761", "CHEBI:16027", "CHEBI:15996", "CHEBI:17552", "CHEBI:17659", "CHEBI:15846",
    "CHEBI:16908", "CHEBI:18009", "CHEBI:16474",
})

# Single-atom metal ions of the "common small" set (Is_Metal_Ion is also derived from the structure) ...
ION_IDS = frozenset({"CHEBI:29108", "CHEBI:29035", "CHEBI:29101", "CHEBI:29105", "CHEBI:29103", "CHEBI:18420", "CHEBI:48775",
                     "CHEBI:49552", "CHEBI:29036", "CHEBI:29033", "CHEBI:29034", "CHEBI:48828", "CHEBI:49786", "CHEBI:16793"})
# ... and the common small molecules that are not ions (never a cofactor claim of their own)
NON_ION_SMALL = frozenset(COMMON_SMALL) - ION_IDS
_NON_METAL_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Se", "B", "Si", "As", "At", "He", "Ne", "Ar", "Kr", "Xe"}

# Substances that stop a metalloenzyme by taking its metal away: the inhibition is real but it is not binding of a ligand to the
# protein, so it is capped at medium confidence and flagged "chelator".
CHELATOR_RE = re.compile(
    r"edta|egta|dtpa|cdta|tpen|phenanthroline|bipyridyl|bipyridine|dipyridyl|dipyridine|deferoxamine|desferrioxamine|"
    r"neocupro|bathocupro|neocuprione|bathocuprione|8-hydroxyquinoline|nitrilotriacetic|ethylenediaminetetraacetic|"
    r"diethylenetriaminepentaacetic|ethylene glycol-bis|diethyldithiocarbamate|cupferron|dithizone", re.IGNORECASE)

_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ω": "omega", "κ": "kappa", "μ": "mu"}
_KEGG_RE = re.compile(r"^[CD]\d{5}$")
_TAG = r"(?:jp\d*|usp|jan|usan|inn|ban|dcf|nf|who|bp|ep)"
_TAG_RE = re.compile(r"\s*\(" + _TAG + r"(?:\s*[/,]\s*" + _TAG + r")*\)\s*$", re.IGNORECASE)
_POLYMER_RE = re.compile(r"\((?:n|m|n[+-]\d+|m[+-]\d+)\)")
_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")
_CLUSTER_RE = re.compile(r"^\d*Fe-\d*S$|^Ni-Fe$|^Fe-S$", re.IGNORECASE)
_NUCLEIC_RE = re.compile(r"\b[tmr]?RNA\b|\bDNA\b")


def normalize_name(value):
    """Key form of a molecule name. Identical to normalize_name of stage 2-1 (a test keeps the two the same)."""
    s = unicodedata.normalize("NFKC", str(value))
    for ch, rep in _GREEK.items():
        s = s.replace(ch, rep)
    for ch in "\u2019\u2018`\u00b4":
        s = s.replace(ch, "'")
    for ch in "\u2010\u2011\u2012\u2013\u2014\u2212":
        s = s.replace(ch, "-")
    return re.sub(r"\s+", " ", s.casefold()).strip(" \t.,;:")


def namespaced_id(raw, forced=None):
    """'CHEBI:57540' | 'C00002' / 'D00001' | '5957' -> 'CHEBI:57540' | 'KEGG:C00002' | 'CID:5957' (digits alone are PubChem CIDs
    unless ``forced`` says CHEBI); anything else -> None."""
    if raw is None:
        return None
    if isinstance(raw, float):
        if raw != raw or raw != int(raw):
            return None
        raw = int(raw)
    s = str(raw).strip()
    if not s:
        return None
    u = s.upper()
    if forced == "CHEBI" or u.startswith("CHEBI"):
        return normalize_chebi(s)
    if u.startswith("CID:"):
        s, u, forced = s[4:].strip(), u[4:].strip(), "CID"
    if u.startswith("KEGG:"):
        s, u, forced = s[5:].strip(), u[5:].strip(), "KEGG"
    if forced in (None, "KEGG") and _KEGG_RE.match(u):
        return f"KEGG:{u}"
    if forced in (None, "CID") and s.isdigit():
        return f"CID:{int(s)}"
    return None


def class_key(molecule_id):
    """The form of an id in the cofactor list / class table: CHEBI:n stays, CID:n -> n, KEGG:Cn -> Cn."""
    ns, sep, rest = str(molecule_id).partition(":")
    return rest if sep and ns in ("CID", "KEGG") else str(molecule_id)


def is_macromolecule_name(name):
    """True for Rhea participants that stand for a residue of a macromolecule or a polymer: 'L-seryl-[protein]', 'holo-[ACP]',
    'Fe(II)-[cytochrome b5]', 'oxidized [2Fe-2S]-[ferredoxin]', 'RNA(n)', '[hyaluronan](n)', 'L-seryl-tRNA(Ser)'. They share the ChEBI
    id (and so the structure) of a small molecule or an atom, which would give a wrong small-molecule row (iron for cytochrome b5).
    Substituent brackets of small molecules ('N-[(2S)-...]', 'alpha-D-Man-(1->6)') and iron-sulfur descriptors are not macromolecules."""
    s = str(name or "")
    if _POLYMER_RE.search(s) or _NUCLEIC_RE.search(s):
        return True
    for group in _BRACKET_RE.findall(s):
        g = group.strip()
        if not g or _CLUSTER_RE.match(g):
            continue
        if "->" in g or g.startswith("(") or g.endswith(("yl", "oyl", "phospho", "phosphate", "sulfo")):
            continue  # a substituent or a branch of a small molecule / oligosaccharide
        return True
    return False


# ------------------------------------------------------------------------------------------------ tables for names and structures
def read_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".pkl", ".pickle"):
        df = pd.read_pickle(path)
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(path)
    elif suffix == ".tsv" or path.name.lower().endswith(".tsv.gz"):
        df = pd.read_csv(path, sep="\t", dtype=str)
    else:
        df = pd.read_csv(path, dtype=str)
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"{path}: not a table")
    return df


def read_name_table(path, wanted=None):
    """Name table of the lab: columns molecule_name + one id column (molecule_ID | ChEBI_ID | PubChem_ID | KEGG | ID).
    Returns ([(normalized name, namespaced id)], stats). ``wanted`` (a set of normalized names) keeps the memory small: only names
    in it are returned. KEGG drug names carry regulatory tags such as '(jp17/usp)', which are stripped."""
    df = read_table(path)
    lower = {c.lower(): c for c in df.columns}
    name_col = lower.get("molecule_name") or lower.get("name")
    id_col = forced = None
    for cand, ns in (("molecule_id", None), ("chebi_id", "CHEBI"), ("pubchem_id", "CID"), ("cid", "CID"), ("kegg", "KEGG"), ("id", None)):
        if cand in lower:
            id_col, forced = lower[cand], ns
            break
    if name_col is None or id_col is None:
        raise ValueError(f"{path}: needs a molecule_name column and an id column (molecule_ID, ChEBI_ID, PubChem_ID, KEGG or ID), has {list(df.columns)}")
    out, stats = [], Counter(rows=len(df))
    for name, raw in zip(df[name_col], df[id_col]):
        if name is None or (isinstance(name, float) and name != name):
            stats["no_name"] += 1
            continue
        mid = namespaced_id(raw, forced)
        if mid is None:
            stats["no_usable_id"] += 1
            continue
        key = normalize_name(name)
        while True:
            stripped = _TAG_RE.sub("", key).strip()
            if stripped == key:
                break
            key = stripped
        if key and (wanted is None or key in wanted):
            out.append((key, mid))
    stats["kept"] = len(out)
    return out, dict(stats)


def read_xref_smiles_table(path, namespace):
    """cid2smiles.parquet (PubChem_ID, SMILES) / kegg2smiles.parquet (KEGG, SMILES) -> ({namespaced id: smiles}, stats)."""
    df = read_table(path)
    lower = {c.lower(): c for c in df.columns}
    id_col = None
    for cand in (("pubchem_id", "cid") if namespace == "CID" else ("kegg", "kegg_id")):
        if cand in lower:
            id_col = lower[cand]
            break
    if id_col is None or "smiles" not in lower:
        raise ValueError(f"{path}: needs an id column for {namespace} and a SMILES column, has {list(df.columns)}")
    out, stats = {}, Counter(rows=len(df))
    for raw, smiles in zip(df[id_col], df[lower["smiles"]]):
        mid = namespaced_id(raw, namespace)
        if mid is None:
            stats["bad_id"] += 1
            continue
        if smiles is None or (isinstance(smiles, float) and smiles != smiles) or not str(smiles).strip():
            stats["empty_smiles"] += 1
            continue
        if mid in out and out[mid] != str(smiles).strip():
            stats["conflicting_duplicate_id_first_kept"] += 1
            continue
        out.setdefault(mid, str(smiles).strip())
    stats["usable"] = len(out)
    return out, dict(stats)


REPAIR_SUFFIX = "+nH_repair"


def repair_aromatic_nh(smiles, max_hydrogens=6, max_candidates=12):
    """A SMILES that RDKit cannot read because aromatic N-H atoms were written without their hydrogen ('n' where '[nH]' belongs:
    guanine in GTP, the indole of tryptophan, uracil in UDP ...) -> the same molecule with the hydrogens put back, as canonical SMILES;
    None if no placement of up to ``max_hydrogens`` hydrogens makes it readable.

    Only hydrogens on uncharged aromatic nitrogens with two ring neighbours are added, nothing else changes, so the connectivity is that of
    the input. Where several placements work (tautomers) the nitrogen next to a ring C=O (the lactam N-H of guanine, uracil, ...) comes first,
    then the lower atom index: deterministic, and the same molecule for InChI (mobile hydrogens), but the choice of tautomer is a convention."""
    Chem = _chem()
    if Chem is None or not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:  # noqa: BLE001
        return None

    def lactam(atom):
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() == "C" and nb.GetIsAromatic():
                for bond in nb.GetBonds():
                    other = bond.GetOtherAtom(nb)
                    if bond.GetBondType() == Chem.BondType.DOUBLE and other.GetSymbol() == "O" and other.GetDegree() == 1:
                        return True
        return False

    cands = [a for a in mol.GetAtoms() if a.GetSymbol() == "N" and a.GetIsAromatic() and a.GetFormalCharge() == 0
             and a.GetDegree() == 2 and a.GetNumExplicitHs() == 0 and not a.GetNoImplicit()]
    cands.sort(key=lambda a: (not lactam(a), a.GetIdx()))
    cands = [a.GetIdx() for a in cands][:max_candidates]
    for k in range(1, max_hydrogens + 1):
        for combo in itertools.combinations(cands, k):
            trial = Chem.RWMol(mol)
            for idx in combo:
                atom = trial.GetAtomWithIdx(idx)
                atom.SetNumExplicitHs(1)
                atom.SetNoImplicit(True)
            try:
                Chem.SanitizeMol(trial)
            except Exception:  # noqa: BLE001
                continue
            return Chem.MolToSmiles(trial)
    return None


def repair_smiles_map(smiles_map, enabled=True):
    """{id: (smiles, source)} -> ({id: (smiles, source)}, stats). SMILES RDKit cannot read go through repair_aromatic_nh; a repaired one gets
    REPAIR_SUFFIX on its source. What cannot be repaired is passed on unchanged (the typed table then says Smiles_Parse_OK False)."""
    stats = Counter()
    Chem = _chem()
    if Chem is None or not enabled:
        return dict(smiles_map), {"enabled": False}
    out, examples = {}, []
    for mid, (smi, src) in smiles_map.items():
        stats["checked"] += 1
        if Chem.MolFromSmiles(smi) is not None:
            out[mid] = (smi, src)
            continue
        stats["unparsable"] += 1
        fixed = repair_aromatic_nh(smi)
        if fixed is None:
            stats["not_repairable"] += 1
            out[mid] = (smi, src)
            continue
        stats["repaired"] += 1
        out[mid] = (fixed, f"{src}{REPAIR_SUFFIX}")
        if len(examples) < 40:
            examples.append({"Molecule_ID": mid, "original": smi, "repaired": fixed})
    return out, {"enabled": True, **dict(stats), "examples": examples}


def structure_key(smiles):
    """Identity of a structure for the 'do these ids name the same molecule' test: the first 25 characters of the InChIKey (connectivity
    and stereo, independent of protonation and charge: ATP and ATP(4-) agree, D- and L-lactate do not); the canonical isomeric SMILES where
    RDKit has no InChI; None if RDKit cannot read the SMILES."""
    Chem = _chem()
    if Chem is None:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(mol)
        if key:
            return key[:25]
    except Exception:  # noqa: BLE001
        pass
    return Chem.MolToSmiles(mol)


# ------------------------------------------------------------------------------------------------ names -> molecule ids
def build_vocabulary(single, annotation):
    """Names UniProt itself uses for ChEBI ids: reaction participants, cofactor names and binding-site ligands of the same download.
    Returns {normalized name: set of ChEBI ids}. The most reliable source for a name, so it is asked first."""
    vocab = defaultdict(set)
    pairs = single[["Participant_Name", "ChEBI_ID"]].dropna().drop_duplicates()
    for name, cid in zip(pairs["Participant_Name"], pairs["ChEBI_ID"]):
        key = normalize_name(name)
        if key:
            vocab[key].add(cid)
    if annotation is not None and len(annotation):
        sel = annotation["Source_Kind"].isin(["cofactor_comment", "binding_site"]) & annotation["ChEBI_ID"].notna()
        for name, cid in zip(annotation.loc[sel, "Molecule_Name_Raw"], annotation.loc[sel, "ChEBI_ID"].map(normalize_chebi)):
            key = normalize_name(name) if name else ""
            if key and cid:
                vocab[key].add(cid)
    return dict(vocab)


# Bare element names in a regulation text mean the ion that UniProt and Rhea write as "Zn(2+)". Only elements whose biological ion is not in
# doubt are listed (no copper, no iron: Cu(+) / Cu(2+) and Fe(2+) / Fe(3+) are different molecules; they stay "ambiguous" in the report).
ION_ALIAS_ELEMENTS = {
    "zinc": "zn(2+)", "calcium": "ca(2+)", "magnesium": "mg(2+)", "manganese": "mn(2+)", "cobalt": "co(2+)", "nickel": "ni(2+)",
    "cadmium": "cd(2+)", "barium": "ba(2+)", "strontium": "sr(2+)", "lead": "pb(2+)", "mercury": "hg(2+)",
    "sodium": "na(+)", "potassium": "k(+)", "lithium": "li(+)", "silver": "ag(+)", "cesium": "cs(+)", "caesium": "cs(+)", "rubidium": "rb(+)"}
ION_ALIAS_SUFFIXES = ("", " ion", " ions", " cation", " cations")


def ion_aliases():
    """{normalized bare name: normalized ion name}: "zinc", "zinc ion", "zinc ions", "zinc cation(s)" -> "zn(2+)" and so on."""
    return {element + suffix: ion for element, ion in ION_ALIAS_ELEMENTS.items() for suffix in ION_ALIAS_SUFFIXES}


class NameResolver:
    """Molecule name -> one molecule id with a structure, or a reason why not.

    Compare all candidates from the UniProt vocabulary and lab tables.
    Multiple IDs resolve only when all their structures share an identity key.
    """

    def __init__(self, vocab, table, smiles_map, max_candidates=6, canonical_ids=(), aliases=None):
        self.vocab, self.table, self.smiles_map, self.max_candidates = vocab, table, smiles_map, max_candidates
        self.aliases = dict(aliases or {})
        self.canonical_ids = list(canonical_ids)  # ids UniProt itself uses, best first: a name that lands on the same structure gets that id
        self._keys, self._memo, self._canon = {}, {}, None
        self.canonicalized = 0

    def _canonical(self, mid):
        if self._canon is None:
            self._canon = {}
            for cid in self.canonical_ids:
                key = self._key(cid)
                if key is not None:
                    self._canon.setdefault(key, cid)
        key = self._key(mid)
        return self._canon.get(key, mid) if key is not None else mid

    def ids_for(self, name):
        """Return all candidate IDs and their preferred source for display."""
        vocab = set(self.vocab.get(name, ()))
        ids = vocab | set(self.table.get(name, ()))
        return ("vocab" if vocab else "table" if ids else None), sorted(ids)

    def _key(self, mid):
        if mid not in self._keys:
            entry = self.smiles_map.get(mid)
            self._keys[mid] = structure_key(entry[0]) if entry else None
        return self._keys[mid]

    def candidate_ids(self, names):
        """Ids that resolve() will look at for these names (to fetch their structures first)."""
        out = []
        for name in names:
            for looked_up in ((self.aliases[name],) if name in self.aliases else ()) + (name,):
                _, ids = self.ids_for(looked_up)
                if 0 < len(ids) <= self.max_candidates:
                    out.extend(ids)
        return out

    def resolve_name(self, name):
        if name in self._memo:
            return self._memo[name]
        ion = self.aliases.get(name)
        if ion is not None:
            res = self._resolve_plain(ion)
            if res["id"] is not None:
                res = {**res, "status": "alias_" + res["status"], "name": name}
                self._memo[name] = res
                return res
        return self._resolve_plain(name)

    def _resolve_plain(self, name):
        key_name = ("plain", name)
        if key_name in self._memo:
            return self._memo[key_name]
        source, ids = self.ids_for(name)
        if not ids:
            res = {"status": "not_found", "id": None, "name": name, "ids": []}
        elif len(ids) > self.max_candidates:
            res = {"status": "ambiguous", "id": None, "name": name, "ids": ids}
        elif len(ids) == 1:
            res = {"status": source, "id": ids[0], "name": name, "ids": ids}
            if source == "table":
                canon = self._canonical(ids[0])
                if canon != ids[0]:
                    res["id"], res["status"] = canon, "table_uniprot_id"
                    self.canonicalized += 1
        else:
            keys = [self._key(i) for i in ids]
            if any(k is None for k in keys):
                res = {"status": "ambiguous_pending_structure", "id": None, "name": name, "ids": ids}
            elif len(set(keys)) == 1:
                vocab_ids = set(self.vocab.get(name, ()))
                pick = sorted(ids, key=lambda i: (i not in vocab_ids, not i.startswith("CHEBI:"), int(re.sub(r"\D", "", i) or 0)))[0]
                status = "table_same_structure" if source == "table" else "vocab"
                if source == "table":
                    canon = self._canonical(pick)
                    if canon != pick:
                        pick, status = canon, "table_uniprot_id"
                        self.canonicalized += 1
                res = {"status": status, "id": pick, "name": name, "ids": ids}
            else:
                res = {"status": "ambiguous", "id": None, "name": name, "ids": ids}
        self._memo[key_name] = res
        return res

    def resolve(self, candidates):
        """Use a less specific name only when the earlier one has no candidates."""
        for name in candidates or []:
            res = self.resolve_name(name)
            if res["status"] != "not_found":
                return res
        return {"status": "not_found", "id": None, "name": "", "ids": []}

# ------------------------------------------------------------------------------------------------ claims -> typed rows
CLAIM_COLUMNS = ["Uni_SwissProt", "Molecule_ID", "Interaction_Type", "Source_Kind", "Role", "Direction", "Rhea_Master_ID", "EC_Number",
                 "Transport", "GO_Exp_Support", "Evidence_Class", "Evidence_Codes", "Evidence_References", "Conf_Rank", "Conf_Reason",
                 "Mention_Text", "Flags", "Name_Resolution", "Name_Hint"]


def molecule_class(mid, listed_ids, class_map, default_energy=None):
    """common_small | energy | cofactor | cofactor_or_energy (listed, no split known) | '' . The class table wins over the default
    energy set, which wins over the plain list."""
    if mid in COMMON_SMALL:
        return "common_small"
    key = class_key(mid)
    if key in class_map:
        group = class_map[key]
        return group if group in ("energy", "cofactor") else "cofactor_or_energy"
    if default_energy and mid in default_energy:
        return "energy"
    if key in listed_ids:
        return "cofactor_or_energy"
    return ""


def _tags(*pairs):
    return ",".join(tag for tag, on in pairs if on)


def reaction_roles(rows):
    """Find consumed energy donors and unchanged transported molecules per observation."""
    donor_ids = set().union(*(donors for donors, _ in PHOSPHATE_TRANSFER))
    amp_ids = {"CHEBI:16027", "CHEBI:456215"}
    diphosphate_ids = {"CHEBI:18361", "CHEBI:33019"}  # PPi, distinct from ADP
    reaction_columns = ["Uni_SwissProt", "Rhea_Master_ID", "_orientation"]
    if "Comment_Index" in rows:
        reaction_columns.append("Comment_Index")
    oriented = rows.assign(_orientation=rows.get("Applied_Direction", rows["Direction"]))
    oriented = oriented[oriented["_orientation"].isin(["LR", "RL"])]
    if oriented.empty:
        return {}, set()
    likely_energy = oriented["ChEBI_ID"].isin(donor_ids) & oriented["Claim_Type"].eq("substrate")
    interesting = oriented.loc[likely_energy | oriented["Reaction_Is_Transport"].fillna(False), reaction_columns]
    relevant = oriented.merge(interesting.drop_duplicates(), on=reaction_columns, how="inner")
    energy, transported = {}, set()
    for _, group in relevant.groupby(reaction_columns, dropna=False, sort=False):
        counts = {}
        for role in ("substrate", "product"):
            side = group[group["Claim_Type"].eq(role)]
            stoich = pd.to_numeric(side["Stoichiometry"], errors="coerce").fillna(0) if "Stoichiometry" in side else pd.Series(1, index=side.index)
            counts[role] = stoich.groupby(side["ChEBI_ID"]).sum()
        inputs, outputs = counts["substrate"], counts["product"]
        consumed = inputs.subtract(outputs, fill_value=0)
        produced = outputs.subtract(inputs, fill_value=0)
        for row in group[group["Claim_Type"].eq("substrate")].itertuples():
            mid = row.ChEBI_ID
            if pd.notna(row.Reaction_Is_Transport) and row.Reaction_Is_Transport and outputs.get(mid, 0) > 0 and consumed.get(mid, 0) == 0:
                transported.add(row.original_index)
            for donors, products in PHOSPHATE_TRANSFER:
                if mid not in donors or consumed.reindex(list(donors), fill_value=0).sum() <= 0 or consumed.get(mid, 0) <= 0:
                    continue
                partners = ({pid for pid in products if produced.get(pid, 0) > 0}
                            if produced.reindex(list(products), fill_value=0).sum() > 0 else set())
                if not partners and mid in PHOSPHATE_TRANSFER[0][0] and any(produced.get(pid, 0) > 0 for pid in diphosphate_ids):
                    partners = {pid for pid in amp_ids if produced.get(pid, 0) > 0}
                if partners:
                    energy[row.original_index] = ",".join(sorted(partners))
    return energy, transported


def reaction_claims(rows, policy="exclude", include_products=False):
    """Keep Catalytic and Energy molecule as independent claims."""
    qc = Counter()
    r = rows.reset_index(drop=True).assign(original_index=lambda df: df.index)
    qc["participant_rows"] = int(len(r))
    macro = r["Participant_Name"].map(is_macromolecule_name).to_numpy(dtype=bool)
    qc["dropped_macromolecule_or_polymer"] = int(macro.sum())
    r = r[~macro]
    energy, transported = reaction_roles(r)
    small = r["Molecule_Class"].eq("common_small").to_numpy(dtype=bool)
    qc["dropped_common_small"] = int(small.sum())
    r = r[~small]
    role = r["Claim_Type"]
    cat_keep = (role_mask(r, policy) | (include_products & role.eq("product"))) & ~r.index.isin(transported)
    energy_keep = r.index.isin(energy)
    keep = cat_keep | energy_keep
    qc["dropped_other_side_or_unknown_direction"] = int((~keep).sum())
    qc["dropped_unchanged_transport_substrates"] = len(transported)
    used = pd.concat([r[cat_keep].assign(_type=TYPE_CATALYTIC), r[energy_keep].assign(_type=TYPE_ENERGY)])
    r = used
    role = r["Claim_Type"]
    ev_class = r["Evidence_Class"].fillna("none")
    rank = ev_class.map(CONF_OF_EVIDENCE).fillna(0).astype(int)
    unknown_dir = role.eq("participant")
    product_side = role.eq("product")
    rank = rank.mask(unknown_dir | product_side, 0)
    reason = "reaction:" + ev_class.astype(str)
    reason = reason.mask(unknown_dir, reason + ";direction_unknown_cap")
    reason = reason.mask(product_side, reason + ";product_only_cap")
    if {"Direction_Source", "Direction_JSON"} <= set(r.columns):
        disagreement = r["Direction_Source"].eq("rhea2uniprot_sprot") & r["Direction_JSON"].isin(["LR", "RL", "both"]) & r["Direction"].ne(r["Direction_JSON"])
        rank = rank.where(~disagreement, rank.clip(upper=1))
        reason = reason.mask(disagreement, reason + ";direction_conflict")
    energy_claim = r["_type"].eq(TYPE_ENERGY)
    reason = reason.mask(energy_claim, reason + ";net_nucleotide_conversion")
    transport = r["Reaction_Is_Transport"].fillna(False).astype(bool)
    tags = [_tags(("unknown_direction", u), ("transport", t), ("product_side", p)) for u, t, p in zip(unknown_dir, transport, product_side)]
    refs = r["Evidence_References"].tolist() if "Evidence_References" in r.columns else [[] for _ in range(len(r))]
    claims = pd.DataFrame({
        "Uni_SwissProt": r["Uni_SwissProt"].to_numpy(), "Molecule_ID": r["ChEBI_ID"].to_numpy(), "Interaction_Type": r["_type"].to_numpy(),
        "Source_Kind": "reaction", "Role": role.to_numpy(), "Direction": r.get("Applied_Direction", r["Direction"]).to_numpy(),
        "Rhea_Master_ID": r["Rhea_Master_ID"].astype(str).to_numpy(), "EC_Number": r["EC_Number"].fillna("").astype(str).to_numpy(),
        "Transport": transport.to_numpy(), "GO_Exp_Support": r["GO_Exp_Support"].astype(object).to_numpy(),
        "Evidence_Class": ev_class.to_numpy(), "Evidence_Codes": r["Evidence_Codes"].tolist(), "Evidence_References": refs,
        "Conf_Rank": rank.to_numpy(), "Conf_Reason": reason.to_numpy(),
        "Mention_Text": [f"RHEA:{rid} {d}: {mid} -> {energy[i]}" if use else "" for i, rid, d, mid, use in zip(
            r.index, r["Rhea_Master_ID"], r.get("Applied_Direction", r["Direction"]), r["ChEBI_ID"], energy_claim)],
        "Flags": tags, "Name_Resolution": "",
        "Name_Hint": r["Participant_Name"].fillna("").to_numpy()}, columns=CLAIM_COLUMNS)
    qc["claims"] = int(len(claims))
    for t in (TYPE_CATALYTIC, TYPE_ENERGY, TYPE_COFACTOR):
        qc[f"claims_{t}"] = int((claims["Interaction_Type"] == t).sum())
    return claims, dict(qc)


def binding_corroboration(annotation):
    """{(accession, ChEBI id)} of binding sites whose own evidence is experimental (structure, mutagenesis ...)."""
    if annotation is None or not len(annotation):
        return set()
    b = annotation[annotation["Source_Kind"].eq("binding_site") & annotation["ChEBI_ID"].notna() & annotation["Experimental"].astype(bool)]
    return set(zip(b["Uni_SwissProt"], b["ChEBI_ID"].map(normalize_chebi)))


def cofactor_claims(ann, resolver, experimental_binding, keep_ions=True):
    """Use only the protein's COFACTOR annotation to classify and rate the cofactor role."""
    qc = Counter()
    a = ann[ann["Source_Kind"].eq("cofactor_comment")]
    qc["cofactor_entries"] = int(len(a))
    ids, status, unresolved = [], [], []
    for chebi, cands, acc, name in zip(a["ChEBI_ID"], a["Mention_Candidates"], a["Uni_SwissProt"], a["Molecule_Name_Raw"]):
        cid = None if pd.isna(chebi) else normalize_chebi(chebi)
        if cid:
            ids.append(cid)
            status.append("uniprot_chebi")
            continue
        res = resolver.resolve(list(cands) if cands is not None else [])
        ids.append(res["id"])
        status.append(res["status"] if res["id"] else "unresolved:" + res["status"])
        if res["id"] is None:
            unresolved.append({"Source_Kind": "cofactor_comment", "Polarity": "cofactor", "Candidate": (list(cands) or [""])[0] if cands is not None else "",
                               "Status": res["status"], "Candidate_Ids": ",".join(res["ids"]), "Uni_SwissProt": acc, "Item_Text": name})
    a = a.assign(_id=ids, _status=status)
    qc["cofactor_entries_without_id"] = int(a["_id"].isna().sum())
    qc["cofactor_entries_named_by_name_resolution"] = int((a["_id"].notna() & a["_status"].ne("uniprot_chebi")).sum())
    a = a[a["_id"].notna()]
    drop_non_ion = a["_id"].isin(NON_ION_SMALL)
    drop_ion = pd.Series(False, index=a.index)
    if not keep_ions:
        chem = _chem()

        def metal(mid):
            entry = resolver.smiles_map.get(mid)
            mol = chem.MolFromSmiles(entry[0]) if chem is not None and entry else None
            return mid in ION_IDS or (mol is not None and mol.GetNumAtoms() == 1
                                      and mol.GetAtomWithIdx(0).GetSymbol() not in _NON_METAL_ELEMENTS)

        drop_ion = a["_id"].map(metal).astype(bool)
    qc["dropped_non_ion_common_small"] = int(drop_non_ion.sum())
    qc["dropped_ions_by_option"] = int(drop_ion.sum())
    a = a[~(drop_non_ion | drop_ion)]
    rank = a["Evidence_Class"].map(CONF_OF_EVIDENCE).fillna(0).astype(int)
    aliased = a["_status"].astype(str).str.startswith("alias_")
    rank = rank.where(~aliased, rank.clip(upper=1))
    corroborated = pd.Series([(acc, mid) in experimental_binding for acc, mid in zip(a["Uni_SwissProt"], a["_id"])], index=a.index)
    reason = "cofactor_comment:" + a["Evidence_Class"].astype(str)
    reason = reason.mask(corroborated, reason + ";binding_site_experimental")
    reason = reason.mask(aliased, reason + ";ion_alias_cap")
    tags = ["binding_site_support" if c else "" for c in corroborated]
    claims = pd.DataFrame({
        "Uni_SwissProt": a["Uni_SwissProt"].to_numpy(), "Molecule_ID": a["_id"].to_numpy(), "Interaction_Type": TYPE_COFACTOR,
        "Source_Kind": "cofactor_comment", "Role": "cofactor", "Direction": "", "Rhea_Master_ID": "", "EC_Number": "", "Transport": False,
        "GO_Exp_Support": None, "Evidence_Class": a["Evidence_Class"].to_numpy(), "Evidence_Codes": a["Evidence_Codes"].tolist(),
        "Evidence_References": a["Evidence_References"].tolist(), "Conf_Rank": rank.to_numpy(), "Conf_Reason": reason.to_numpy(),
        "Mention_Text": a["Molecule_Name_Raw"].to_numpy(), "Flags": tags, "Name_Resolution": a["_status"].to_numpy(),
        "Name_Hint": a["Molecule_Name_Raw"].fillna("").to_numpy()}, columns=CLAIM_COLUMNS)
    qc["claims"] = int(len(claims))
    return claims, unresolved, dict(qc)


def regulation_claims(ann, resolver):
    """ACTIVITY REGULATION mentions -> Inhibition / Activation claims.

    Confidence: evidence class of the text item (experimental high, curated medium, automatic low), then caps:
    hedged wording ("may", "probably") at most medium; chelators (EDTA, EGTA, phenanthroline, ... : they take the metal away, they do
    not bind a site) at most medium; a clause of the same sentence that says the opposite without naming a molecule ("... but inhibit
    it at high concentration") at most low. Mentions whose name does not resolve to exactly one structure are not claims; they are
    returned as ``unresolved`` rows for the report. Returns (claims, unresolved rows, counters)."""
    qc = Counter()
    a = ann[ann["Source_Kind"].eq("activity_regulation")]
    qc["regulation_mentions"] = int(len(a))
    results = [resolver.resolve(list(c) if c is not None else []) for c in a["Mention_Candidates"]]
    a = a.assign(_id=[x["id"] for x in results], _status=[x["status"] for x in results], _ids=[",".join(x["ids"]) for x in results])
    for status, n in a["_status"].value_counts().items():
        qc[f"mentions_status_{status}"] = int(n)
    unresolved = a[a["_id"].isna()]
    unres_rows = [{"Source_Kind": "activity_regulation", "Polarity": pol, "Candidate": (list(c) or [""])[0] if c is not None else "", "Status": st,
                   "Candidate_Ids": ids, "Uni_SwissProt": acc, "Item_Text": raw}
                  for pol, c, st, ids, acc, raw in zip(unresolved["Polarity"], unresolved["Mention_Candidates"], unresolved["_status"],
                                                       unresolved["_ids"], unresolved["Uni_SwissProt"], unresolved["Molecule_Name_Raw"])]
    a = a[a["_id"].notna()]
    itype = a["Polarity"].map({"inhibition": TYPE_INHIBITION, "activation": TYPE_ACTIVATION})
    rank = a["Evidence_Class"].map(CONF_OF_EVIDENCE).fillna(0).astype(int)
    reason = "regulation:" + a["Evidence_Class"].astype(str)
    hedged = a["Hedged"].astype(bool)
    chelator = pd.Series([any(CHELATOR_RE.search(c) for c in (cands if cands is not None else [])) for cands in a["Mention_Candidates"]], index=a.index)
    chelator &= a["Polarity"].eq("inhibition")
    conflict = a["Elided_Conflict"].astype(bool)
    for mask, ceiling, label in ((hedged, 1, "hedged_cap"), (chelator, 1, "chelator_cap"), (conflict, 0, "conflict_cap")):
        over = mask & (rank > ceiling)
        qc[f"capped_{label}"] = int(over.sum())
        rank = rank.mask(over, ceiling)
        reason = reason.mask(over, reason + ";" + label)
    aliased = a["_status"].astype(str).str.startswith("alias_")
    qc["claims_from_ion_alias"] = int(aliased.sum())
    rank = rank.where(~aliased, rank.clip(upper=1))
    reason = reason.mask(aliased, reason + ";ion_alias_cap")
    tags = [_tags(("hedged", h), ("chelator", c), ("elided_conflict", e), ("ion_alias", al)) for h, c, e, al in zip(hedged, chelator, conflict, aliased)]
    claims = pd.DataFrame({
        "Uni_SwissProt": a["Uni_SwissProt"].to_numpy(), "Molecule_ID": a["_id"].to_numpy(), "Interaction_Type": itype.to_numpy(),
        "Source_Kind": "activity_regulation", "Role": a["Polarity"].map({"inhibition": "inhibitor", "activation": "activator"}).to_numpy(),
        "Direction": "", "Rhea_Master_ID": "", "EC_Number": "", "Transport": False, "GO_Exp_Support": None,
        "Evidence_Class": a["Evidence_Class"].to_numpy(), "Evidence_Codes": a["Evidence_Codes"].tolist(),
        "Evidence_References": a["Evidence_References"].tolist(), "Conf_Rank": rank.to_numpy(), "Conf_Reason": reason.to_numpy(),
        "Mention_Text": a["Clause_Text"].to_numpy(), "Flags": tags, "Name_Resolution": a["_status"].to_numpy(),
        "Name_Hint": a["Molecule_Name_Raw"].fillna("").to_numpy()}, columns=CLAIM_COLUMNS)
    qc["claims"] = int(len(claims))
    return claims, unres_rows, dict(qc)


def _tri_any(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and v != v) and v is not pd.NA]
    if not vals:
        return None
    return True if any(bool(v) for v in vals) else False


def _union_lists(values):
    return sorted(set(chain.from_iterable(v for v in values if isinstance(v, (list, tuple)))))


def _join_texts(values, limit=3, width=600):
    seen = []
    for v in values:
        v = str(v).strip()
        if v and v not in seen:
            seen.append(v)
    text = " | ".join(seen[:limit])
    return text if len(text) <= width else text[: width - 3] + "..."


def aggregate_claims(claims):
    """One row per protein x molecule x interaction type. Confidence: the best claim (after its caps); Confidence_Reason says which one."""
    c = claims.copy()
    c["_ev"] = c["Evidence_Class"].map(EVIDENCE_ORDER).fillna(0).astype(int)
    c = c.sort_values(["Uni_SwissProt", "Molecule_ID", "Interaction_Type", "Conf_Rank", "_ev", "Source_Kind", "Rhea_Master_ID"],
                      ascending=[True, True, True, False, False, True, True], kind="mergesort")
    key = ["Uni_SwissProt", "Molecule_ID", "Interaction_Type"]
    g = c.groupby(key, sort=True)
    out = g.agg(Conf_Rank=("Conf_Rank", "first"), Confidence_Reason=("Conf_Reason", "first"), _ev=("_ev", "max"), N_Claims=("Conf_Rank", "size"))
    out["Source_Kinds"] = g["Source_Kind"].agg(join_unique)
    out["Roles"] = g["Role"].agg(join_unique)
    out["Directions"] = g["Direction"].agg(join_unique)
    out["Rhea_Master_IDs"] = g["Rhea_Master_ID"].agg(join_unique)
    out["EC_IDs"] = g["EC_Number"].agg(lambda v: join_unique(v, split_commas=True))
    reaction_only = c[c["Source_Kind"].eq("reaction")].groupby(key)["Transport"].all()
    out["Transport_Only"] = reaction_only.reindex(out.index, fill_value=False).astype(bool)
    out["GO_Exp_Support"] = g["GO_Exp_Support"].agg(_tri_any)
    out["Evidence_Codes"] = g["Evidence_Codes"].agg(_union_lists)
    out["Evidence_References"] = g["Evidence_References"].agg(_union_lists)
    out["Mention_Texts"] = g["Mention_Text"].agg(_join_texts)
    out["Flags"] = g["Flags"].agg(lambda v: join_unique(v, split_commas=True))
    out["Name_Resolution"] = g["Name_Resolution"].agg(join_unique)
    out["Name_Hint"] = g["Name_Hint"].agg(lambda v: next((str(x) for x in v if isinstance(x, str) and x.strip()), ""))
    out["Evidence_Class"] = out.pop("_ev").map(EVIDENCE_BY_ORDER)
    out["Experimental"] = out["Evidence_Class"].eq("experimental")
    out["Confidence"] = out.pop("Conf_Rank").map(dict(enumerate(CONFIDENCE_LEVELS)))
    return out.reset_index()


def pair_molecule_key(table):
    """Group verified structure aliases while keeping generic or unresolved IDs distinct."""
    verified = ~(table["Smiles_Generic"].fillna(False) | table["Smiles_Repaired"].fillna(False))
    return ("structure:" + table["Structure_Key"].where(verified)).fillna("id:" + table["Molecule_ID"])


def finish_typed(agg, proteins, molecules, names):
    """Add protein and molecule columns and the pair-level columns. proteins: DataFrame indexed by accession (Protein_Name,
    Protein_Sequence); molecules: DataFrame indexed by Molecule_ID (SMILES ... Molecule_Class, Is_Metal_Ion); names: {id: name}."""
    t = agg.merge(proteins[["Protein_Name", "Protein_Sequence"]], left_on="Uni_SwissProt", right_index=True, how="left")
    t = t.merge(molecules, left_on="Molecule_ID", right_index=True, how="left")
    t["Molecule_Namespace"] = t["Molecule_ID"].str.partition(":")[0]
    t["Molecule_Name"] = t["Molecule_ID"].map(names).fillna(t["Name_Hint"]).fillna("")
    repaired_high = t["Smiles_Repaired"].fillna(False) & t["Confidence"].eq("high")
    t.loc[repaired_high, "Confidence"] = "medium"
    t.loc[repaired_high, "Confidence_Reason"] += ";unverified_structure_repair"
    t["_pair_molecule"] = pair_molecule_key(t)
    pair = ["Uni_SwissProt", "_pair_molecule"]
    types = t.groupby(pair)["Interaction_Type"]
    ordered = {k: i for i, k in enumerate(INTERACTION_TYPES)}
    all_types = types.agg(lambda v: ",".join(sorted(set(v), key=ordered.get))).rename("Pair_Types_All")
    high = t[t["Confidence"].eq("high")].groupby(pair)["Interaction_Type"].agg(
        lambda v: ",".join(sorted(set(v), key=ordered.get))).rename("Pair_Types_High")
    t = t.merge(all_types, left_on=pair, right_index=True, how="left")
    t = t.merge(high, left_on=pair, right_index=True, how="left")
    t["Pair_Types_High"] = t["Pair_Types_High"].fillna("")
    t["Pair_Label"] = t["Pair_Types_High"].where(~t["Pair_Types_High"].str.contains(","), "")
    return t[TYPED_COLUMNS].sort_values(["Uni_SwissProt", "Molecule_ID", "Interaction_Type"]).reset_index(drop=True)


TYPED_COLUMNS = [
    "Uni_SwissProt", "Protein_Name", "Protein_Sequence", "Molecule_ID", "Molecule_Namespace", "Molecule_Name",
    "SMILES", "SMILES_Source", "Smiles_Repaired", "SMILES_Canonical", "Structure_Key", "Smiles_Parse_OK", "Smiles_Generic", "Smiles_Multi_Component",
    "Heavy_Atoms", "Molecule_Class", "Is_Metal_Ion",
    "Interaction_Type", "Confidence", "Confidence_Reason", "Source_Kinds", "Roles", "Directions", "Rhea_Master_IDs", "EC_IDs",
    "Transport_Only", "GO_Exp_Support", "Evidence_Class", "Experimental", "Evidence_Codes", "Evidence_References", "N_Claims",
    "Mention_Texts", "Flags", "Name_Resolution", "Pair_Types_All", "Pair_Types_High", "Pair_Label",
]


def high_confidence_export(typed, keep_generic=False):
    """The rows a model can be trained on without a second look: Confidence high, a structure RDKit reads, a protein sequence, no generic (*)
    structure unless keep_generic. Returns (table, dict of rows lost per filter in the order applied)."""
    def flag(series, default):
        return series.map(lambda v: default if pd.isna(v) else bool(v))

    t = typed[typed["Confidence"].eq("high")]
    lost = {"start_confidence_high": int(len(t))}
    filters = [("has_smiles", lambda x: x["SMILES"].notna()),
               ("smiles_parsed_by_rdkit", lambda x: flag(x["Smiles_Parse_OK"], False)),
               ("has_protein_sequence", lambda x: x["Protein_Sequence"].fillna("").astype(str).str.strip().str.len() > 0)]
    if not keep_generic:
        filters.append(("generic_structure", lambda x: ~flag(x["Smiles_Generic"], False)))
    for name, fn in filters:
        before = len(t)
        t = t[fn(t).to_numpy(dtype=bool)]
        lost[f"lost_{name}"] = int(before - len(t))
    lost["end"] = int(len(t))
    return t.reset_index(drop=True), lost


MOLECULE_TYPED_COLUMNS = ["SMILES", "SMILES_Source", "Smiles_Repaired", "SMILES_Canonical", "Structure_Key", "Smiles_Parse_OK", "Smiles_Generic",
                          "Smiles_Multi_Component", "Heavy_Atoms", "Molecule_Class", "Is_Metal_Ion"]
UNRESOLVED_COLUMNS = ["Source_Kind", "Polarity", "Candidate", "Status", "Candidate_Ids", "Mentions", "Proteins", "Example_Item_Text"]


def unresolved_report(rows):
    """Mentions that did not become a molecule (and molecules without a structure), most proteins first: the list to work through by
    adding names to a name table, SMILES to a structure table, or running --live-chebi."""
    if not rows:
        return pd.DataFrame(columns=UNRESOLVED_COLUMNS)
    df = pd.DataFrame(rows)
    g = df.groupby(["Source_Kind", "Polarity", "Candidate", "Status"], sort=False)
    out = g.agg(Candidate_Ids=("Candidate_Ids", lambda ids: join_unique(ids, split_commas=True)), Mentions=("Uni_SwissProt", "size"), Proteins=("Uni_SwissProt", "nunique"),
                Example_Item_Text=("Item_Text", "first")).reset_index()
    return out.sort_values(["Proteins", "Mentions", "Candidate"], ascending=[False, False, True]).reset_index(drop=True)[UNRESOLVED_COLUMNS]


def build_typed(rows, annotation, proteins, resolver, listed_ids, class_map, default_energy, smiles_map, names,
                policy="exclude", include_products=False, keep_ions=True):
    """All typed rows of the UniProt stage.

    rows        single-molecule evidence rows with Molecule_Class (stage 2-1 evidence + molecule flags)
    annotation  stage 2-1 annotation table (cofactor comments, binding sites, regulation mentions) or None
    proteins    DataFrame indexed by accession with Protein_Name, Protein_Sequence
    names       {id: name} from the UniProt vocabulary
    Returns (typed table, unresolved report, qc dict)."""
    qc = {}
    parts, unresolved = [], []
    reaction, qc["reaction_path"] = reaction_claims(rows, policy, include_products)
    parts.append(reaction)
    exp_binding = set()
    if annotation is not None and len(annotation):
        exp_binding = binding_corroboration(annotation)
        cof, unres, qc["cofactor_comments"] = cofactor_claims(annotation, resolver, exp_binding, keep_ions)
        parts.append(cof)
        unresolved += unres
        reg, unres, qc["activity_regulation"] = regulation_claims(annotation, resolver)
        parts.append(reg)
        unresolved += unres
    parts = [p for p in parts if len(p)]
    if not parts:
        empty = pd.DataFrame(columns=TYPED_COLUMNS)
        return empty, unresolved_report(unresolved), qc
    claims = pd.concat(parts, ignore_index=True)

    qc["claims_total"] = int(len(claims))

    agg = aggregate_claims(claims)
    ids = agg["Molecule_ID"].unique().tolist()
    hints = dict(zip(agg["Molecule_ID"], agg["Name_Hint"]))
    all_names = {**hints, **{k: v for k, v in names.items() if v}}
    mol = molecule_table(ids, all_names, smiles_map, listed_ids, class_map, default_energy)
    mol["Smiles_Repaired"] = mol["SMILES_Source"].map(lambda s: isinstance(s, str) and s.endswith(REPAIR_SUFFIX)).astype(bool)
    mol = mol.set_index("molecule_ID")[MOLECULE_TYPED_COLUMNS]
    typed = finish_typed(agg, proteins, mol, all_names)

    without = typed[typed["SMILES"].isna()]
    for mid, grp in without.groupby("Molecule_ID"):
        types, name = ",".join(sorted(set(grp["Interaction_Type"]))), grp["Molecule_Name"].iloc[0]
        unresolved.extend({"Source_Kind": "molecule_without_smiles", "Polarity": types, "Candidate": mid, "Status": "no_smiles",
                           "Candidate_Ids": mid, "Uni_SwissProt": acc, "Item_Text": name} for acc in grp["Uni_SwissProt"])
    qc["typed_rows_without_smiles"] = int(len(without))
    typed_pairs = set(zip(typed["Uni_SwissProt"], typed["Molecule_ID"]))
    qc["binding_site_pairs_with_experimental_evidence"] = int(len(exp_binding))
    qc["binding_site_only_pairs_not_exported"] = int(len(exp_binding - typed_pairs))
    return typed, unresolved_report(unresolved), qc


# ------------------------------------------------------------------------------------------------ CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evidence", default=str(EVIDENCE_FILE), help="output of stage 2-1")
    p.add_argument("--annotation-evidence", default=None,
                   help=f"stage 2-1 table of cofactors, binding sites and regulation mentions (default: {ANNOTATION_FILE}; "
                        "if the default file is missing the typed table holds the reaction-path rows only)")
    p.add_argument("--proteins", default=None, help=f"stage 2-1 table with the sequence of every protein (default: {PROTEIN_FILE})")
    p.add_argument("--chebi-table", action="append", default=None,
                   help="table with columns ChEBI_ID, SMILES (parquet/csv/tsv); repeat for several, earlier ones win "
                        f"(default: {DEFAULT_CHEBI_TABLES[0]})")
    p.add_argument("--chebi-obo", type=Path, help="authoritative ChEBI structures. Defaults to the local OBO unless --chebi-table is supplied.")
    p.add_argument("--name-table", action="append", default=None,
                   help="table of molecule names and ids (columns molecule_name + molecule_ID | ChEBI_ID | PubChem_ID | KEGG | ID); "
                        "repeat for several (default: " + ", ".join(t.name for t in DEFAULT_NAME_TABLES) + ")")
    p.add_argument("--cid-table", default=None, help=f"PubChem_ID, SMILES (default: {DEFAULT_CID_TABLE})")
    p.add_argument("--kegg-table", default=None, help=f"KEGG, SMILES (default: {DEFAULT_KEGG_TABLE})")
    p.add_argument("--max-name-candidates", type=int, default=6,
                   help="a name that stands for more ids than this is ambiguous; up to this many ids are compared by structure (default 6)")
    p.add_argument("--lookup-cache", default=str(LOOKUP_CACHE_FILE))
    p.add_argument("--cofactors", default=str(COFACTOR_LIST_FILE))
    p.add_argument("--class-table", default=str(CLASS_TABLE_FILE), help="optional cofactor / energy split (see the builder)")
    p.add_argument("--no-default-energy", action="store_true",
                   help="do not type ATP, ADP, AMP, GTP, GDP, UTP, UDP, CTP, CDP, diphosphate and NAD(P)(H) as Energy molecule when the class "
                        "table has no entry (then they are Cofactor)")
    p.add_argument("--live-chebi", action="store_true", help="ask ChEBI (libchebipy, network) for ids no table has")
    p.add_argument("--live-limit", type=int, default=0, help="at most N live lookups in this run (0 = no limit)")
    p.add_argument("--retry-not-found", action="store_true", help="ask again for ids ChEBI answered without a structure")
    p.add_argument("--unspecified-policy", choices=POLICIES, default="exclude",
                   help="reactions without curated direction: exclude (default), both-sides, left-side (as written in Rhea)")
    p.add_argument("--keep-generic", action="store_true",
                   help="keep structures with * atoms (protein residues, lipid classes ...) in the old-schema file and in the "
                        "high-confidence file; default: leave them out (they stay in the other tables, flagged)")
    p.add_argument("--include-nonexperimental", action="store_true", help="old-schema file also from non-experimental evidence")
    aliases = p.add_mutually_exclusive_group()
    aliases.add_argument("--ion-aliases", action="store_true", help="permit inferred ion aliases as exploratory evidence")
    aliases.add_argument("--no-ion-aliases", dest="ion_aliases", action="store_false")
    repair = p.add_mutually_exclusive_group()
    repair.add_argument("--smiles-repair", action="store_true", help="allow exploratory aromatic nitrogen repairs outside the high-confidence export")
    repair.add_argument("--no-smiles-repair", dest="smiles_repair", action="store_false")
    p.set_defaults(ion_aliases=False, smiles_repair=False)
    p.add_argument("--no-typed", action="store_true", help="skip the typed interaction tables (only the pairs table and the old-schema file)")
    p.add_argument("--include-products", action="store_true", help="typed table: products of ordinary molecules also count as Catalytic")
    p.add_argument("--cofactor-roles", choices=("both", "substrate"), help=argparse.SUPPRESS)
    p.add_argument("--exclude-ions", action="store_true", help="typed table: no cofactor rows for single metal ions (Mg2+, Zn2+ ...)")
    p.add_argument("--output-pairs", default=str(PAIRS_FILE))
    p.add_argument("--output-legacy", default=str(LEGACY_FILE))
    p.add_argument("--output-typed", default=str(TYPED_FILE))
    p.add_argument("--output-high", default=str(HIGH_FILE))
    p.add_argument("--typed-unresolved", default=str(TYPED_UNRESOLVED_FILE))
    p.add_argument("--qc", default=str(QC_FILE))
    p.add_argument("--unresolved", default=str(UNRESOLVED_FILE))
    p.add_argument("--no-backup", action="store_true", help="do not keep the previous old-schema file once as *.pre_stage2_rewrite.pkl")
    return p


ANNOTATION_REQUIRED = ["Uni_SwissProt", "Source_Kind", "Polarity", "ChEBI_ID", "Molecule_Name_Raw", "Mention_Candidates", "Clause_Text",
                       "Evidence_Codes", "Evidence_References", "Evidence_Class", "Experimental", "Hedged", "Elided_Conflict"]


def main(argv=None, log=print, fetch=None):
    args = build_parser().parse_args(argv)
    if args.cofactor_roles is not None:
        log("WARNING: --cofactor-roles is obsolete. Each cofactor and energy claim now requires evidence for its role.")
    t0 = time.time()
    typed_on = not args.no_typed
    if typed_on and _chem() is None:
        log("ERROR: the typed layer needs RDKit (structure checks, name resolution by structure, SMILES repair); without it the high-confidence "
            "file would silently contain unchecked structures. Install it (conda install -c conda-forge rdkit) or run with --no-typed.")
        return 2
    if not Path(args.evidence).is_file():
        log(f"ERROR: stage 2-1 output not found: {args.evidence}")
        return 2
    if not Path(args.cofactors).is_file():
        log(f"ERROR: cofactor / energy list not found: {args.cofactors}")
        return 2
    table_paths = [Path(t) for t in args.chebi_table] if args.chebi_table else DEFAULT_CHEBI_TABLES
    tables, table_info = [], []
    for tp in table_paths:
        if not tp.is_file():
            if args.chebi_table:
                log(f"ERROR: --chebi-table not found: {tp}")
                return 2
            log(f"WARNING: default ChEBI table not found: {tp}")
            continue
        try:
            table, stats = read_smiles_table(tp)
        except ValueError as exc:
            log(f"ERROR: {exc}")
            return 2
        tables.append((tp.name, table))
        table_info.append({"path": str(tp), "sha256": sha256_of(tp), **stats})

    evidence = pd.read_pickle(args.evidence)
    missing = [c for c in REQUIRED_EVIDENCE_COLUMNS if c not in evidence.columns]
    if missing:
        log(f"ERROR: {args.evidence} lacks columns {missing}; was it written by the new stage 2-1?")
        return 2
    if typed_on and "Evidence_Class" not in evidence.columns:
        log(f"ERROR: {args.evidence} has no Evidence_Class column (it was written by an older stage 2-1). Run stage 2-1 "
            "version 2026-12-24-claude-stage2-1-v2 or later, or use --no-typed for the pairs table and the old-schema file only.")
        return 2
    single, skipped = single_participants(evidence)
    log(f"evidence rows: {len(evidence):,}; single-molecule rows with a ChEBI id: {len(single):,}; "
        f"composite / unparsed rows left out: {len(evidence) - len(single):,}")

    chebi_ids = sorted(single["ChEBI_ID"].unique())
    names = single.groupby("ChEBI_ID")["Participant_Name"].agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else "").to_dict()

    # ---- inputs of the typed layer: annotation table, names -> ids, structures of the molecules a text names
    annotation, vocab, table_index, name_table_info, xref_smiles, extra_chebi, ann_note = None, {}, {}, [], {}, set(), "not requested"
    if typed_on:
        ann_path = Path(args.annotation_evidence or ANNOTATION_FILE)
        if ann_path.is_file():
            annotation = pd.read_pickle(ann_path)
            lacking = [c for c in ANNOTATION_REQUIRED if c not in annotation.columns]
            if lacking:
                log(f"ERROR: {ann_path} lacks columns {lacking}; was it written by stage 2-1 version 2026-12-24-claude-stage2-1-v2 or later?")
                return 2
            ann_note = str(ann_path)
        elif args.annotation_evidence:
            log(f"ERROR: --annotation-evidence not found: {ann_path}")
            return 2
        else:
            ann_note = f"missing: {ann_path}"
            log(f"WARNING: {ann_path} not found (run stage 2-1 v2). The typed table will hold the reaction-path rows only: "
                "no cofactor comments, no activation / inhibition.")
        vocab = build_vocabulary(single, annotation)
        cand_names = set()
        if annotation is not None and len(annotation):
            reg = annotation[annotation["Source_Kind"].eq("activity_regulation")]
            nameless = annotation[annotation["Source_Kind"].eq("cofactor_comment") & annotation["ChEBI_ID"].isna()]
            for cands in chain(reg["Mention_Candidates"], nameless["Mention_Candidates"]):
                cand_names.update(cands if cands is not None else [])
            ann_ids = annotation.loc[annotation["Source_Kind"].isin(["cofactor_comment", "binding_site"]) & annotation["ChEBI_ID"].notna(), "ChEBI_ID"]
            extra_chebi = {i for i in ann_ids.map(normalize_chebi) if i}
        aliases = {k: v for k, v in ion_aliases().items() if k in cand_names} if args.ion_aliases else {}
        wanted = cand_names | set(aliases.values())
        index = defaultdict(set)
        explicit = args.name_table is not None
        for np_ in [Path(t) for t in args.name_table] if explicit else DEFAULT_NAME_TABLES:
            if not np_.is_file():
                if explicit:
                    log(f"ERROR: --name-table not found: {np_}")
                    return 2
                log(f"WARNING: default name table not found: {np_}")
                name_table_info.append({"path": str(np_), "found": False})
                continue
            if not wanted:
                continue
            try:
                entries, stats = read_name_table(np_, wanted)
            except ValueError as exc:
                log(f"ERROR: {exc}")
                return 2
            for key, mid in entries:
                index[key].add(mid)
            name_table_info.append({"path": str(np_), "sha256": sha256_of(np_), **stats})
        table_index = dict(index)
        candidate_ids = set(NameResolver(vocab, table_index, {}, args.max_name_candidates, aliases=aliases).candidate_ids(cand_names))
        extra_chebi |= {i for i in candidate_ids if i.startswith("CHEBI:")}
        other_ids = {i for i in candidate_ids if not i.startswith("CHEBI:")}
        for path, ns, label in ((args.cid_table or DEFAULT_CID_TABLE, "CID", "pubchem_cid_table"), (args.kegg_table or DEFAULT_KEGG_TABLE, "KEGG", "kegg_table")):
            path = Path(path)
            if not path.is_file():
                if (args.cid_table if ns == "CID" else args.kegg_table):
                    log(f"ERROR: structure table not found: {path}")
                    return 2
                if other_ids:
                    log(f"WARNING: default {ns} structure table not found: {path}")
                continue
            if not other_ids:
                continue
            try:
                found, stats = read_xref_smiles_table(path, ns)
            except ValueError as exc:
                log(f"ERROR: {exc}")
                return 2
            xref_smiles.update({k: (v, label) for k, v in found.items() if k in other_ids})
            table_info.append({"path": str(path), "sha256": sha256_of(path), **stats})
        log(f"typed layer: {len(vocab):,} UniProt names, {len(cand_names):,} names in texts, {len(wanted):,} looked up in the name tables "
            f"({len(index):,} found), {len(extra_chebi - set(chebi_ids)):,} more ChEBI ids need a structure")

    lookup_ids = chebi_ids + sorted(extra_chebi - set(chebi_ids))
    obo = args.chebi_obo or (DEFAULT_CHEBI_OBO if not args.chebi_table else None)
    if args.chebi_obo and not obo.is_file():
        log(f"ERROR: ChEBI ontology not found: {obo}")
        return 2
    if obo and obo.is_file():
        obo_structures, conflicts = read_chebi_obo_smiles(obo, set(lookup_ids))
        tables.insert(0, ("ChEBI OBO", obo_structures))
        table_info.insert(0, {"path": str(obo), "sha256": sha256_of(obo),
                              "structures": len(obo_structures), "conflicting_ids": conflicts})
    cache = load_lookup_cache(args.lookup_cache)
    live_stats = None
    if args.live_chebi:
        have, _ = resolve_smiles(lookup_ids, tables, cache)
        need = [c for c in lookup_ids if c not in have]
        if fetch is None:
            try:
                fetch = libchebipy_fetch()
            except Exception as exc:  # noqa: BLE001
                log(f"ERROR: --live-chebi needs the libchebipy package in this environment ({type(exc).__name__}: {exc})")
                return 2
        log(f"asking ChEBI for {len(need):,} ids without a structure ...")
        live_stats = live_lookup(need, cache, fetch, log=log, limit=args.live_limit, retry_not_found=args.retry_not_found,
                                 save_cb=lambda c: save_lookup_cache(c, args.lookup_cache))
        log(f"  live lookup: {live_stats}")
    smiles_map, table_conflicts = resolve_smiles(lookup_ids, tables, cache)
    for mid, entry in xref_smiles.items():
        smiles_map.setdefault(mid, entry)

    listed_ids, list_spaces = read_id_list(args.cofactors)
    class_map, class_conflicts = {}, 0
    if Path(args.class_table).is_file():
        class_map, class_conflicts = read_class_table(args.class_table)
    listed_all = listed_ids | set(class_map)
    default_energy = frozenset() if args.no_default_energy else DEFAULT_ENERGY_IDS
    mol = molecule_table(chebi_ids, names, smiles_map, listed_all, class_map, default_energy)
    rows = single.merge(mol[["molecule_ID", "SMILES", "SMILES_Source", "Smiles_Generic", "In_Cofactor_Energy_List", "Is_Common_Small", "Molecule_Class"]],
                        left_on="ChEBI_ID", right_on="molecule_ID", how="left").drop(columns="molecule_ID")
    pairs = build_pairs(single, mol)
    exclude_generic = not args.keep_generic
    legacy = legacy_export(rows, args.unspecified_policy, args.include_nonexperimental, exclude_generic)

    # ---- typed interaction tables
    typed = high = typed_unres = None
    typed_report = {"enabled": False}
    if typed_on:
        proteins = evidence.drop_duplicates("Uni_SwissProt").set_index("Uni_SwissProt")[["Protein_Name", "Protein_Sequence"]]
        protein_path = Path(args.proteins or PROTEIN_FILE)
        protein_note = "from the evidence table only"
        if protein_path.is_file():
            pt = pd.read_pickle(protein_path)
            proteins = pt.set_index("Uni_SwissProt")[["Protein_Name", "Protein_Sequence"]].combine_first(proteins)
            protein_note = str(protein_path)
        elif args.proteins:
            log(f"ERROR: --proteins not found: {protein_path}")
            return 2
        elif annotation is not None:
            log(f"WARNING: {protein_path} not found; proteins that only have a cofactor or regulation statement get no sequence "
                "(and stay out of the high-confidence file). Run stage 2-1 v2.")
        names_all = dict(names)
        if annotation is not None and len(annotation):
            named = annotation[annotation["Source_Kind"].isin(["cofactor_comment", "binding_site"]) & annotation["ChEBI_ID"].notna()]
            for cid, nm in zip(named["ChEBI_ID"].map(normalize_chebi), named["Molecule_Name_Raw"]):
                if cid and nm and not names_all.get(cid):
                    names_all[cid] = nm
        typed_smiles, repair_stats = repair_smiles_map(smiles_map, enabled=args.smiles_repair)
        if repair_stats.get("repaired") or repair_stats.get("not_repairable"):
            log(f"typed layer: {repair_stats.get('unparsable', 0):,} structures RDKit cannot read; {repair_stats.get('repaired', 0):,} repaired "
                f"(aromatic N-H), {repair_stats.get('not_repairable', 0):,} left as they are")
        frequency = single["ChEBI_ID"].value_counts().index.tolist()
        resolver = NameResolver(vocab, table_index, smiles_map, args.max_name_candidates,
                                canonical_ids=frequency + [i for i in sorted(extra_chebi) if i not in set(frequency)], aliases=aliases)
        typed, typed_unres, tqc = build_typed(rows, annotation, proteins, resolver, listed_all, class_map, default_energy, typed_smiles, names_all,
                                              policy=args.unspecified_policy, include_products=args.include_products,
                                              keep_ions=not args.exclude_ions)
        high, lost = high_confidence_export(typed, args.keep_generic)
        tqc["names_resolved_to_a_uniprot_id_by_structure"] = int(resolver.canonicalized)
        by_type_conf = (pd.crosstab(typed["Interaction_Type"], typed["Confidence"]).reindex(columns=list(CONFIDENCE_LEVELS), fill_value=0)
                        if len(typed) else pd.DataFrame())
        multi = typed.assign(_pair_molecule=pair_molecule_key(typed)).drop_duplicates(["Uni_SwissProt", "_pair_molecule"])
        typed_report = {
            "enabled": True, "annotation_table": ann_note, "protein_table": protein_note,
            "options": {"include_products_low_confidence": args.include_products, "exclude_ions": args.exclude_ions,
                        "unspecified_policy": args.unspecified_policy, "keep_generic": args.keep_generic,
                        "default_energy_set": not args.no_default_energy, "max_name_candidates": args.max_name_candidates,
                        "smiles_repair": args.smiles_repair, "ion_aliases": args.ion_aliases},
            "rdkit_version": _rdkit_version(),
            "name_tables": name_table_info, "smiles_repair": repair_stats, "claims": tqc, "rows": int(len(typed)),
            "rows_by_type_and_confidence": {t: {c: int(by_type_conf.loc[t, c]) for c in by_type_conf.columns} for t in by_type_conf.index},
            "protein_molecule_pairs": int(len(multi)),
            "pairs_with_one_high_type": int((multi["Pair_Types_High"].ne("") & ~multi["Pair_Types_High"].str.contains(",")).sum()),
            "pairs_with_several_high_types": int(multi["Pair_Types_High"].str.contains(",").sum()),
            "pairs_without_high_type": int(multi["Pair_Types_High"].eq("").sum()),
            "high_confidence_export": {**lost, "rows_by_type": high["Interaction_Type"].value_counts().to_dict() if len(high) else {},
                                       "proteins": int(high["Uni_SwissProt"].nunique()),
                                       "protein_molecule_pairs": int(high[["Uni_SwissProt"]].assign(
                                           _pair_molecule=pair_molecule_key(high)).drop_duplicates().shape[0])},
            "top_unresolved": typed_unres.head(30).to_dict(orient="records"),
        }

    # ---- numbers for the QC file, including the other policies so that the decision can be made with data
    by_policy = {}
    for pol in POLICIES:
        lg = legacy_export(rows, pol, args.include_nonexperimental, exclude_generic)
        by_policy[pol] = {"rows": int(len(lg)), "protein_molecule_pairs": int(lg[["Uni_SwissProt", "molecule_ID"]].drop_duplicates().shape[0]),
                          "proteins": int(lg["Uni_SwissProt"].nunique())}
    water = waterfall(rows, args.unspecified_policy, args.include_nonexperimental, exclude_generic)
    without = mol[mol["SMILES"].isna()]
    sub_rows = rows[rows["Claim_Type"].eq("substrate")]
    unresolved = (sub_rows[sub_rows["SMILES"].isna()].groupby("ChEBI_ID")
                  .agg(substrate_rows=("Uni_SwissProt", "size"), substrate_proteins=("Uni_SwissProt", "nunique")))
    unresolved = (without[["molecule_ID", "Molecule_Name"]].merge(unresolved, left_on="molecule_ID", right_index=True, how="left")
                  .fillna({"substrate_rows": 0, "substrate_proteins": 0}).astype({"substrate_rows": int, "substrate_proteins": int})
                  .sort_values(["substrate_proteins", "substrate_rows", "molecule_ID"], ascending=[False, False, True]))
    kept_pairs = legacy[["Uni_SwissProt", "molecule_ID"]].drop_duplicates()
    top_kept = (kept_pairs.groupby("molecule_ID").size().sort_values(ascending=False).head(40))
    smiles_by_source = Counter(mol.loc[mol["SMILES"].notna(), "SMILES_Source"])

    # ---- write
    if not args.no_backup and Path(args.output_legacy).is_file():
        backup = Path(args.output_legacy).with_suffix(".pre_stage2_rewrite.pkl")
        if not backup.exists():
            shutil.copy2(args.output_legacy, backup)
            log(f"kept the previous old-schema file as {backup.name}")
    previous_accessions = None
    prev = Path(args.output_legacy).with_suffix(".pre_stage2_rewrite.pkl")
    if prev.is_file():
        try:
            previous_accessions = set(pd.read_pickle(prev)["Uni_SwissProt"])
        except Exception:  # noqa: BLE001
            previous_accessions = None
    atomic_pickle(pairs, args.output_pairs)
    atomic_pickle(legacy, args.output_legacy)
    atomic_tsv(unresolved, args.unresolved)
    if typed_on:
        atomic_pickle(typed, args.output_typed)
        atomic_pickle(high, args.output_high)
        atomic_tsv(typed_unres, args.typed_unresolved)

    report = {
        "script": SCRIPT_NAME, "script_version": SCRIPT_VERSION, "finished_utc": utc_now(),
        "seconds": round(time.time() - t0, 1), "python": platform.python_version(), "pandas": pd.__version__,
        "parameters": {"unspecified_policy": args.unspecified_policy, "keep_generic": args.keep_generic,
                       "include_nonexperimental": args.include_nonexperimental, "live_chebi": args.live_chebi},
        "inputs": {"evidence_sha256": sha256_of(args.evidence), "cofactor_list_sha256": sha256_of(args.cofactors),
                   "cofactor_list_namespaces": dict(list_spaces), "chebi_tables": table_info,
                   "lookup_cache_entries": len(cache), "class_table_used": bool(class_map), "class_table_conflicts": class_conflicts},
        "counts": {
            "evidence_rows": int(len(evidence)), "single_molecule_rows": int(len(single)),
            "rows_left_out_by_kind_and_claim": skipped.to_dict(orient="records"),
            "molecules": int(len(mol)), "molecules_with_smiles": int(mol["SMILES"].notna().sum()),
            "molecules_without_smiles": int(len(without)), "smiles_by_source": dict(smiles_by_source),
            "smiles_conflicts_between_sources": int(table_conflicts),
            "smiles_generic_molecules": int(mol["Smiles_Generic"].sum()),
            "smiles_multi_component_molecules": int(mol["Smiles_Multi_Component"].sum()),
            "smiles_not_parsed_by_rdkit": int((mol["Smiles_Parse_OK"] == False).sum()),  # noqa: E712
            "molecules_in_cofactor_energy_list": int(mol["In_Cofactor_Energy_List"].sum()),
            "molecules_common_small": int(mol["Is_Common_Small"].sum()),
            "pair_rows": int(len(pairs)), "pair_rows_by_claim_type": pairs["Claim_Type"].value_counts().to_dict(),
            "legacy_rows": int(len(legacy)), "legacy_protein_molecule_pairs": int(kept_pairs.shape[0]),
            "legacy_proteins": int(legacy["Uni_SwissProt"].nunique()),
            "legacy_generic_structure_rows": int(legacy["SMILES"].map(lambda s: "*" in s).sum()),
            "legacy_rows_by_unspecified_policy": by_policy,
            "waterfall": water,
            "accessions_in_previous_file": None if previous_accessions is None else len(previous_accessions),
            "accessions_in_both_previous_and_new": None if previous_accessions is None else len(previous_accessions & set(legacy["Uni_SwissProt"])),
        },
        "live_chebi": live_stats,
        "typed": typed_report,
        "top_exported_molecules_by_protein_count": [{"molecule_ID": k, "name": names.get(k, ""), "proteins": int(v),
                                                       "in_cofactor_energy_list": False} for k, v in top_kept.items()],
        "top_unresolved_substrate_molecules": unresolved.head(30).to_dict(orient="records"),
    }
    atomic_json(report, args.qc)

    c = report["counts"]
    log(f"molecules: {c['molecules']:,}; with structure {c['molecules_with_smiles']:,} {c['smiles_by_source']}; "
        f"without {c['molecules_without_smiles']:,} (see {Path(args.unresolved).name})")
    log(f"flags: cofactor/energy list {c['molecules_in_cofactor_energy_list']:,}, common small {c['molecules_common_small']:,}, "
        f"generic structures {c['smiles_generic_molecules']:,}, multi-component {c['smiles_multi_component_molecules']:,}")
    for step in water:
        log(f"  {step['step']:<48s} rows {step['rows']:>9,}   protein x molecule pairs {step['pairs']:>8,}")
    log(f"old-schema file: {c['legacy_rows']:,} rows, {c['legacy_protein_molecule_pairs']:,} protein x molecule pairs, "
        f"{c['legacy_proteins']:,} proteins (policy {args.unspecified_policy}; {c['legacy_generic_structure_rows']:,} rows with generic structures"
        f"{'' if args.keep_generic else ', left out by default'})")
    for pol, v in by_policy.items():
        log(f"  policy {pol:<11s}: {v['rows']:>7,} rows, {v['protein_molecule_pairs']:>7,} pairs, {v['proteins']:>6,} proteins")
    log(f"pairs table: {c['pair_rows']:,} rows -> {args.output_pairs}")
    if typed_on:
        log(f"typed interaction table: {typed_report['rows']:,} rows for {typed_report['protein_molecule_pairs']:,} protein x molecule pairs -> {args.output_typed}")
        for t in INTERACTION_TYPES:
            v = typed_report["rows_by_type_and_confidence"].get(t)
            if v:
                log(f"  {t:<16s} high {v['high']:>8,}   medium {v['medium']:>8,}   low {v['low']:>8,}")
        hx = typed_report["high_confidence_export"]
        log(f"high-confidence file: {hx['end']:,} rows, {hx['protein_molecule_pairs']:,} pairs, {hx['proteins']:,} proteins {hx['rows_by_type']} -> {args.output_high}")
        log(f"  pairs with one high type {typed_report['pairs_with_one_high_type']:,}, with several {typed_report['pairs_with_several_high_types']:,}; "
            f"unresolved / without structure: see {Path(args.typed_unresolved).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
