#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 2-3 - 3D structure evidence for every protein x molecule pair (BioLiP + wwPDB ligand dictionary + RCSB / PDBe)

Question answered for each row of a pair table: "is there an experimental structure of this protein with this molecule bound, and what
does it show?"  Nothing in the earlier stages reads structures (the models use ESM2 sequence and MoLFormer SMILES embeddings only).

Inputs
------
a pair table (default: the typed and the high-confidence table of stage 2-2; any table with a protein column and a SMILES or
Structure_Key column works, e.g. EMMI_Dataset.pkl with --pairs ... --protein-col ... --smiles-col ...)
BioLiP2 flat file   data/raw_data/BioLiP/BioLiP.txt.gz   (--biolip; --download fetches it)
                    Every protein-ligand complex of the PDB that BioLiP considers biologically relevant: one line per ligand binding site
                    with the PDB entry, receptor chain, resolution (-1 = none, e.g. NMR), ligand code (wwPDB chemical component id),
                    binding-site residues, catalytic-site residues, EC number, measured affinities and the UniProt accession of the chain.
wwPDB chemical component dictionary   data/raw_data/wwPDB/components.cif.gz   (--ccd; --download fetches it)
                    Gives every ligand code a structure (SMILES, InChIKey), so a BioLiP ligand can be compared with the molecule of a pair.
RCSB (GraphQL) or PDBe (REST)   experimental method of each PDB entry that matters (X-ray, NMR, EM ...); answers are cached in
                    data/processed_data/uniprot/2-3-pdb_entry_methods.json; --pdb-methods FILE.tsv (columns pdb_id, method) overrides, --no-network
                    never asks.

How a pair is matched (Structure_Evidence)
-------------------------------------------
Pair and ligand are compared by Structure_Key, the same key stage 2-2 writes: the first 25 characters of the RDKit InChIKey (connectivity and
stereo, independent of protonation and charge, so ATP and ATP(4-) agree and D- and L-lactate do not). Then, in this order:
  complex_exact          a BioLiP entry of THIS protein has a ligand with the same key
  complex_parent         same, after reducing a multi-component SMILES (salt, hydrate ...) to its largest component
  complex_skeleton       same connectivity (first 14 characters), different stereo / charge layer: same ligand family, not proven identical
  protein_other_ligands  the protein is in BioLiP, but none of its ligands is this molecule (BioLiP leaves out common crystallisation
                         additives, so this is "no ligand-bound structure found", not "no structure exists")
  protein_not_in_biolip  the protein has no entry in BioLiP
  molecule_not_matchable the pair has no readable structure (no SMILES, generic * atoms)
  not_checked            the row has no protein accession
Metal complexes (heme, Fe-S clusters, cobalamin ...) are often written differently in the two sources and then stay at skeleton level or
below. A structure shows that a molecule BINDS; it does not say whether it is a substrate, cofactor, activator or inhibitor, so Confidence is
never changed by this stage.

What is added to every row
--------------------------
Structure_Evidence, Protein_In_BioLiP, Protein_N_BioLiP_Entries, N_Complex_Entries, PDB_IDs (best first, at most --max-pdb-ids), Best_PDB_ID,
Best_Resolution, Best_Method, Structure_Methods, Ligand_CCD_IDs, Best_Receptor_Chain, Contact_Residues_Best (UniProt numbering, e.g.
"H15,G16"), Contact_Residues_All (union over all matched entries), N_Contact_Residues_Best, Catalytic_Residues_All, Residue_Mapping
(ok | partial | failed | n/a, of the best entry). Best = lowest resolution; entries without resolution (NMR ...) come after all entries with one.
A second table, 2-3-structure_complexes.pkl, has one row per protein x molecule x PDB entry x chain x ligand with the residues in PDB and in
UniProt numbering, the catalytic-site residues, EC number, affinities (BioLiP columns 14-17) and PubMed id.

Residues in UniProt numbering: BioLiP lists the binding-site residues also "renumbered from 1" on the receptor sequence of column 21 (the
readme calls it "Receptor sequence"; whether it also holds residues without coordinates does not matter here). That sequence is aligned to
the UniProt sequence of the pair table (exact match first, else a semi-global alignment with identity scoring and free end gaps, so tags,
unobserved loops, truncations and point mutations are handled; a point mutation at the very first or last residue of a chain stays
unmapped); every listed residue is checked against the letter of its own line's column 21, a mismatch is counted, not mapped, and a warning
is printed when more than 5 % do not fit. Needs a sequence column (Protein_Sequence in the stage 2-2 tables).

Written to be run offline once the two big files are on disk. The sandbox this was written in had no access to any of the servers, so the
code has never seen a real BioLiP, CCD or RCSB/PDBe answer. The 21 columns of BioLiP were checked against the official readme
(zhanglab.comp.nus.edu.sg/BioLiP2/download/readme.txt), the CCD and the two web services against their public documentation. At run time the
first data lines of every file are tested and the stage stops with the first line it saw if the layout is not the expected one (exit code 3).

Outputs (next to each input unless --output-dir is given)
-------------------------------------------------------
<input stem>_structure.pkl, 2-3-structure_complexes.pkl, 2-3-structure_evidence.qc.json, 2-3-structure_unresolved_ligands.tsv,
2-3-pdb_entry_methods.json

Run:  python 2-3-Structure_Evidence_BioLiP.py --download      (first time: fetches BioLiP and the ligand dictionary, about 0.5 GB)
      python 2-3-Structure_Evidence_BioLiP.py                 (afterwards)
      python 2-3-Structure_Evidence_BioLiP.py --biolip /path/BioLiP.txt.gz --ccd /path/components.cif.gz --no-network
Exit codes: 0 done, 2 input problem, 3 unexpected file layout / damaged file, 4 download failed.
Cite: BioLiP2 (Zhang et al., Nucleic Acids Res. 2024), wwPDB chemical component dictionary, RCSB PDB / PDBe.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import platform
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict, namedtuple
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_NAME = "2-3-Structure_Evidence_BioLiP.py"
SCRIPT_VERSION = "2026-12-24-stage2-3-v2"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_data"
UNIPROT_DIR = PROCESSED_DIR / "uniprot"
DEFAULT_BIOLIP = RAW_DIR / "BioLiP" / "BioLiP.txt.gz"
DEFAULT_CCD = RAW_DIR / "wwPDB" / "components.cif.gz"
DEFAULT_PAIR_FILES = [UNIPROT_DIR / "2-2-uniprot_interactions_typed.pkl", UNIPROT_DIR / "2-2-uniprot_interactions_high_confidence.pkl"]
METHODS_CACHE_FILE = UNIPROT_DIR / "2-3-pdb_entry_methods.json"
COMPLEXES_FILE = UNIPROT_DIR / "2-3-structure_complexes.pkl"
QC_FILE = UNIPROT_DIR / "2-3-structure_evidence.qc.json"
UNRESOLVED_LIGANDS_FILE = UNIPROT_DIR / "2-3-structure_unresolved_ligands.tsv"

# Candidate locations (the BioLiP file name is the one of the official download page; its exact URL could not be checked from the
# sandbox, so --biolip-url overrides and a manual download works: see the error message).
BIOLIP_URLS = ["https://zhanglab.comp.nus.edu.sg/BioLiP2/download/BioLiP.txt.gz",
               "https://seq2fun.dcmb.med.umich.edu/BioLiP2/download/BioLiP.txt.gz"]
CCD_URLS = ["https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"]
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
PDBE_SUMMARY_URL = "https://www.ebi.ac.uk/pdbe/api/pdb/entry/summary"
USER_AGENT = "EMMA-stage-2-3/1.0 (research pipeline; contact: BojarLab)"

BIOLIP_NCOLS = 21
NON_SMALL_MOLECULE_LIGANDS = {"PEPTIDE", "DNA", "RNA"}
EVIDENCE_CLASSES = ["complex_exact", "complex_parent", "complex_skeleton", "protein_other_ligands", "protein_not_in_biolip",
                    "molecule_not_matchable", "not_checked"]
COMPLEX_CLASSES = ("complex_exact", "complex_parent", "complex_skeleton")
SEQUENCE_COLUMN_CANDIDATES = ["Protein_Sequence", "Sequence", "Uni_Sequence", "Protein_Seq", "Seq"]
STRUCTURE_COLUMNS = [
    "Structure_Evidence", "Protein_In_BioLiP", "Protein_N_BioLiP_Entries", "N_Complex_Entries", "PDB_IDs", "Best_PDB_ID", "Best_Resolution",
    "Best_Method", "Structure_Methods", "Ligand_CCD_IDs", "Best_Receptor_Chain", "Contact_Residues_Best", "Contact_Residues_All",
    "N_Contact_Residues_Best", "Catalytic_Residues_All", "Residue_Mapping",
]
COMPLEX_COLUMNS = [
    "Uni_SwissProt", "Structure_Key", "Protein_Sequence_SHA256", "Match_Level", "PDB_ID", "Receptor_Chain", "Resolution", "Method", "Ligand_CCD_ID", "Ligand_Chain",
    "Ligand_Resnum", "Ligand_Serial", "Binding_Site_Code", "Contact_Residues_PDB", "Contact_Residues_UniProt", "N_Contact", "N_Contact_Unmapped",
    "N_Contact_Mutated", "Catalytic_Residues_PDB", "Catalytic_Residues_UniProt", "EC_Number", "Affinity_Manual", "Affinity_BindingMOAD",
    "Affinity_PDBbind", "Affinity_BindingDB", "PubMed_ID", "Residue_Mapping", "Chain_Alignment", "Chain_Coverage", "Chain_Identity",
]
MAX_DP_CELLS = 250_000_000          # longest alignment we attempt (query x target residues); longer chains are reported, not aligned

_INCHIKEY25 = re.compile(r"^[A-Z]{14}-[A-Z]{10}$")
_PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
_BS_RE = re.compile(r"^BS\d+$")
_ACC_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$")
_SEQ_RE = re.compile(r"^[A-Za-z*]+$")
_RES_TOKEN = re.compile(r"^([A-Za-z])(-?\d+)([A-Za-z]?)$")
_ISOFORM_RE = re.compile(r"-\d+$")

_sleep = time.sleep      # tests replace this


class StageError(RuntimeError):
    """A problem the user can fix. ``code`` is the exit code."""

    def __init__(self, message, code=2):
        super().__init__(message)
        self.code = code


class NetworkError(RuntimeError):
    pass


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


def open_text(path):
    """Text handle of a plain or gzip file (decided by the magic bytes, not by the extension)."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return open(path, "rt", encoding="utf-8", errors="replace", newline="")


def _isnull(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _text(value):
    return "" if _isnull(value) else str(value).strip()


def norm_accession(value):
    """UniProt accession without isoform suffix, upper case; '' for missing."""
    acc = _text(value).upper()
    if acc in ("", "-", "?", "NAN", "NONE"):
        return ""
    return _ISOFORM_RE.sub("", acc)


# ------------------------------------------------------------------------------------------------ network
def _is_loopback(url):
    host = urllib.parse.urlparse(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def _open_url(req, timeout):
    if _is_loopback(req.full_url):        # a test server on this machine: never through a proxy
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def http_call(url, data=None, headers=None, timeout=120, retries=3, backoff=2.0):
    """Body of a response as bytes. Connection errors and HTTP 429 / 5xx are retried with growing waits; other errors raise at once."""
    hdrs = {"User-Agent": USER_AGENT}
    hdrs.update(headers or {})
    last = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdrs)
        try:
            with _open_url(req, timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code} {exc.reason}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                _sleep(backoff * (attempt + 1))
                continue
            raise NetworkError(f"{url}: {last}")
        except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
            last = str(getattr(exc, "reason", exc) or type(exc).__name__)
            if attempt < retries:
                _sleep(backoff * (attempt + 1))
                continue
            raise NetworkError(f"{url}: {last}")
    raise NetworkError(f"{url}: {last}")


def download_file(urls, target, validate, log=print, timeout=300):
    """Download the first URL that gives a file ``validate(path) -> (ok, message)`` accepts; written atomically. Returns the URL used."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=str(target.parent))
        os.close(fd)
        try:
            log(f"downloading {url} -> {target} ...")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            got, next_report = 0, 100 << 20
            with _open_url(req, timeout) as resp, open(tmp, "wb") as out:
                expected = resp.headers.get("Content-Length")
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if got >= next_report:
                        log(f"  {got >> 20} MB ...")
                        next_report += 100 << 20
            if expected is not None and str(expected).isdigit() and int(expected) != got:
                raise NetworkError(f"incomplete download ({got:,} of {int(expected):,} bytes)")
            ok, message = validate(tmp)
            if not ok:
                raise NetworkError(f"not the expected file ({message})")
            os.replace(tmp, target)
            return url
        except (OSError, NetworkError, EOFError, http.client.HTTPException) as exc:      # URLError and HTTPError are OSErrors
            errors.append(f"{url}: {getattr(exc, 'reason', None) or exc or type(exc).__name__}")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    raise NetworkError("; ".join(errors) if errors else "no URL given")


def check_gzip_complete(path, block=1 << 22):
    """(ok, message): the gzip stream of ``path`` can be read to its end (catches truncated downloads)."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(block):
                pass
    except (EOFError, OSError, gzip.BadGzipFile) as exc:        # noqa: PERF203
        return False, f"damaged or incomplete gzip file: {exc}"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ structure keys
def _chem():
    """RDKit's Chem module with its log silenced, or None without RDKit."""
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


def _mol_key(Chem, mol):
    try:
        key = Chem.MolToInchiKey(mol)
        if key:
            return key[:25]
    except Exception:  # noqa: BLE001
        pass
    return Chem.MolToSmiles(mol)


def structure_key(smiles):
    """The key of stage 2-2 (kept identical on purpose; a test compares the two): the first 25 characters of the InChIKey (connectivity and
    stereo, independent of protonation and charge); the canonical isomeric SMILES where RDKit has no InChI; None if RDKit cannot read it."""
    Chem = _chem()
    if Chem is None or _isnull(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return _mol_key(Chem, mol)


def parent_key(smiles):
    """Key of the largest component (most heavy atoms; ties: smaller key) of a multi-component SMILES; None for a single component or an
    unreadable SMILES."""
    Chem = _chem()
    if Chem is None or _isnull(smiles) or "." not in str(smiles):
        return None
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) < 2:
        return None
    best = min(((-f.GetNumHeavyAtoms(), _mol_key(Chem, f)) for f in frags))
    return best[1]


def skeleton_of(key):
    """Connectivity part of an InChIKey-based key (14 characters); None for keys that are not InChIKey based."""
    if key and _INCHIKEY25.match(key):
        return key[:14]
    return None


# ------------------------------------------------------------------------------------------------ chemical component dictionary
def split_cif_line(line):
    """Tokens of one mmCIF line: quoted strings keep their blanks (a quote closes only before white space or the end of the line), a '#'
    that starts a token begins a comment."""
    tokens, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c in "'\"":
            j = i + 1
            while j < n and not (line[j] == c and (j + 1 == n or line[j + 1] in " \t\r\n")):
                j += 1
            tokens.append(line[i + 1:j])
            i = j + 1
            continue
        if c == "#":
            break
        j = i
        while j < n and line[j] not in " \t\r\n":
            j += 1
        tokens.append(line[i:j])
        i = j
    return tokens


def _text_field(lines, i):
    """Semicolon text field starting at lines[i] (which starts with ';'): (text, index after the closing line)."""
    parts = [lines[i][1:].rstrip("\r\n")]
    i += 1
    while i < len(lines) and not lines[i].startswith(";"):
        parts.append(lines[i].rstrip("\r\n"))
        i += 1
    return "\n".join(parts).strip(), i + 1


def parse_cif_block(lines):
    """One data block of the chemical component dictionary -> {'items': {tag: value}, 'loops': {first tag: (tags, rows)}}.
    Loops are only read for the categories this stage needs (_pdbx_chem_comp_descriptor); others are skipped."""
    items, loops = {}, {}
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        if s.startswith("loop_"):
            i += 1
            tags = []
            while i < n and lines[i].lstrip().startswith("_"):
                tags.append(lines[i].split()[0])
                i += 1
            wanted = any(t.startswith("_pdbx_chem_comp_descriptor.") for t in tags)
            tokens = []
            while i < n:
                cur = lines[i]
                if cur.startswith(";"):
                    text, i = _text_field(lines, i)
                    if wanted:
                        tokens.append(text)
                    continue
                st = cur.strip()
                if st.startswith("_") or st.startswith("loop_") or st.startswith("data_"):
                    break
                if wanted and st and not st.startswith("#"):
                    tokens.extend(split_cif_line(cur))
                i += 1
            if wanted and tags:
                width = len(tags)
                rows = [tokens[k:k + width] for k in range(0, len(tokens) - width + 1, width)]
                loops[tags[0]] = (tags, rows)
            continue
        if s.startswith("_"):
            parts = split_cif_line(s)
            tag = parts[0]
            if len(parts) >= 2:
                items[tag] = parts[1]
                i += 1
            else:
                i += 1
                if i < n and lines[i].startswith(";"):
                    items[tag], i = _text_field(lines, i)
                elif i < n:
                    toks = split_cif_line(lines[i])
                    items[tag] = toks[0] if toks else ""
                    i += 1
            continue
        i += 1
    return {"items": items, "loops": loops}


def ccd_descriptors(block):
    """[(type, program, version, descriptor)] of a parsed block."""
    out = []
    for tags, rows in block["loops"].values():
        names = [t.split(".", 1)[1] for t in tags]
        if "descriptor" not in names or "type" not in names:
            continue
        ix_type, ix_desc = names.index("type"), names.index("descriptor")
        ix_prog = names.index("program") if "program" in names else None
        ix_ver = names.index("program_version") if "program_version" in names else None
        for row in rows:
            out.append((row[ix_type], row[ix_prog] if ix_prog is not None else "", row[ix_ver] if ix_ver is not None else "", row[ix_desc]))
    return out


def _smiles_priority(descriptor_type, program):
    base = 0 if descriptor_type == "SMILES_CANONICAL" else 1
    prog = 0 if "openeye" in program.lower() else 1 if "cactvs" in program.lower() else 2
    return (base, prog)


def ligand_info_from_block(block):
    """Keys of a ligand from its dictionary entry: the RDKit key of its best-ranked readable SMILES and the dictionary's own InChIKey (25
    characters). Returns {'keys': [...], 'name', 'formula', 'smiles', 'key_source'}."""
    descriptors = ccd_descriptors(block)
    smiles_used, smiles_key = "", None
    for dtype, program, _v, value in sorted((d for d in descriptors if d[0] in ("SMILES", "SMILES_CANONICAL")),
                                            key=lambda d: (_smiles_priority(d[0], d[1]), d[3])):
        key = structure_key(value)
        if key:
            smiles_used, smiles_key = value, key
            break
    ik = next((d[3][:25] for d in descriptors if d[0] == "InChIKey" and _INCHIKEY25.match(d[3][:25] or "")), None)
    keys = sorted({k for k in (smiles_key, ik) if k})
    source = "none" if not keys else ("smiles+inchikey" if smiles_key and ik and smiles_key == ik else "smiles_inchikey_differ" if smiles_key and ik
                                      else "smiles" if smiles_key else "inchikey")
    items = block["items"]
    return {"keys": keys, "name": items.get("_chem_comp.name", ""), "formula": items.get("_chem_comp.formula", ""),
            "smiles": smiles_used, "key_source": source}


def read_ccd(path, wanted_ids, log=print):
    """Stream components.cif(.gz); parse only the blocks in ``wanted_ids``. Returns (ligands: id -> info, stats)."""
    wanted = {w.upper() for w in wanted_ids}
    ligands, stats = {}, Counter()
    current, buf, collect = None, [], False

    def finish():
        if collect and current is not None:
            ligands[current] = ligand_info_from_block(parse_cif_block(buf))
            stats[ligands[current]["key_source"]] += 1

    try:
        with open_text(path) as fh:
            for line in fh:
                if line.startswith("data_"):
                    finish()
                    stats["blocks"] += 1
                    current = line[5:].strip().upper()
                    collect = current in wanted
                    buf = []
                elif collect:
                    buf.append(line)
            finish()
    except (EOFError, OSError) as exc:
        raise StageError(f"{path}: cannot be read to its end ({exc}); download it again (delete the file and use --download).", 3)
    if stats["blocks"] == 0:
        raise StageError(f"{path}: no 'data_' blocks; this is not the wwPDB chemical component dictionary (components.cif.gz).", 3)
    return ligands, stats


def validate_ccd_file(path):
    try:
        with open_text(path) as fh:
            for line in fh:
                if line.strip():
                    return (line.startswith("data_"), "first line: " + line[:80].strip())
    except (EOFError, OSError) as exc:
        return False, str(exc)
    return False, "empty file"


# ------------------------------------------------------------------------------------------------ BioLiP
BioRec = namedtuple("BioRec", [
    "idx", "pdb", "chain", "resolution", "site", "ligand", "lig_chain", "lig_serial", "contact_pdb", "contact_renum", "catalytic_pdb",
    "catalytic_renum", "ec", "aff_manual", "aff_moad", "aff_pdbbind", "aff_bindingdb", "acc", "pubmed", "lig_resnum", "seq"])


class BiolipData:
    def __init__(self):
        self.records = []                            # BioRec of small-molecule ligands of the wanted proteins
        self.chain_seq = {}                          # (PDB id, receptor chain) -> observed receptor sequence (column 21) of its first record
        self.seq_pool = {}                           # one shared copy of every distinct column-21 sequence (BioRec.seq points into it)
        self.conflicting_chains = set()              # (PDB id, chain) seen with more than one receptor sequence
        self.protein_entries = defaultdict(set)      # accession -> PDB ids of ALL records (also peptide / DNA / RNA ligands)
        self.stats = Counter()
        self.first_line = ""


def biolip_accessions(field):
    return [norm_accession(a) for a in re.split(r"[,;\s]+", field) if norm_accession(a)]


def check_biolip_layout(fields):
    """Problems of one data line (empty list: it looks like BioLiP)."""
    if len(fields) < BIOLIP_NCOLS:
        return [f"{len(fields)} tab-separated columns instead of {BIOLIP_NCOLS}"]
    problems = []
    if not _PDB_ID_RE.match(fields[0].strip()):
        problems.append("column 1 is not a PDB id")
    try:
        float(fields[2])
    except ValueError:
        problems.append("column 3 (resolution) is not a number")
    if not _BS_RE.match(fields[3].strip()):
        problems.append("column 4 is not a binding-site code (BS01 ...)")
    accs = [a for a in re.split(r"[,;\s]+", fields[17].strip().upper()) if a and a not in ("-", "?")]
    if any(not _ACC_RE.match(a) for a in accs):
        problems.append("column 18 is not a UniProt accession")
    if not _SEQ_RE.match(fields[20].strip()):
        problems.append("column 21 is not a residue sequence")
    return problems


def parse_residue_tokens(text):
    """'N180 L181 A52A' -> ([(letter, number, insertion code)], [tokens that do not fit]). ';' separates sites and is treated as a blank."""
    good, bad = [], []
    for tok in text.replace(";", " ").split():
        m = _RES_TOKEN.match(tok)
        if m:
            good.append((m.group(1).upper(), int(m.group(2)), m.group(3)))
        else:
            bad.append(tok)
    return good, bad


def read_biolip(path, wanted, log=print, sample_lines=50):
    """Stream the BioLiP flat file and keep the records of the wanted accessions. Stops with StageError (code 3) if the first data lines
    do not have the documented layout."""
    wanted = set(wanted)
    data = BiolipData()
    stats = data.stats
    sample_n = sample_bad = 0
    sample_problems = Counter()

    def judge_sample():
        if sample_n and sample_bad / sample_n > 0.5:
            problem = "; ".join(f"{k} ({v} of {sample_n} lines)" for k, v in sample_problems.most_common(3))
            raise StageError(
                f"{path}: this does not look like the BioLiP flat file ({problem}).\nFirst data line: {data.first_line[:400]!r}\n"
                f"Expected {BIOLIP_NCOLS} tab-separated columns (PDB id, chain, resolution, binding-site code, ligand id, ... UniProt id, ..., "
                "receptor sequence). Download BioLiP.txt.gz from the BioLiP download page and pass it with --biolip.", 3)
        if sample_n == 0:
            raise StageError(f"{path}: no data lines found.", 3)

    try:
        with open_text(path) as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.split("\t")
                stats["lines"] += 1
                if sample_n < sample_lines:
                    if not data.first_line:
                        data.first_line = line
                    sample_n += 1
                    problems = check_biolip_layout(fields)
                    if problems:
                        sample_bad += 1
                        sample_problems.update(problems)
                    if sample_n == sample_lines:
                        judge_sample()
                if len(fields) < BIOLIP_NCOLS:
                    stats["malformed_lines"] += 1
                    continue
                accs = [a for a in biolip_accessions(fields[17]) if a in wanted]
                if not accs:
                    stats["lines_other_proteins"] += 1
                    continue
                pdb = fields[0].strip().upper()
                for acc in accs:
                    data.protein_entries[acc].add(pdb)
                ligand = fields[4].strip().upper()
                if not ligand:
                    stats["malformed_lines"] += 1
                    continue
                if ligand in NON_SMALL_MOLECULE_LIGANDS:
                    stats["records_peptide_dna_rna"] += 1
                    continue
                chain = fields[1].strip()
                try:
                    res = float(fields[2])
                except ValueError:
                    res = -1.0
                resolution = res if res > 0 else None
                seq = fields[20].strip().upper()
                seq = data.seq_pool.setdefault(seq, seq)
                if data.chain_seq.setdefault((pdb, chain), seq) is not seq:        # pooled strings: "is not" means "different sequence"
                    data.conflicting_chains.add((pdb, chain))
                for acc in accs:
                    data.records.append(BioRec(
                        len(data.records), pdb, chain, resolution, fields[3].strip(), ligand, fields[5].strip(), fields[6].strip(), fields[7].strip(),
                        fields[8].strip(), fields[9].strip(), fields[10].strip(), fields[11].strip(), fields[13].strip(), fields[14].strip(),
                        fields[15].strip(), fields[16].strip(), acc, fields[18].strip(), fields[19].strip(), seq))
                    stats["records_kept"] += 1
            if sample_n < sample_lines:
                judge_sample()
    except (EOFError, OSError) as exc:
        raise StageError(f"{path}: cannot be read to its end ({exc}); the download is probably incomplete: delete the file and use --download "
                         "(or download it again by hand).", 3)
    stats["chains_with_conflicting_sequences"] = len(data.conflicting_chains)
    return data


def validate_biolip_file(path):
    """(ok, message) for a downloaded file: gzip complete (if gzip) and the first data lines have the BioLiP layout."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        ok, msg = check_gzip_complete(path)
        if not ok:
            return False, msg
    n = bad = 0
    first = ""
    try:
        with open_text(path) as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line.strip() or line.startswith("#"):
                    continue
                first = first or line
                n += 1
                bad += bool(check_biolip_layout(line.split("\t")))
                if n >= 20:
                    break
    except (EOFError, OSError) as exc:
        return False, str(exc)
    if n == 0 or bad / n > 0.5:
        return False, f"first data line: {first[:120]!r}"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ chain -> UniProt numbering
ChainMap = namedtuple("ChainMap", ["method", "mapping", "coverage", "identity"])
_ALIGNER = None
ALIGNER_ERRORS = []        # first distinct problems with the aligner of this run (reported in the log and the QC file)


def _clean_seq(seq):
    """Upper case; everything that is not a letter becomes X (unknown residue, scores neutral in the alignment)."""
    return "".join(c if c.isalpha() else "X" for c in seq.upper())


def _get_aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from Bio import Align
        aligner = Align.PairwiseAligner()
        # Identity scoring, not BLOSUM: BioLiP chains are the protein itself (tags, truncations, unobserved loops, point mutations), and with
        # free end gaps a similarity matrix aligned tag residues to neighbouring protein residues (6 % of tag residues in a test against
        # known answers, 0.02 % with identity scoring).
        aligner.match_score = 2.0
        aligner.mismatch_score = -3.0
        aligner.wildcard = "X"
        aligner.mode = "global"
        aligner.open_gap_score = -6.0
        aligner.extend_gap_score = -0.25
        # free end gaps on both sequences (tags, truncations); set after the internal scores. The attribute names changed between Biopython
        # versions: end_gap_score exists in all of them, the older target_/query_ pair is the fallback.
        for names in (("end_gap_score",), ("target_end_gap_score", "query_end_gap_score")):
            try:
                for name in names:
                    setattr(aligner, name, 0.0)
                break
            except AttributeError:
                continue
        else:
            raise RuntimeError("this Biopython version has no end_gap_score / target_end_gap_score on PairwiseAligner")
        _ALIGNER = aligner
    return _ALIGNER


def _note_aligner_error(message):
    if message not in ALIGNER_ERRORS and len(ALIGNER_ERRORS) < 3:
        ALIGNER_ERRORS.append(message)


def map_chain(observed, protein):
    """Map each residue of an observed chain sequence (BioLiP column 21) onto the UniProt sequence.
    Returns ChainMap(method, mapping, coverage, identity): mapping[i] = 1-based UniProt position of residue i (0-based) or 0; method is
    exact | exact_multiple (positions remain unmapped) | aligned | failed:<reason>."""
    q, t = _clean_seq(observed), _clean_seq(protein)
    if not q or not t:
        return ChainMap("failed:empty_sequence", [0] * len(q), 0.0, 0.0)
    pos = t.find(q)
    if pos >= 0:
        multiple = t.find(q, pos + 1) >= 0
        if multiple:
            return ChainMap("exact_multiple", [0] * len(q), 0.0, 1.0)
        return ChainMap("exact", list(range(pos + 1, pos + len(q) + 1)), 1.0, 1.0)
    if len(q) * len(t) > MAX_DP_CELLS:
        return ChainMap("failed:too_long", [0] * len(q), 0.0, 0.0)
    try:
        aligner = _get_aligner()
    except ImportError:
        return ChainMap("failed:biopython_missing", [0] * len(q), 0.0, 0.0)
    except Exception as exc:  # noqa: BLE001  (another Biopython version with another interface: say so, do not stop the stage)
        _note_aligner_error(f"aligner setup: {type(exc).__name__}: {exc}")
        return ChainMap("failed:aligner_error", [0] * len(q), 0.0, 0.0)
    mapping, mapped, identical = [0] * len(q), 0, 0
    try:
        alignment = next(iter(aligner.align(t, q)))
        target_blocks, query_blocks = alignment.aligned
        for (ts, te), (qs, qe) in zip(target_blocks, query_blocks):
            ts, te, qs, qe = int(ts), int(te), int(qs), int(qe)
            for k in range(te - ts):
                mapping[qs + k] = ts + k + 1
                mapped += 1
                if q[qs + k] == t[ts + k] and q[qs + k] != "X":
                    identical += 1
    except Exception as exc:  # noqa: BLE001
        _note_aligner_error(f"alignment: {type(exc).__name__}: {exc}")
        return ChainMap("failed:aligner_error", [0] * len(q), 0.0, 0.0)
    coverage = mapped / len(q)
    identity = identical / mapped if mapped else 0.0
    if mapped == 0 or identity < 0.7:
        return ChainMap("failed:low_identity", [0] * len(q), coverage, identity)
    return ChainMap("aligned", mapping, coverage, identity)


def resolve_record(rec, protein_seq, cache, stats):
    """Residues of one BioLiP record in UniProt numbering. Returns a dict: status (ok | partial | failed | n/a), contact and catalytic residues
    as sorted [(position, UniProt letter)], counts of contact residues, unmapped and mutated ones, and how the chain was aligned.
    The residue numbers of a record count into the receptor sequence of the same line (column 21), so that sequence is used, not one looked
    up by PDB id and chain."""
    out = {"status": "n/a", "contact": [], "catalytic": [], "n_contact": 0, "n_unmapped": 0, "n_mutated": 0,
           "alignment": "none", "coverage": None, "identity": None}
    observed = rec.seq
    if not protein_seq or not observed:
        stats["records_without_sequence"] += 1
        return out
    key = (rec.acc, observed, protein_seq)
    if key not in cache:
        cache[key] = map_chain(observed, protein_seq)
        stats["chains_" + cache[key].method.split(":")[0]] += 1
        if cache[key].method.startswith("failed"):
            stats["chain_failure_" + cache[key].method.split(":", 1)[1]] += 1
    cm = cache[key]
    out.update(alignment=cm.method, coverage=round(cm.coverage, 4), identity=round(cm.identity, 4))

    def convert(text):
        tokens, bad = parse_residue_tokens(text)
        residues, unmapped, mutated = {}, len(bad), 0
        stats["tokens_checked"] += len(tokens)
        for letter, number, _icode in tokens:
            if not 1 <= number <= len(observed) or observed[number - 1] != letter:
                unmapped += 1
                stats["tokens_inconsistent"] += 1
                continue
            p = cm.mapping[number - 1]
            if p <= 0:
                unmapped += 1
                continue
            up_letter = protein_seq[p - 1].upper()
            if up_letter != letter and letter != "X":
                mutated += 1
            residues[p] = up_letter
        return sorted(residues.items()), len(tokens) + len(bad), unmapped, mutated

    contact, n_tokens, unmapped, mutated = convert(rec.contact_renum)
    catalytic = convert(rec.catalytic_renum)[0]
    out.update(contact=contact, catalytic=catalytic, n_contact=n_tokens, n_unmapped=unmapped, n_mutated=mutated)
    mapped = n_tokens - unmapped
    out["status"] = "n/a" if n_tokens == 0 else "ok" if unmapped == 0 else "partial" if mapped > 0 else "failed"
    stats["tokens_total"] += n_tokens
    stats["tokens_mapped"] += mapped
    return out


# ------------------------------------------------------------------------------------------------ experimental methods
def normalize_method(raw):
    """Readable name of the experimental method(s) of a PDB entry (RCSB: 'X-RAY DIFFRACTION', PDBe: 'X-ray diffraction' ...)."""
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    out = []
    for item in items:
        text = _text(item)
        if not text:
            continue
        up = text.upper()
        if "X-RAY" in up:
            name = "X-ray"
        elif "ELECTRON MICROSCOPY" in up or up in ("EM", "CRYO-EM", "CRYOEM"):
            name = "EM"
        elif "SOLID-STATE NMR" in up or "SOLID STATE NMR" in up:
            name = "NMR (solid-state)"
        elif "NMR" in up:
            name = "NMR"
        elif "NEUTRON" in up:
            name = "Neutron"
        elif "ELECTRON CRYSTALLOGRAPHY" in up:
            name = "Electron crystallography"
        else:
            name = text[:1].upper() + text[1:].lower()
        if name not in out:
            out.append(name)
    return " + ".join(out)


RCSB_QUERY = ("query ($ids: [String!]!) { entries(entry_ids: $ids) { rcsb_id exptl { method } "
              "rcsb_entry_info { experimental_method resolution_combined } } }")


def fetch_methods_rcsb(ids, url, timeout, retries=3):
    """{PDB id: {'method', 'resolution'}} from the RCSB GraphQL API for the ids it knows. Raises NetworkError on any failure of the call or
    on an unexpected answer (so the caller can fall back to PDBe)."""
    body = json.dumps({"query": RCSB_QUERY, "variables": {"ids": [i.upper() for i in ids]}}).encode()
    raw = http_call(url, data=body, headers={"Content-Type": "application/json", "Accept": "application/json"}, timeout=timeout, retries=retries)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise NetworkError(f"{url}: answer is not JSON ({exc})")
    if not isinstance(payload, dict) or payload.get("errors") or not isinstance((payload.get("data") or {}).get("entries"), list):
        raise NetworkError(f"{url}: unexpected GraphQL answer: {str(payload)[:200]}")
    out = {}
    for entry in payload["data"]["entries"]:
        if not isinstance(entry, dict) or not entry.get("rcsb_id"):
            continue
        info = entry.get("rcsb_entry_info") or {}
        methods = info.get("experimental_method") or [e.get("method") for e in (entry.get("exptl") or []) if isinstance(e, dict)]
        res = info.get("resolution_combined")
        res = res[0] if isinstance(res, list) and res else res
        method = normalize_method(methods)
        if method:
            out[str(entry["rcsb_id"]).upper()] = {"method": method, "resolution": float(res) if isinstance(res, (int, float)) else None}
    return out


def fetch_methods_pdbe(ids, url, timeout, retries=3):
    """{PDB id: {'method', 'resolution'}} from the PDBe summary API (POST, comma-separated lower-case ids)."""
    body = ",".join(i.lower() for i in ids).encode()
    raw = http_call(url, data=body, headers={"Content-Type": "text/plain", "Accept": "application/json"}, timeout=timeout, retries=retries)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise NetworkError(f"{url}: answer is not JSON ({exc})")
    if not isinstance(payload, dict):
        raise NetworkError(f"{url}: unexpected answer: {str(payload)[:200]}")
    out = {}
    for pid, value in payload.items():
        entry = value[0] if isinstance(value, list) and value else value
        if not isinstance(entry, dict):
            continue
        method = normalize_method(entry.get("experimental_method") or entry.get("experimental_method_class") or [])
        if method:
            res = entry.get("resolution")
            out[str(pid).upper()] = {"method": method, "resolution": float(res) if isinstance(res, (int, float)) else None}
    return out


def read_manual_methods(path):
    """pdb_id, method (optional resolution) table -> {PDB id: {'method', 'resolution'}}."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    cols = {c.lower(): c for c in df.columns}
    if "pdb_id" not in cols or "method" not in cols:
        raise StageError(f"--pdb-methods {path}: needs tab-separated columns pdb_id and method (optionally resolution).", 2)
    out = {}
    for _, row in df.iterrows():
        pid, method = _text(row[cols["pdb_id"]]).upper(), normalize_method(_text(row[cols["method"]]))
        if pid and method:
            res = _text(row[cols["resolution"]]) if "resolution" in cols else ""
            try:
                resolution = float(res) if res else None
            except ValueError:
                resolution = None
            out[pid] = {"method": method, "resolution": resolution}
    return out


def lookup_methods(pdb_ids, cache_path, manual_path, network, rcsb_url, pdbe_url, batch_size, timeout, log=print):
    """Experimental method of each PDB id. Order: manual table, cache, RCSB GraphQL, PDBe. Returns (methods, stats); ids nobody answered are
    absent from ``methods`` and counted in stats['missing']."""
    stats = Counter()
    methods = {}
    cache = {}
    if cache_path and Path(cache_path).is_file():
        try:
            loaded = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            cache = loaded.get("entries", {}) if isinstance(loaded, dict) else {}
        except (ValueError, OSError):
            log(f"WARNING: method cache {cache_path} is unreadable; ignored")
    manual = read_manual_methods(manual_path) if manual_path else {}
    todo = []
    for pid in sorted({p.upper() for p in pdb_ids}):
        if pid in manual:
            methods[pid] = manual[pid]
            stats["manual"] += 1
        elif isinstance(cache.get(pid), dict) and cache[pid].get("method"):
            methods[pid] = cache[pid]
            stats["cache"] += 1
        else:
            todo.append(pid)
    new = {}
    if todo and network:
        remaining = list(todo)
        for source, fetcher, url in (("rcsb", fetch_methods_rcsb, rcsb_url), ("pdbe", fetch_methods_pdbe, pdbe_url)):
            if not remaining:
                break
            failed = []
            for start in range(0, len(remaining), batch_size):
                batch = remaining[start:start + batch_size]
                try:
                    got = fetcher(batch, url, timeout)
                except NetworkError as exc:
                    stats[f"{source}_batches_failed"] += 1
                    log(f"WARNING: {source} method lookup failed for {len(batch)} entries: {exc}")
                    failed.extend(batch)
                    continue
                for pid in batch:
                    if pid in got:
                        new[pid] = dict(got[pid], source=source)
                        stats[source] += 1
                    else:
                        failed.append(pid)
                if cache_path:
                    cache.update(new)
                    atomic_json({"version": 1, "entries": cache}, cache_path)
            remaining = failed
    for pid, value in new.items():
        methods[pid] = value
    stats["missing"] = len([p for p in todo if p not in methods])
    stats["requested"] = len(todo)
    return methods, stats


# ------------------------------------------------------------------------------------------------ matching
class LigandIndex:
    """Which ligand codes carry a given key (exact) or a given connectivity part (skeleton)."""

    def __init__(self, ligands):
        self.by_key, self.by_skel = defaultdict(set), defaultdict(set)
        for code, info in ligands.items():
            for key in info["keys"]:
                self.by_key[key].add(code)
                skel = skeleton_of(key)
                if skel:
                    self.by_skel[skel].add(code)

    def match(self, full, parent, present):
        """(level, sorted ligand codes) of the best level among the ligand codes in ``present``; (None, [])."""
        if full:
            hit = self.by_key.get(full, set()) & present
            if hit:
                return "exact", sorted(hit)
        if parent:
            hit = self.by_key.get(parent, set()) & present
            if hit:
                return "parent", sorted(hit)
        hit = set()
        for key in (full, parent):
            skel = skeleton_of(key)
            if skel:
                hit |= self.by_skel.get(skel, set()) & present
        if hit:
            return "skeleton", sorted(hit)
        return None, []


def _rank_key(rec):
    return (0 if rec.resolution else 1, rec.resolution or 0.0, rec.pdb, rec.chain, rec.site, rec.ligand, rec.idx)


def fmt_residues(residues):
    return ",".join(f"{letter}{pos}" for pos, letter in residues)


def pick_sequence_column(df, requested):
    if requested:
        if requested not in df.columns:
            raise StageError(f"--sequence-col {requested!r} is not a column of the pair table (columns: {', '.join(map(str, df.columns))})", 2)
        return requested
    return next((c for c in SEQUENCE_COLUMN_CANDIDATES if c in df.columns), None)


def prepare_pairs(df, protein_col, smiles_col, key_col, sequence_col, stats, include_inactive=False):
    """Keep the original sequence and matching keys for each input row."""
    if protein_col not in df.columns:
        raise StageError(f"protein column {protein_col!r} not in the pair table (columns: {', '.join(map(str, df.columns))}); use --protein-col", 2)
    if key_col not in df.columns and smiles_col not in df.columns:
        raise StageError(f"the pair table has neither {key_col!r} nor {smiles_col!r}; use --smiles-col / --key-col", 2)
    accs = [norm_accession(v) for v in df[protein_col]]
    if not include_inactive:
        inactive = pd.Series(False, index=df.index)
        if "Binding" in df:
            inactive |= pd.to_numeric(df["Binding"], errors="coerce").eq(2)
        if "Mainclass" in df:
            inactive |= pd.to_numeric(df["Mainclass"], errors="coerce").eq(0)
        stats["rows_inactive_skipped"] += int(inactive.sum())
        accs = [None if skip else acc for acc, skip in zip(accs, inactive)]
    smiles = list(df[smiles_col]) if smiles_col in df.columns else [None] * len(df)
    given = list(df[key_col]) if key_col in df.columns else [None] * len(df)
    generic_flag = list(df["Smiles_Generic"]) if "Smiles_Generic" in df.columns else [False] * len(df)
    repaired_flag = list(df["Smiles_Repaired"]) if "Smiles_Repaired" in df.columns else [False] * len(df)
    cache_full, cache_parent = {}, {}
    fulls, parents = [], []
    for s, k, generic, repaired in zip(smiles, given, generic_flag, repaired_flag):
        s = _text(s)
        key = _text(k) or None
        if not _isnull(repaired) and bool(repaired):
            fulls.append(None)
            parents.append(None)
            stats["rows_unverified_repair"] += 1
            continue
        if "*" in s or (not _isnull(generic) and bool(generic) is True):
            fulls.append(None)           # a class of molecules (protein residue, acyl group ...), not a molecule one can look up in a structure
            parents.append(None)
            stats["rows_generic_structure"] += 1
            continue
        if s:
            if s not in cache_full:
                cache_full[s] = structure_key(s)
            stats["supplied_keys_disagree_with_smiles"] += int(key is not None and key != cache_full[s])
            stats["keys_computed"] += int(key is None)
            key = cache_full[s]
        parent = None
        if s and "." in s:
            if s not in cache_parent:
                cache_parent[s] = parent_key(s)
            parent = cache_parent[s]
            if parent == key:
                parent = None
        fulls.append(key)
        parents.append(parent)
    seqs = [_clean_seq(_text(seq)) for seq in df[sequence_col]] if sequence_col else [""] * len(df)
    seen = defaultdict(set)
    for acc, seq in zip(accs, seqs):
        if acc and seq:
            seen[acc].add(seq)
    stats["proteins_with_conflicting_sequences"] += sum(len(variants) > 1 for variants in seen.values())
    return accs, fulls, parents, seqs


def annotate(df, accs, fulls, parents, seqs, biolip, ligand_index, methods_fn, args, stats):
    """Compute STRUCTURE_COLUMNS for every row and the long complexes table. ``methods_fn(pdb_ids)`` returns {PDB id: {'method', ...}}."""
    by_protein = defaultdict(lambda: defaultdict(list))        # acc -> ligand code -> records
    for rec in biolip.records:
        by_protein[rec.acc][rec.ligand].append(rec)
    present_by_acc = {acc: set(d) for acc, d in by_protein.items()}

    # 1. match every distinct (protein, key, parent key)
    match = {}
    for acc, full, parent in sorted({(a, f, p) for a, f, p in zip(accs, fulls, parents) if a and f}, key=lambda t: (t[0], t[1], t[2] or "")):
        present = present_by_acc.get(acc, set())
        match[(acc, full, parent)] = ligand_index.match(full, parent, present) if present else (None, [])

    # 2. methods for the entries that matter
    needed = set()
    for (acc, full, parent), (level, codes) in match.items():
        if level:
            for code in codes:
                needed.update(r.pdb for r in by_protein[acc][code])
    methods = methods_fn(needed) if needed else {}

    def method_of(pdb):
        return methods.get(pdb, {}).get("method") or ""

    resolved, align_cache, rstats = {}, {}, Counter()

    def residues(rec, seq):
        key = (rec.idx, seq)
        if key not in resolved:
            resolved[key] = resolve_record(rec, seq, align_cache, rstats)
        return resolved[key]

    # 3. per distinct pair: annotation + long rows
    ann, long_rows = {}, []
    for acc, full, parent, seq in sorted({(a, f, p, s) for a, f, p, s in zip(accs, fulls, parents, seqs) if a and f},
                                         key=lambda t: (t[0], t[1], t[2] or "", t[3])):
        level, codes = match[(acc, full, parent)]
        if not level:
            continue
        recs = sorted((r for code in codes for r in by_protein[acc][code]), key=_rank_key)
        entries = []
        for r in recs:
            if r.pdb not in entries:
                entries.append(r.pdb)
        best = recs[0]
        best_res = residues(best, seq)
        sequence_hash = hashlib.sha256(seq.encode()).hexdigest() if seq else ""
        contact_all, catalytic_all = {}, {}
        for r in recs:
            info = residues(r, seq)
            contact_all.update(dict(info["contact"]))
            catalytic_all.update(dict(info["catalytic"]))
            long_rows.append({
                "Uni_SwissProt": acc, "Structure_Key": full, "Protein_Sequence_SHA256": sequence_hash,
                "Match_Level": level, "PDB_ID": r.pdb, "Receptor_Chain": r.chain,
                "Resolution": r.resolution if r.resolution else float("nan"), "Method": method_of(r.pdb), "Ligand_CCD_ID": r.ligand, "Ligand_Chain": r.lig_chain,
                "Ligand_Resnum": r.lig_resnum, "Ligand_Serial": r.lig_serial, "Binding_Site_Code": r.site, "Contact_Residues_PDB": r.contact_pdb,
                "Contact_Residues_UniProt": fmt_residues(info["contact"]), "N_Contact": info["n_contact"], "N_Contact_Unmapped": info["n_unmapped"],
                "N_Contact_Mutated": info["n_mutated"], "Catalytic_Residues_PDB": r.catalytic_pdb,
                "Catalytic_Residues_UniProt": fmt_residues(info["catalytic"]), "EC_Number": r.ec if r.ec not in ("", "?") else "",
                "Affinity_Manual": r.aff_manual, "Affinity_BindingMOAD": r.aff_moad, "Affinity_PDBbind": r.aff_pdbbind,
                "Affinity_BindingDB": r.aff_bindingdb, "PubMed_ID": r.pubmed, "Residue_Mapping": info["status"], "Chain_Alignment": info["alignment"],
                "Chain_Coverage": info["coverage"], "Chain_Identity": info["identity"]})
        used_methods = sorted({m for m in (method_of(p) for p in entries) if m})
        ann[(acc, full, parent, seq)] = {
            "Structure_Evidence": "complex_" + level, "N_Complex_Entries": len(entries), "PDB_IDs": ",".join(entries[:args.max_pdb_ids]),
            "Best_PDB_ID": best.pdb, "Best_Resolution": best.resolution if best.resolution else float("nan"), "Best_Method": method_of(best.pdb),
            "Structure_Methods": ",".join(used_methods), "Ligand_CCD_IDs": ",".join(codes), "Best_Receptor_Chain": best.chain,
            "Contact_Residues_Best": fmt_residues(best_res["contact"]), "Contact_Residues_All": fmt_residues(sorted(contact_all.items())),
            "N_Contact_Residues_Best": len(best_res["contact"]), "Catalytic_Residues_All": fmt_residues(sorted(catalytic_all.items())),
            "Residue_Mapping": best_res["status"]}
        stats["pairs_" + level] += 1
    stats.update(rstats)

    # 4. one value per row
    empty = {"N_Complex_Entries": 0, "PDB_IDs": "", "Best_PDB_ID": "", "Best_Resolution": float("nan"), "Best_Method": "", "Structure_Methods": "",
             "Ligand_CCD_IDs": "", "Best_Receptor_Chain": "", "Contact_Residues_Best": "", "Contact_Residues_All": "", "N_Contact_Residues_Best": 0,
             "Catalytic_Residues_All": "", "Residue_Mapping": "n/a"}
    columns = {c: [] for c in STRUCTURE_COLUMNS}
    for acc, full, parent, seq in zip(accs, fulls, parents, seqs):
        in_biolip = bool(acc) and acc in biolip.protein_entries
        if (acc, full, parent, seq) in ann:
            values = ann[(acc, full, parent, seq)]
        else:
            cls = ("not_checked" if not acc else "molecule_not_matchable" if not full else "protein_other_ligands" if in_biolip
                   else "protein_not_in_biolip")
            values = dict(empty, Structure_Evidence=cls)
        values = dict(values, Protein_In_BioLiP=in_biolip, Protein_N_BioLiP_Entries=len(biolip.protein_entries.get(acc, ())))
        for c in STRUCTURE_COLUMNS:
            columns[c].append(values[c])
    out = df.drop(columns=[c for c in STRUCTURE_COLUMNS if c in df.columns]).copy()
    for c in STRUCTURE_COLUMNS:
        out[c] = columns[c]
    complexes = pd.DataFrame(long_rows, columns=COMPLEX_COLUMNS)
    return out, complexes


def class_counts(table):
    counts = table["Structure_Evidence"].value_counts()
    return {c: int(counts.get(c, 0)) for c in EVIDENCE_CLASSES}


def qc_by_type(table):
    """Evidence class counts overall, per Interaction_Type and for Confidence == high (where those columns exist)."""
    out = {"all": class_counts(table)}
    if "Interaction_Type" in table.columns:
        out["by_interaction_type"] = {str(t): class_counts(g) for t, g in table.groupby("Interaction_Type", dropna=False)}
        if "Confidence" in table.columns:
            high = table[table["Confidence"].eq("high")]
            out["high_confidence_by_interaction_type"] = {str(t): class_counts(g) for t, g in high.groupby("Interaction_Type", dropna=False)}
    return out


# ------------------------------------------------------------------------------------------------ main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", nargs="+", default=None,
                   help="pair table(s) to annotate (pkl / parquet / csv / tsv); default: the typed and the high-confidence table of stage 2-2")
    p.add_argument("--protein-col", default="Uni_SwissProt", help="column with the UniProt accession (default Uni_SwissProt)")
    p.add_argument("--smiles-col", default="SMILES", help="column with the molecule SMILES (default SMILES)")
    p.add_argument("--key-col", default="Structure_Key", help="column with a ready structure key (default Structure_Key; computed from SMILES where missing)")
    p.add_argument("--sequence-col", default=None,
                   help="column with the UniProt sequence (default: first of " + ", ".join(SEQUENCE_COLUMN_CANDIDATES) + "); without one the residues "
                        "are not mapped to UniProt numbering (Residue_Mapping = n/a) but PDB ids, method and resolution are still given")
    p.add_argument("--biolip", default=str(DEFAULT_BIOLIP), help="BioLiP flat file (BioLiP.txt.gz)")
    p.add_argument("--biolip-url", action="append", default=None, help="where --download gets BioLiP (repeatable; default: the two project hosts)")
    p.add_argument("--ccd", default=str(DEFAULT_CCD), help="wwPDB chemical component dictionary (components.cif.gz)")
    p.add_argument("--ccd-url", action="append", default=None, help="where --download gets the dictionary (default: files.wwpdb.org)")
    p.add_argument("--download", action="store_true", help="download BioLiP and the dictionary when the files are missing (about 0.5 GB, needs network)")
    p.add_argument("--no-network", action="store_true", help="no download and no method lookup (methods then come from --pdb-methods and the cache)")
    p.add_argument("--include-inactive", action="store_true", help="also look up legacy negative rows for contradiction review")
    p.add_argument("--pdb-methods", default=None, help="tab-separated table pdb_id, method[, resolution]; wins over the cache and the servers")
    p.add_argument("--methods-cache", default=str(METHODS_CACHE_FILE))
    p.add_argument("--rcsb-url", default=RCSB_GRAPHQL_URL)
    p.add_argument("--pdbe-url", default=PDBE_SUMMARY_URL)
    p.add_argument("--method-batch", type=int, default=200, help="PDB ids per method request (default 200)")
    p.add_argument("--http-timeout", type=float, default=120.0)
    p.add_argument("--max-pdb-ids", type=int, default=25, help="PDB_IDs lists at most this many entries (the complexes table has all; default 25)")
    p.add_argument("--suffix", default="_structure", help="appended to the stem of each pair table for the output name (default _structure)")
    p.add_argument("--output-dir", default=None, help="where the annotated tables go (default: next to each input)")
    p.add_argument("--output-complexes", default=str(COMPLEXES_FILE))
    p.add_argument("--qc", default=str(QC_FILE))
    p.add_argument("--unresolved-ligands", default=str(UNRESOLVED_LIGANDS_FILE))
    return p


def _fetch_big_file(kind, path, urls, validate, log):
    try:
        used = download_file(urls, path, validate, log)
    except NetworkError as exc:
        raise StageError(f"{kind} could not be downloaded: {exc}\nDownload it by hand (BioLiP: https://zhanglab.comp.nus.edu.sg/BioLiP2/download.html, "
                         f"wwPDB dictionary: {CCD_URLS[0]}) and give the file with --biolip / --ccd.", 4)
    log(f"{kind}: downloaded from {used}")


def main(argv=None, log=print):
    args = build_parser().parse_args(argv)
    t0 = time.time()
    try:
        return _run(args, log, t0)
    except StageError as exc:
        log(f"ERROR: {exc}")
        return exc.code


def _run(args, log, t0):
    if _chem() is None:
        raise StageError("this stage needs RDKit to compare molecules by structure (conda install -c conda-forge rdkit).")
    stats = Counter()
    # ---- pair tables
    explicit = args.pairs is not None
    paths = [Path(p) for p in args.pairs] if explicit else DEFAULT_PAIR_FILES
    tables = []
    for pp in paths:
        if not pp.is_file():
            if explicit:
                raise StageError(f"pair table not found: {pp}")
            log(f"WARNING: default pair table not found: {pp} (run stage 2-2 first, or give --pairs)")
            continue
        try:
            tables.append((pp, read_table(pp)))
        except Exception as exc:  # noqa: BLE001
            raise StageError(f"{pp}: cannot be read as a table ({exc})")
    if not tables:
        raise StageError("no pair table to annotate (run stage 2-2, or give --pairs).")
    prepared, inputs_info = [], []
    for pp, df in tables:
        seq_col = pick_sequence_column(df, args.sequence_col)
        accs, fulls, parents, seqs = prepare_pairs(df, args.protein_col, args.smiles_col, args.key_col, seq_col, stats, args.include_inactive)
        if seq_col is None:
            log(f"{pp.name}: no sequence column found ({', '.join(SEQUENCE_COLUMN_CANDIDATES)}); residues stay in PDB numbering (Residue_Mapping = n/a)")
        prepared.append((pp, df, accs, fulls, parents, seqs))
        inputs_info.append({"path": str(pp), "sha256": sha256_of(pp), "rows": len(df), "sequence_column": seq_col,
                            "rows_with_key": sum(1 for f in fulls if f), "proteins": len({a for a in accs if a})})
        log(f"{pp.name}: {len(df):,} rows, {len({a for a in accs if a}):,} proteins, {sum(1 for f in fulls if f):,} rows with a structure key")
    wanted = {a for _, _, accs, _, _, _ in prepared for a in accs if a}

    # ---- big files
    biolip_path, ccd_path = Path(args.biolip), Path(args.ccd)
    if not biolip_path.is_file():
        if args.download and not args.no_network:
            _fetch_big_file("BioLiP", biolip_path, args.biolip_url or BIOLIP_URLS, validate_biolip_file, log)
        else:
            raise StageError(f"BioLiP file not found: {biolip_path}\nUse --download (needs network) or download BioLiP.txt.gz from "
                             "https://zhanglab.comp.nus.edu.sg/BioLiP2/download.html and pass it with --biolip.", 2)
    biolip = read_biolip(biolip_path, wanted, log)
    st = biolip.stats
    log(f"BioLiP: {st['lines']:,} lines read; {st['records_kept']:,} small-molecule binding sites for {len({r.acc for r in biolip.records}):,} of "
        f"{len(wanted):,} proteins ({len(biolip.protein_entries):,} proteins have any BioLiP entry, {st['records_peptide_dna_rna']:,} peptide / DNA / RNA "
        f"sites set aside, {st['malformed_lines']:,} malformed lines)")
    if st["lines"] and st["malformed_lines"] / st["lines"] > 0.01:
        log(f"WARNING: {st['malformed_lines']:,} of {st['lines']:,} BioLiP lines were malformed (more than 1 %)")
    if st["chains_with_conflicting_sequences"]:
        log(f"NOTE: {st['chains_with_conflicting_sequences']:,} (PDB id, chain) combinations occur with more than one receptor sequence in column 21; "
            "every record is mapped with the sequence of its own line, so the result is not affected, but the file differs from what the readme describes")

    ligand_codes = {r.ligand for r in biolip.records}
    if not ccd_path.is_file():
        if args.download and not args.no_network:
            _fetch_big_file("wwPDB dictionary", ccd_path, args.ccd_url or CCD_URLS, validate_ccd_file, log)
        else:
            raise StageError(f"chemical component dictionary not found: {ccd_path}\nUse --download (needs network) or download {CCD_URLS[0]} and pass it "
                             "with --ccd.", 2)
    ligands, ccd_stats = read_ccd(ccd_path, ligand_codes, log)
    unresolved = sorted(c for c in ligand_codes if c not in ligands or not ligands[c]["keys"])
    log(f"ligand dictionary: {len(ligands):,} of {len(ligand_codes):,} ligand codes found, {len(ligands) - sum(1 for c in ligands if not ligands[c]['keys']):,} "
        f"with a structure key ({dict(ccd_stats)})")
    ligand_index = LigandIndex(ligands)

    # ---- methods: one lookup serves all tables, and only for the PDB entries that end up in a complex
    methods_total, merged_methods, asked = Counter(), {}, set()

    def collect_methods(pdb_ids):
        fresh = {p for p in pdb_ids if p not in asked}
        if fresh:
            asked.update(fresh)
            found, mstats = lookup_methods(fresh, args.methods_cache, args.pdb_methods, not args.no_network, args.rcsb_url, args.pdbe_url,
                                           max(1, args.method_batch), args.http_timeout, log)
            merged_methods.update(found)
            methods_total.update(mstats)
            log(f"experimental methods: {len(fresh):,} PDB entries ({dict(mstats)})")
        return {p: merged_methods[p] for p in pdb_ids if p in merged_methods}

    # ---- annotate every table; the complexes table is shared
    results = [(pp, df, accs, fulls, parents, seqs, Counter()) for pp, df, accs, fulls, parents, seqs in prepared]

    out_dir = Path(args.output_dir) if args.output_dir else None
    qc_tables, complex_frames, outputs = {}, [], []
    for pp, df, accs, fulls, parents, seqs, pstats in results:
        table, complexes = annotate(df, accs, fulls, parents, seqs, biolip, ligand_index, collect_methods, args, pstats)
        target = (out_dir or pp.parent) / f"{pp.stem}{args.suffix}.pkl"
        if target.resolve() == pp.resolve():
            raise StageError(f"the output {target} would overwrite the input; use a non-empty --suffix or --output-dir")
        atomic_pickle(table, target)
        outputs.append(str(target))
        complexes = complexes.assign(Source_Table=pp.name)
        complex_frames.append(complexes)
        counts = qc_by_type(table)
        qc_tables[pp.name] = {"output": str(target), "rows": len(table), "evidence": counts, "stats": dict(pstats)}
        a = counts["all"]
        log(f"{pp.name} -> {target.name}: " + ", ".join(f"{k} {v:,}" for k, v in a.items() if v))
        for t, c in (counts.get("high_confidence_by_interaction_type") or {}).items():
            tot = sum(c.values())
            log(f"   high confidence {t}: {c['complex_exact']:,} exact, {c['complex_parent']:,} parent, "
                f"{c['complex_skeleton']:,} connectivity matches across {tot:,} rows")

    total_stats = Counter()
    for _, _, _, _, _, _, pstats in results:
        total_stats.update(pstats)
    if total_stats["tokens_checked"] and total_stats["tokens_inconsistent"] / total_stats["tokens_checked"] > 0.05:
        log(f"WARNING: for {total_stats['tokens_inconsistent']:,} of {total_stats['tokens_checked']:,} listed binding-site residues the letter does not "
            "match the receptor sequence of BioLiP column 21 at the listed (renumbered) position. The layout of the BioLiP file may differ from the "
            "documented one (see biolip.first_data_line in the QC file); UniProt-numbered residues are unreliable until this is understood.")
    if ALIGNER_ERRORS:
        log("WARNING: residues could not be mapped to UniProt numbering for some chains because the sequence aligner failed: "
            + " | ".join(ALIGNER_ERRORS) + " (Residue_Mapping = failed for them; PDB ids, method, resolution and ligand are not affected)")
    long_table = pd.concat(complex_frames, ignore_index=True) if complex_frames else pd.DataFrame(columns=COMPLEX_COLUMNS + ["Source_Table"])
    if len(long_table):
        key_cols = ["Uni_SwissProt", "Structure_Key", "Protein_Sequence_SHA256", "Match_Level", "PDB_ID", "Receptor_Chain", "Ligand_CCD_ID", "Ligand_Chain", "Ligand_Serial",
                    "Binding_Site_Code"]
        sources = long_table.groupby(key_cols, sort=False)["Source_Table"].agg(lambda s: ",".join(sorted(set(s)))).rename("Source_Tables")
        long_table = long_table.drop(columns=["Source_Table"]).drop_duplicates(subset=key_cols).merge(sources.reset_index(), on=key_cols, how="left")
        long_table = long_table.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
    else:
        long_table = long_table.drop(columns=["Source_Table"], errors="ignore")
    atomic_pickle(long_table, args.output_complexes)

    ligand_counts = Counter(r.ligand for r in biolip.records)
    unresolved_rows = [{"Ligand_CCD_ID": c, "Name": ligands.get(c, {}).get("name", ""), "Reason": "not in dictionary" if c not in ligands else "no readable structure",
                        "N_Records": ligand_counts[c]} for c in unresolved]
    unresolved_df = pd.DataFrame(unresolved_rows, columns=["Ligand_CCD_ID", "Name", "Reason", "N_Records"]).sort_values(
        ["N_Records", "Ligand_CCD_ID"], ascending=[False, True], kind="mergesort")
    atomic_tsv(unresolved_df, args.unresolved_ligands)

    qc = {
        "script": SCRIPT_NAME, "version": SCRIPT_VERSION, "run_utc": utc_now(), "seconds": round(time.time() - t0, 1),
        "python": platform.python_version(), "pandas": pd.__version__, "rdkit": _rdkit_version(), "biopython": _biopython_version(),
        "options": {k: v for k, v in vars(args).items()},
        "inputs": inputs_info,
        "biolip": {"path": str(biolip_path), "sha256": sha256_of(biolip_path), "stats": dict(biolip.stats), "first_data_line": biolip.first_line[:300],
                   "proteins_wanted": len(wanted), "proteins_with_small_molecule_sites": len({r.acc for r in biolip.records}),
                   "proteins_with_any_entry": len(biolip.protein_entries)},
        "ligand_dictionary": {"path": str(ccd_path), "sha256": sha256_of(ccd_path), "codes_needed": len(ligand_codes), "codes_found": len(ligands),
                              "stats": dict(ccd_stats), "codes_without_structure": len(unresolved)},
        "methods": dict(methods_total), "tables": qc_tables, "pairs_and_residue_mapping_total": dict(total_stats),
        "complexes_rows": int(len(long_table)), "outputs": outputs + [str(args.output_complexes), str(args.unresolved_ligands)],
        "preparation_stats": dict(stats), "aligner_errors": list(ALIGNER_ERRORS),
    }
    atomic_json(qc, args.qc)
    log(f"done in {time.time() - t0:.0f} s; complexes table: {len(long_table):,} rows -> {args.output_complexes}; QC: {args.qc}")
    if ligand_codes and unresolved and len(unresolved) / len(ligand_codes) > 0.2:
        log(f"WARNING: {len(unresolved):,} of {len(ligand_codes):,} ligand codes have no structure key (see {args.unresolved_ligands}); "
            "check that the dictionary file is complete")
    if methods_total.get("missing"):
        log(f"NOTE: the method of {methods_total['missing']:,} PDB entries is unknown (server unreachable or entry unknown); Best_Method is empty for "
            "them. Rerun later (answers are cached) or give --pdb-methods.")
    return 0


def _biopython_version():
    try:
        import Bio
        return Bio.__version__
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    sys.exit(main())
