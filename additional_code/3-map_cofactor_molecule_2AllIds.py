#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds data/processed_data/cofactors_list.txt (the "remove these molecules" list used by stages 2-2, 3, 4-2, 5-3, 6-5, 7-2,
8-2, 10 and 11) and data/processed_data/cofactor_energy_ids.tsv (which seed belongs to which group).

How it works
------------
Two hand-curated seed lists (cofactors, energy molecules; below) hold ChEBI ids, KEGG compound ids (C#####) and PubChem CIDs.
External source IDs are resolved through PubChem substance records. Unique CID and synonym matches are kept as candidate cross-references.

* two seeds had lost their commas: "5238" "CHEBI:31206" became the string 5238CHEBI:31206 (so CHEBI:31206 was lost) and
  "104727" "813" became the CID 104727813, which does not exist but was written to the list. Fixed in the seeds.
* ids are checked: anything that is not CHEBI:digits, C+digits or digits is reported (CHEMBL5437355 is such a seed:
  the old script silently dropped it) and is not looked up.
* every request has a timeout and is retried with back-off (HTTP 429 / 5xx). A request that still fails is an ERROR in the
  report; a PubChem "not found" (404) is reported as not_found, which is a normal answer.
* the old script wrote the list even when most requests had failed, so a bad network day gave a smaller list
  without a message. Now:  any request error -> nothing is replaced, the result goes to ``cofactors_list.txt.partial``, exit 3
  (--allow-partial overrides);  a list that would drop ids that are in the current file -> same, exit 3 (--allow-shrink overrides).
* the current list is copied once to cofactors_list.pre_rebuild.txt before it is replaced; files are written atomically.
* new table cofactor_energy_ids.tsv (molecule_id, namespace, group, source, seed_id) keeps the cofactor / energy split that the
  flat list loses. Stage 2-2 uses the table as molecule metadata.
* paths are relative to this file; the helper import and os.getcwd() are gone; --seeds-only works without network.

Run:  python 3-map_cofactor_molecule_2AllIds.py              (network: PubChem)
      python 3-map_cofactor_molecule_2AllIds.py --seeds-only --allow-shrink    (no network; list = seeds only)
The build report counts answers and retains competing identifiers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

SCRIPT_VERSION = "2026-12-24-cofactor-list-v2"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_data"
LIST_FILE = PROCESSED_DIR / "cofactors_list.txt"
CLASS_FILE = PROCESSED_DIR / "cofactor_energy_ids.tsv"
REPORT_FILE = PROCESSED_DIR / "cofactors_list.build_report.json"
BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
REQUEST_TIMEOUT = (10, 30)

# Ids that earlier versions of the list contain by mistake; dropping them is not a "shrink".
KNOWN_BAD_IDS = {"104727813": "CID made by joining the seeds \"104727\" and \"813\" (missing comma)"}

COFACTOR_SEEDS = [
    "CHEBI:29101", "CHEBI:49552", "CHEBI:29035", "CHEBI:29103", "CHEBI:29105", "CHEBI:48775",
    "CHEBI:49807", "CHEBI:26710", "CHEBI:29317", "CHEBI:17996", "CHEBI:32588", "CHEBI:49847",
    "CHEBI:16793", "CHEBI:48828", "CHEBI:49786", "CHEBI:15076", "CHEBI:16382", "CHEBI:16042",
    "CHEBI:37136", "CHEBI:15858", "CHEBI:49544", "CHEBI:29036", "CHEBI:29250", "CHEBI:18420",
    "C00562", "C00211", "CHEBI:16526", "CHEBI:15379", "C00391", "CHEBI:15377",
    "CHEBI:17051", "CHEBI:28741", "CHEBI:6636", "C00046", "CHEBI:29108", "CHEBI:29034",
    "CHEBI:15378", "CHEBI:16541", "CHEBI:16991", "CHEBI:48607", "CHEBI:28938", "CHEBI:16412",
    "CHEBI:28868", "CHEBI:4705", "CHEBI:29033", "CHEBI:17499", "CHEBI:32030", "CHEBI:13193",
    "C01356", "CHEBI:35104", "CHEBI:49553", "CHEBI:31823", "CHEBI:30114", "CHEBI:49976",
    "CHEBI:78067", "CHEBI:35696", "CHEBI:33737", "CHEBI:33738", "CHEBI:15138", "CHEBI:29041",
    "CHEBI:17606", "CHEBI:49464", "CHEBI:27638", "CHEBI:3312", "CHEMBL5437355", "5238",
    "CHEBI:31206", "CHEBI:26833", "CHEBI:30517", "CHEBI:34887", "CHEBI:57287", "CHEBI:29320",
    "CHEBI:39099", "104727", "813", "104730", "28179", "3028194",
    "30165", "312", "105153", "259", "104815", "923",
    "29936", "26623", "105130", "27668", "934", "104729",
    "888", "104810", "32051", "104798", "31193", "271",
    "73212", "87642", "5886", "6083", "6031", "5893",
    "27284", "23964", "27854", "24085", "24479", "24014",
    "24385", "2124", "5235", "4873", "433294", "24012",
    "4311764", "25517", "29109", "5460636", "5232483", "27099",
    "5460626", "107674", "253877", "104755", "962", "28486",
    "104883", "24293", "24480", "5234", "807", "260",
    "5462222", "5362487", "23990", "23931", "23994", "23925",
    "23978", "5462224", "23930", "5360545", "23973", "935",
    "5357696", "5359268", "5352426", "23938", "24822", "5355457",
    "23991", "105159", "62762", "62652", "107649", "24871",
    "24459", "5727", "24458", "171038574", "62683", "5460341",
    "23954", "5359327", "1038", "CHEBI:33629", "24561", "181095",
    "CHEBI:16813", "CHEBI:58280", "CHEBI:61402", "CHEBI:61314", "C00016", "CHEBI:58069",
    "CHEBI:18072", "CHEBI:58307", "CHEBI:58938", "C00070", "CHEBI:18135", "CHEBI:58223",
    "CHEBI:58189", "CHEBI:57834", "CHEBI:57692", "C00040", "CHEBI:456216", "C00007",
    "CHEBI:58053", "C00080", "CHEBI:37563", "C00001", "C00024", "CHEBI:57288",
    "CHEBI:16304", "CHEBI:58103", "CHEBI:60052", "CHEBI:58207", "C01137", "CHEBI:57455",
    "CHEBI:597326",
]

ENERGY_SEEDS = [
    "CHEBI:16761", "CHEBI:16027", "CHEBI:18276", "CHEBI:15422", "CHEBI:30616", "CHEBI:16474",
    "CHEBI:16908", "CHEBI:15846", "CHEBI:18009", "CHEBI:58349", "CHEBI:17659", "CHEBI:57540",
    "CHEBI:17552", "CHEBI:15996", "CHEBI:37565", "CHEBI:57783", "CHEBI:13390", "C00008",
    "C00002", "C00004", "C00005", "C00003", "C00006", "C00044",
    "C00035", "5957", "6022", "439153", "5892", "5885",
    "5884", "135398633", "135398619", "CHEBI:44215", "CHEBI:44409", "CHEBI:78442",
    "962", "977", "CHEBI:33019", "CHEBI:57945", "6030", "CHEBI:456215",
    "CHEBI:46398", "783",
]


_CHEBI_RE = re.compile(r"^CHEBI:\d+$")
_KEGG_RE = re.compile(r"^C\d+$")
_CID_RE = re.compile(r"^\d+$")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify(identifier):
    """'chebi' | 'kegg' | 'cid' | 'unsupported' (anything else, for example CHEMBL ids)."""
    if _CHEBI_RE.match(identifier):
        return "chebi"
    if _KEGG_RE.match(identifier):
        return "kegg"
    if _CID_RE.match(identifier):
        return "cid"
    return "unsupported"


def _url(namespace, identifier):
    if namespace == "chebi":
        return f"{BASE_URL}/substance/sourceid/ChEBI/{quote(identifier, safe='')}/cids/JSON"
    if namespace == "kegg":
        return f"{BASE_URL}/substance/sourceid/KEGG/{identifier}/cids/JSON"
    return f"{BASE_URL}/compound/cid/{identifier}/synonyms/JSON"


def get_compound_info(identifier, session, delay=0.25, sleep=time.sleep):
    """Resolve a seed and record competing identifiers without choosing one."""
    namespace = classify(identifier)
    rec = {"seed": identifier, "namespace": namespace, "chebi": identifier if namespace == "chebi" else None,
           "pubchem": identifier if namespace == "cid" else None, "kegg": identifier if namespace == "kegg" else None,
           "status": "unsupported" if namespace == "unsupported" else "ok", "http": None, "n_synonyms": 0,
           "error": None, "ambiguous": {}}
    if namespace == "unsupported":
        return rec

    def request(url):
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if delay:
            sleep(delay)
        rec["http"] = response.status_code
        if response.status_code == 404:
            rec["status"] = "not_found"
            return None
        if response.status_code != 200:
            rec["status"] = "error"
            rec["error"] = f"HTTP {response.status_code}"
            return None
        return response.json()

    try:
        if namespace != "cid":
            payload = request(_url(namespace, identifier))
            if payload is None:
                return rec
            infos = (payload.get("InformationList") or {}).get("Information", [])
            raw_cids = (payload.get("IdentifierList") or {}).get("CID", [])
            cids = {str(value) for value in raw_cids if str(value).isdigit()}
            for entry in infos:
                values = entry.get("CID", [])
                if isinstance(values, (int, str)):
                    values = [values]
                cids.update(str(value) for value in values if str(value).isdigit())
            if len(cids) != 1:
                rec["status"] = "ambiguous" if cids else "not_found"
                if cids:
                    rec["ambiguous"]["pubchem"] = sorted(cids)
                return rec
            rec["pubchem"] = next(iter(cids))

        payload = request(_url("cid", rec["pubchem"]))
        if payload is None:
            return rec
        infos = (payload.get("InformationList") or {}).get("Information", [])
        synonyms = {s.strip() for entry in infos for s in entry.get("Synonym", []) if isinstance(s, str)}
        rec["n_synonyms"] = len(synonyms)
        candidates = {"chebi": {s for s in synonyms if _CHEBI_RE.fullmatch(s)},
                      "kegg": {s.removeprefix("KEGG:") for s in synonyms if re.fullmatch(r"(?:KEGG:)?C\d{5}", s)}}
        for field, values in candidates.items():
            if len(values) > 1:
                rec["ambiguous"][field] = sorted(values)
                rec["status"] = "ambiguous"
            elif values and rec[field] is None:
                rec[field] = next(iter(values))
    except Exception as exc:  # noqa: BLE001 - network, JSON and parsing problems are all "error" for this seed
        rec["status"] = "error"
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return rec


def make_session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    session = requests.Session()
    retry = Retry(total=4, connect=4, read=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",), respect_retry_after_header=True, raise_on_status=False)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def build_records(seeds_by_group, session, delay=0.25, seeds_only=False, log=print, sleep=time.sleep):
    """seeds_by_group: {group: [seed, ...]}. Returns list of per-seed records (one per group x seed)."""
    records = []
    for group, seeds in seeds_by_group.items():
        for n, seed in enumerate(seeds, 1):
            if seeds_only:
                namespace = classify(seed)
                rec = {"seed": seed, "namespace": namespace, "chebi": seed if namespace == "chebi" else None,
                       "pubchem": seed if namespace == "cid" else None, "kegg": seed if namespace == "kegg" else None,
                       "status": "unsupported" if namespace == "unsupported" else "seed_only", "http": None, "n_synonyms": 0, "error": None}
            else:
                if n % 25 == 1:
                    log(f"  {group}: {n}/{len(seeds)} ...")
                rec = get_compound_info(seed, session, delay=delay, sleep=sleep)
            rec["group"] = group
            records.append(rec)
    return records


def assemble(records):
    """Flat list (first-seen order, no duplicates) and the provenance rows (molecule_id, namespace, group, source, seed_id)."""
    ids = OrderedDict()
    provenance = OrderedDict()
    for rec in records:
        if rec["namespace"] == "unsupported":
            continue
        for kind, source in (("chebi", "chebi"), ("pubchem", "cid"), ("kegg", "kegg")):
            value = rec.get(kind)
            if not value:
                continue
            ids.setdefault(value, None)
            origin = "seed" if value == rec["seed"] else "expanded"
            key = (value, rec["group"])
            if key not in provenance or origin == "seed":
                provenance[key] = {"molecule_id": value, "namespace": source, "group": rec["group"], "source": origin, "seed_id": rec["seed"]}
    return list(ids), list(provenance.values())


def read_list(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def tsv_text(rows):
    header = ["molecule_id", "namespace", "group", "source", "seed_id"]
    return "\n".join(["\t".join(header)] + ["\t".join(str(r[h]) for h in header) for r in rows]) + "\n"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out-list", default=str(LIST_FILE))
    p.add_argument("--out-classes", default=str(CLASS_FILE))
    p.add_argument("--report", default=str(REPORT_FILE))
    p.add_argument("--delay", type=float, default=0.25, help="seconds between requests (PubChem allows 5 per second)")
    p.add_argument("--seeds-only", action="store_true", help="no network: the list holds the seeds only")
    p.add_argument("--allow-partial", action="store_true", help="replace the list even if some requests failed")
    p.add_argument("--allow-shrink", action="store_true", help="replace the list even if it drops ids of the current file")
    return p


def main(argv=None, log=print, session=None, sleep=time.sleep):
    args = build_parser().parse_args(argv)
    seeds = OrderedDict([("cofactor", list(OrderedDict.fromkeys(COFACTOR_SEEDS))), ("energy", list(OrderedDict.fromkeys(ENERGY_SEEDS)))])
    if not args.seeds_only and session is None:
        session = make_session()
    log(f"seeds: {len(seeds['cofactor'])} cofactor, {len(seeds['energy'])} energy" + ("  (no network)" if args.seeds_only else ""))
    records = build_records(seeds, session, delay=args.delay, seeds_only=args.seeds_only, log=log, sleep=sleep)
    new_ids, provenance = assemble(records)
    old_ids = read_list(args.out_list)
    old_unique = list(OrderedDict.fromkeys(old_ids))
    dropped = [i for i in old_unique if i not in set(new_ids) and i not in KNOWN_BAD_IDS]
    added = [i for i in new_ids if i not in set(old_unique)]
    errors = [r for r in records if r["status"] == "error"]
    unsupported = [r["seed"] for r in records if r["status"] == "unsupported"]
    by_branch = {}
    for r in records:
        by_branch.setdefault(r["namespace"], Counter())[r["status"] if r["http"] is None else f"{r['status']}_{r['http']}"] += 1
    report = {"script_version": SCRIPT_VERSION, "finished_utc": utc_now(), "seeds_only": args.seeds_only,
              "n_cofactor_seeds": len(seeds["cofactor"]), "n_energy_seeds": len(seeds["energy"]), "n_ids_in_new_list": len(new_ids),
              "n_ids_in_current_list": len(old_unique), "answers_by_kind_of_seed": {k: dict(v) for k, v in by_branch.items()},
              "unsupported_seeds": unsupported, "error_seeds": [{"seed": r["seed"], "group": r["group"], "error": r["error"]} for r in errors],
              "not_found_seeds": [r["seed"] for r in records if r["status"] == "not_found"],
              "ids_in_current_list_but_not_in_new": dropped, "known_bad_ids_removed": sorted(set(old_unique) & set(KNOWN_BAD_IDS)),
              "ids_new": added, "records": records}
    problems = []
    if errors and not args.allow_partial:
        problems.append(f"{len(errors)} seeds had request errors (first: {errors[0]['seed']}: {errors[0]['error']}); rerun later or use --allow-partial")
    if dropped and not args.allow_shrink:
        problems.append(f"the new list would drop {len(dropped)} ids of the current file (first: {dropped[:5]}); use --allow-shrink if intended")
    list_text = "".join(f"{i}\n" for i in new_ids)
    if problems:
        _atomic_text(str(args.out_list) + ".partial", list_text)
        _atomic_text(str(args.out_classes) + ".partial", tsv_text(provenance))
        _atomic_text(args.report, json.dumps(report, indent=1, sort_keys=True))
        for msg in problems:
            log("NOT REPLACED: " + msg)
        log(f"the result was written to {args.out_list}.partial; the current list is unchanged; see {args.report}")
        return 3
    out_list = Path(args.out_list)
    if out_list.is_file():
        backup = out_list.with_name(out_list.stem + ".pre_rebuild" + out_list.suffix)
        if not backup.exists():
            shutil.copy2(out_list, backup)
            log(f"kept the previous list as {backup.name}")
    _atomic_text(args.out_list, list_text)
    _atomic_text(args.out_classes, tsv_text(provenance))
    _atomic_text(args.report, json.dumps(report, indent=1, sort_keys=True))
    log(f"wrote {len(new_ids)} ids to {args.out_list} ({len(added)} new, {len(dropped)} dropped, {len(unsupported)} unsupported seeds, "
        f"{len(errors)} request errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
