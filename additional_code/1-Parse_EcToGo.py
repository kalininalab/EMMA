#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Turns data/raw_data/ec2go.txt (download: https://www.ebi.ac.uk/GOA/EC2GO) into data/raw_data/ec2go.csv with the columns
EC_ID and GO_term. The parsing is the old one (first ``GO:<digits>`` on a line; EC number = the text between the first ``:`` and
the ``>``); what changed:
* paths are relative to this file, not to the folder the script is started from (the old script wrote its output to the wrong
  place, or failed, when it was run from anywhere but additional_code/);
* lines that contain a GO id but no ``EC:...>`` part are counted and skipped instead of stopping the script;
* an empty result is an error (exit 2) and the output is written atomically.
Output on the current ec2go.txt is byte-identical to the old ec2go.csv (4,830 rows).

Run:  python 1-Parse_EcToGo.py [--input PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw_data"
_GO_RE = re.compile(r"GO:\d+")


def parse_ec2go(lines):
    """Returns (DataFrame with EC_ID, GO_term, number of skipped malformed lines)."""
    rows, skipped = [], 0
    for line in lines:
        match = _GO_RE.search(line)
        if not match:
            continue
        head = line.split(">")[0]
        if ">" not in line or ":" not in head:
            skipped += 1
            continue
        rows.append({"EC_ID": head.split(":")[1].strip(), "GO_term": match.group()})
    return pd.DataFrame(rows, columns=["EC_ID", "GO_term"]), skipped


def main(argv=None, log=print):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", default=str(RAW_DATA_DIR / "ec2go.txt"))
    p.add_argument("--output", default=str(RAW_DATA_DIR / "ec2go.csv"))
    args = p.parse_args(argv)
    if not Path(args.input).is_file():
        log(f"ERROR: input not found: {args.input} (download it from https://www.ebi.ac.uk/GOA/EC2GO)")
        return 2
    with open(args.input, "r", encoding="utf-8") as fh:
        df, skipped = parse_ec2go(fh)
    if df.empty:
        log("ERROR: no EC -> GO lines found; the output was not written")
        return 2
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=out.name + ".", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    log(f"{len(df):,} EC -> GO rows written to {out}" + (f" ({skipped} malformed lines skipped)" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
