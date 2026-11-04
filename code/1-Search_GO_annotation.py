import gzip
import os
import time
import warnings
from datetime import datetime
from glob import glob
from os.path import join

import pandas as pd
from Bio.UniProt.GOA import _gpa11iterator

warnings.filterwarnings("ignore")
#  https://www.ebi.ac.uk/GOA/news
# goa_uniprot_all.gpa.gz	2026-07-16 14:12	6.9G
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = join(CURRENT_DIR, "..", "data", "raw_data")
GOA_FILE = join(RAW_DATA_PATH, "goa_uniprot_all.gpa.gz")
GAF_MAPPING_FILE = join(RAW_DATA_PATH, "gaf-eco-mapping-derived.txt")
OUTPUT_DIR = join(RAW_DATA_PATH, "GOA_data", "experimental")
FINAL_OUTPUT_FILE = join(RAW_DATA_PATH, "GOA_data", "experimental_df_GO_UID.pkl")
ROWS_PER_PART = 1_000_000
LOG_EVERY = 1_000_000

EXP_EVIDENCE = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}
OUTPUT_COLUMNS = ["Uniprot ID", "GO Term", "ECO_Evidence_code", "evidence"]


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_eco_to_gaf_mapping(mapping_file):
    eco_to_gaf = pd.read_csv(
        mapping_file,
        sep="\t",
        header=None,
        names=["ECO", "Evidence", "Default"],
        skiprows=29,
    )
    return dict(zip(eco_to_gaf["ECO"], eco_to_gaf["Evidence"]))


def write_part(rows, part_index, output_dir):
    if not rows:
        return None
    output_file = join(output_dir, f"experimental_df_GO_UID_part_{part_index}.pkl")
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_pickle(output_file)
    print(f"{timestamp()} | Saved {len(rows):,} experimental annotations to {output_file}", flush=True)
    return output_file


def clear_existing_part_files(output_dir):
    part_files = glob(join(output_dir, "experimental_df_GO_UID_part_*.pkl"))
    for part_file in part_files:
        os.remove(part_file)
    if part_files:
        print(f"{timestamp()} | Removed {len(part_files):,} old part files from {output_dir}", flush=True)


def stream_experimental_goa(goa_file, eco_to_gaf, output_dir, rows_per_part, log_every):
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    part_index = 0
    processed_annotations = 0
    kept_annotations = 0

    with gzip.open(goa_file, "rt") as fp:
        for annotation in _gpa11iterator(fp):
            processed_annotations += 1

            eco_code = annotation.get("ECO_Evidence_code", "")
            evidence = eco_to_gaf.get(eco_code, "")
            if evidence in EXP_EVIDENCE:
                rows.append(
                    {
                        "Uniprot ID": annotation.get("DB_Object_ID", ""),
                        "GO Term": annotation.get("GO_ID", ""),
                        "ECO_Evidence_code": eco_code,
                        "evidence": "exp",
                    }
                )
                kept_annotations += 1

            if len(rows) >= rows_per_part:
                write_part(rows, part_index, output_dir)
                rows = []
                part_index += 1

            if processed_annotations % log_every == 0:
                print(
                    f"{timestamp()} | Processed {processed_annotations:,} annotations; "
                    f"kept {kept_annotations:,} experimental annotations.",
                    flush=True,
                )

    write_part(rows, part_index, output_dir)
    print(
        f"{timestamp()} | Finished stream. Processed {processed_annotations:,}; "
        f"kept {kept_annotations:,}.",
        flush=True,
    )


def merge_part_files(output_dir, final_output_file):
    part_files = sorted(
        glob(join(output_dir, "experimental_df_GO_UID_part_*.pkl")),
        key=lambda path: int(os.path.basename(path).rsplit("_", 1)[1].split(".")[0]),
    )
    if not part_files:
        raise FileNotFoundError(f"No part files found in {output_dir}")

    frames = [pd.read_pickle(part_file) for part_file in part_files]
    df_go_uid = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(final_output_file), exist_ok=True)
    df_go_uid.to_pickle(final_output_file)
    print(f"{timestamp()} | Merged {len(part_files):,} part files into {final_output_file}", flush=True)
    print(f"{timestamp()} | Final rows: {len(df_go_uid):,}", flush=True)


def main():
    start_time = time.time()

    if not os.path.exists(GOA_FILE):
        raise FileNotFoundError(f"GOA file not found: {GOA_FILE}")
    if not os.path.exists(GAF_MAPPING_FILE):
        raise FileNotFoundError(f"GAF/ECO mapping file not found: {GAF_MAPPING_FILE}")

    print(f"{timestamp()} | Loading ECO to GAF evidence mapping...", flush=True)
    eco_to_gaf = load_eco_to_gaf_mapping(GAF_MAPPING_FILE)

    print(f"{timestamp()} | Starting GOA stream processing...", flush=True)
    clear_existing_part_files(OUTPUT_DIR)
    stream_experimental_goa(
        goa_file=GOA_FILE,
        eco_to_gaf=eco_to_gaf,
        output_dir=OUTPUT_DIR,
        rows_per_part=ROWS_PER_PART,
        log_every=LOG_EVERY,
    )

    print(f"{timestamp()} | Merging part files...", flush=True)
    merge_part_files(
        output_dir=OUTPUT_DIR,
        final_output_file=FINAL_OUTPUT_FILE,
    )

    print(f"{timestamp()} | Done. Total time: {time.time() - start_time:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
