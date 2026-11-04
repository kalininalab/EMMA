import inspect
import pandas as pd
import requests
import warnings
from pathlib import Path

from requests.exceptions import RequestException
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

PROJECT_DIR = Path(__file__).resolve().parents[1]

warnings.filterwarnings("ignore")

CHEMBL_ASSAY_SET_URL = "https://www.ebi.ac.uk/chembl/api/data/assay/set"
ASSAY_FIELDS = (
    "assay_chembl_id",
    "target_chembl_id",
    "relationship_type",
    "confidence_score",
    "src_id",
)
ASSAY_BATCH_SIZE = 100

session = requests.Session()
session.headers.update({
    "Accept": "application/json",
    "User-Agent": "EMMA ChEMBL assay metadata mapper",
})


class ChEMBLResponseError(RuntimeError):
    pass

def clean_chembl_id(chembl_id):
    if pd.isna(chembl_id):
        return None

    chembl_id = str(chembl_id).strip()
    if not chembl_id.startswith("CHEMBL") or not chembl_id[6:].isdigit():
        return None

    return chembl_id


def chunks(values, chunk_size):
    for index in range(0, len(values), chunk_size):
        yield values[index:index + chunk_size]


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=60),
    retry=retry_if_exception_type((RequestException, ChEMBLResponseError)),
    reraise=True,
)
def fetch_assay_batch(assay_ids):
    url = f"{CHEMBL_ASSAY_SET_URL}/{';'.join(assay_ids)}.json"
    response = session.get(
        url,
        params={"only": ",".join(ASSAY_FIELDS)},
        timeout=30,
    )
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "json" not in content_type.lower():
        snippet = " ".join(response.text[:300].split())
        raise ChEMBLResponseError(
            f"Expected JSON from ChEMBL, got {content_type or 'unknown content type'}: {snippet}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        snippet = " ".join(response.text[:300].split())
        raise ChEMBLResponseError(f"Could not parse ChEMBL JSON response: {snippet}") from exc

    assays = payload.get("assays")
    if not isinstance(assays, list):
        raise ChEMBLResponseError(f"Unexpected ChEMBL assay response keys: {sorted(payload.keys())}")

    return assays


def map_activity_to_assay(chembl, batch_size=ASSAY_BATCH_SIZE):
    data = chembl.copy()
    assay_data = {
        'relationship_type': {},
        'confidence_score': {},
        'src_id': {}
    }

    data["target_chembl_id"] = data["target_chembl_id"].map(clean_chembl_id)
    data["assay_chembl_id"] = data["assay_chembl_id"].map(clean_chembl_id)
    assay_pairs = (
        data[["target_chembl_id", "assay_chembl_id"]]
        .dropna()
        .drop_duplicates()
    )
    expected_pairs = set(map(tuple, assay_pairs.to_numpy()))
    assay_ids = sorted(assay_pairs["assay_chembl_id"].unique())
    assay_id_batches = list(chunks(assay_ids, batch_size))
    total_batches = len(assay_id_batches)
    failed_batches = 0

    for batch_number, assay_id_batch in enumerate(assay_id_batches, start=1):
        try:
            assays = fetch_assay_batch(assay_id_batch)
        except (RequestException, ChEMBLResponseError) as exc:
            failed_batches += 1
            print(f"Failed to fetch assay batch {batch_number}/{total_batches}: {exc}")
            continue

        matched_assays = 0
        for assay in assays:
            target_id = clean_chembl_id(assay.get("target_chembl_id"))
            assay_id = clean_chembl_id(assay.get("assay_chembl_id"))
            key = (target_id, assay_id)
            if key not in expected_pairs:
                continue

            assay_data['relationship_type'][key] = assay.get('relationship_type')
            assay_data['confidence_score'][key] = assay.get('confidence_score')
            assay_data['src_id'][key] = assay.get('src_id')
            matched_assays += 1

        print(
            f"Fetched assay batch {batch_number}/{total_batches}: "
            f"{matched_assays} matched assays. Remaining batches: {total_batches - batch_number}"
        )

    if failed_batches:
        print(f"Warning: {failed_batches} assay batches failed after retries.")

    assay_index = data.set_index(['target_chembl_id', 'assay_chembl_id']).index
    data['relationship_type'] = assay_index.map(assay_data['relationship_type']).values
    data['confidence_score'] = assay_index.map(assay_data['confidence_score']).values
    data['src_id'] = assay_index.map(assay_data['src_id']).values
    return data


def main():
    chembl_dir = PROJECT_DIR / "data" / "processed_data" / "chembl"
    input_path = chembl_dir / "6-2-chembl_binding_activities.pkl"
    output_path = chembl_dir / "6-3-chembl_binding_activities.pkl"

    chembl_binding_activities = pd.read_pickle(input_path)

    chembl_binding_activities.dropna(subset=["standard_value", "activity_comment"], how='all', inplace=True)
    chembl_binding_activities = map_activity_to_assay(chembl_binding_activities)

    chembl_binding_activities = chembl_binding_activities[
        (chembl_binding_activities['relationship_type'] == 'D') &
        (chembl_binding_activities['confidence_score'] == 9)
        ].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    chembl_binding_activities.to_pickle(output_path)


if __name__ == "__main__":
    main()
