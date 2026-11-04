from collections import defaultdict
import pandas as pd
from chembl_webresource_client.new_client import new_client
import os
import warnings
from os.path import join
from requests.exceptions import RequestException


CURRENT_DIR = os.getcwd()
warnings.filterwarnings("ignore")

target_client = new_client.target
chembl_binding_activities = pd.read_pickle(
    join(CURRENT_DIR, "..", "data", "processed_data", "chembl", "6-1-chembl_binding_activities.pkl"))


def clean_target_id(target_id):
    if pd.isna(target_id):
        return None

    target_id = str(target_id).strip()
    if not target_id or not target_id.startswith("CHEMBL") or not target_id[6:].isdigit():
        return None

    return target_id


def clean_target_ids(target_ids):
    valid_target_ids = []
    invalid_target_ids = []
    for target_id in target_ids:
        clean_id = clean_target_id(target_id)
        if clean_id is None:
            invalid_target_ids.append(target_id)
            continue

        valid_target_ids.append(clean_id)

    if invalid_target_ids:
        print(f"Skipping {len(invalid_target_ids)} invalid or missing target ChEMBL IDs.")

    return pd.unique(valid_target_ids)


chembl_binding_activities["target_chembl_id"] = chembl_binding_activities["target_chembl_id"].map(clean_target_id)
unique_target_ids = clean_target_ids(chembl_binding_activities["target_chembl_id"].unique())


def map_target_ids_to_uniprot_and_go_ids(unique_target_ids):
    uniprot_id_map = defaultdict(list)
    total_target_ids = len(unique_target_ids)
    for i, target_id in enumerate(unique_target_ids, start=1):
        remaining_target_ids = total_target_ids - i
        found_mapping = False

        try:
            target = target_client.get(target_id)
        except RequestException as e:
            print(f"Skipping target ChEMBL ID {target_id}: ChEMBL request failed: {e}")
            print(f"Remaining target ids: {remaining_target_ids}")
            continue

        for component in (target or {}).get('target_components') or []:
            ec_numbers = [
                component_syn.get('component_synonym')
                for component_syn in component.get('target_component_synonyms') or []
                if component_syn.get('syn_type') == 'EC_NUMBER'
            ]

            if not ec_numbers:
                continue

            for ec_number in ec_numbers:
                for xref in component.get('target_component_xrefs') or []:
                    if xref.get('xref_src_db') == 'GoFunction':
                        uniprot_id_map[target_id].append(
                            (component.get('accession'), ec_number, xref.get('xref_id'),
                             component.get('component_description'), xref.get('xref_name')))
                        found_mapping = True
                        print(
                            f"Target Chembl ID: {target_id} mapped to Uniprot ID: {component.get('accession')} and GO_ID: {xref.get('xref_id')}")

        if not found_mapping:
            print(f"No EC/GO mapping found for target ChEMBL ID: {target_id}")
        print(f"Remaining target ids: {remaining_target_ids}")

    columns = ['target_chembl_id', 'Uniprot_ID', 'EC_ID', 'GO_ID', 'component_description', 'GO_name']
    uniprot_ec_data = []
    for key, value in uniprot_id_map.items():
        for item in value:
            uniprot_ec_data.append({'target_chembl_id': key, 'Uniprot_ID': item[0], 'EC_ID': item[1], "GO_ID": item[2],
                                    "component_description": item[3], "GO_name": item[4]})
    uniprot_go_df = pd.DataFrame(uniprot_ec_data, columns=columns)
    return uniprot_go_df


uniprot_go = map_target_ids_to_uniprot_and_go_ids(unique_target_ids)
uniprot_go.to_pickle(join(CURRENT_DIR, "..", "data", "processed_data", "chembl", "Chembl_target2uniprot.pkl"))


uniprot_go = pd.read_pickle(join(CURRENT_DIR, "..", "data", "processed_data", "chembl", "Chembl_target2uniprot.pkl"))

uniprot_id_map = dict(zip(uniprot_go['target_chembl_id'], uniprot_go['Uniprot_ID']))
chembl_binding_activities['Uniprot_ID'] = chembl_binding_activities['target_chembl_id'].map(uniprot_id_map)
ec_id_map = dict(zip(uniprot_go['target_chembl_id'], uniprot_go['EC_ID']))
chembl_binding_activities['EC_ID'] = chembl_binding_activities['target_chembl_id'].map(ec_id_map)
chembl_binding_activities.dropna(subset=['Uniprot_ID'], inplace=True)
chembl_binding_activities.reset_index(drop=True, inplace=True)
chembl_binding_activities.to_pickle(
    join(CURRENT_DIR, "..", "data", "processed_data", "chembl", "6-2-chembl_binding_activities.pkl"))
