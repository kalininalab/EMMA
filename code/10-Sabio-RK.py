import re
import sys
from pathlib import Path
import time

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SABIO_DIR = PROJECT_ROOT / "data" / "processed_data" / "sabio"
SABIO_RESULTS_PATH = SABIO_DIR / "10-sabio_rk_results.tsv"

sys.path.append(str(PROJECT_ROOT))
from utilities.helper_functions import *

print(SCRIPT_DIR)

UNIPROT_ACCESSION_PATTERN = re.compile(
    r"(?<![A-Z0-9])(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|"
    r"[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?![A-Z0-9])"
)
STOICHIOMETRY_WRAPPED_ID_PATTERN = re.compile(r"\(([^()\s]+)\)\*\d(?!\d)")


def unique_preserving_order(values):
    seen = set()
    ordered = []

    for value in values:
        if value in (None, "", "-"):
            continue
        if value not in seen:
            seen.add(value)
            ordered.append(value)

    return ordered


def parse_species_name(species_key):
    if not species_key:
        return None

    parts = [part.strip() for part in str(species_key).split("|")]

    if len(parts) >= 2:
        return parts[1]

    return str(species_key).strip() or None


def join_compounds_by_role(species_list, role):
    compounds = []

    for species in species_list:
        if species.get("role") != role:
            continue

        compound_name = (
            species.get("compound", {})
            .get("name")
        )

        if compound_name:
            compounds.append(compound_name)

    return ";".join(unique_preserving_order(compounds)) or None


def extract_external_link_values(external_links, section, key):
    items = external_links.get(section, [])
    values = [
        item.get("value")
        for item in items
        if item.get("key") == key and item.get("value")
    ]
    return unique_preserving_order(values)


def extract_uniprot_accessions(raw_value):
    if raw_value in (None, "", "-"):
        return []

    raw_value = str(raw_value).strip()
    if not raw_value:
        return []

    wrapped_ids = [
        match.strip()
        for match in STOICHIOMETRY_WRAPPED_ID_PATTERN.findall(raw_value)
        if match.strip()
    ]
    strict_ids = UNIPROT_ACCESSION_PATTERN.findall(raw_value)

    return unique_preserving_order(wrapped_ids + strict_ids)


def extract_uniprot_ids(entry):
    protein_ids = []
    for protein in entry.get("enzyme_description", {}).get("proteins", []):
        protein_ids.extend(extract_uniprot_accessions(protein.get("uniprot_id")))

    external_ids = extract_external_link_values(
        entry.get("external_links", {}),
        "kinlaw_entry",
        "UniProtKB_AC",
    )
    normalized_external_ids = []
    for external_id in external_ids:
        normalized_external_ids.extend(extract_uniprot_accessions(external_id))

    uniprot_ids = unique_preserving_order(protein_ids + normalized_external_ids)
    return uniprot_ids or [None]


def flatten_sabio_entry(entry):
    species_list = entry.get("reaction", {}).get("species", [])
    external_links = entry.get("external_links", {})
    parameters = entry.get("kineticlaw", {}).get("parameter", [])
    uniprot_ids = extract_uniprot_ids(entry)

    organism = entry.get("general", {}).get("organism", {}).get("name")
    ec_number = entry.get("enzyme_description", {}).get("ec_number")
    enzyme_name = entry.get("enzyme_description", {}).get("enzyme_name")
    wildtype = entry.get("enzyme_description", {}).get("wildtype")
    mutant_spec = entry.get("enzyme_description", {}).get("mutant_spec")
    enzyme_type = mutant_spec or wildtype
    pubmed_id = entry.get("publication", {}).get("pubmed_id")
    kegg_reaction_ids = extract_external_link_values(
        external_links,
        "reaction",
        "KeggReactionID",
    )
    pubchem_ids = extract_external_link_values(
        external_links,
        "compound",
        "PubChemCID",
    )
    substrates = join_compounds_by_role(species_list, "Substrate")
    inhibitors = join_compounds_by_role(species_list, "Inhibitor")

    if not parameters:
        parameters = [None]

    rows = []

    for uniprot_id in uniprot_ids:
        for parameter in parameters:
            parameter_type = None
            parameter_name = None
            associated_species = None
            start_value = None
            end_value = None
            standard_deviation = None
            unit_name = None

            if parameter:
                parameter_name = parameter.get("name")
                parameter_type = (
                    parameter.get("parameter_type", {})
                    .get("name")
                )
                associated_species = parse_species_name(
                    parameter.get("species", {})
                    .get("species_key")
                )
                start_value = parameter.get("n_start_value")
                end_value = parameter.get("n_end_value")
                standard_deviation = parameter.get("n_standard_deviation")
                unit_name = (
                    parameter.get("unit", {})
                    .get("n_name")
                    or parameter.get("unit", {})
                    .get("name")
                )

            rows.append(
                {
                    "EntryID": entry.get("id"),
                    "Organism": organism,
                    "UniprotID": uniprot_id,
                    "ECNumber": ec_number,
                    "parameter.name": parameter_name,
                    "parameter.type": parameter_type,
                    "parameter.associatedSpecies": associated_species,
                    "parameter.startValue": start_value,
                    "parameter.endValue": end_value,
                    "parameter.standardDeviation": standard_deviation,
                    "parameter.unit": unit_name,
                    "EnzymeType": enzyme_type,
                    "Enzymename": enzyme_name,
                    "KeggReactionID": ";".join(kegg_reaction_ids) or None,
                    "PubMedID": pubmed_id,
                    "Substrate": substrates,
                    "Inhibitor": inhibitors,
                    "PubChemID": ";".join(pubchem_ids) or None,
                }
            )

    return rows


def download_sabio_data():
    search_url = "https://sabiork.h-its.org/export-api/sabio/kinlaw-entry/json"
    query = {"q": "*:*", "page": 1, "pageSize": 1000}
    session = build_retry_session(total_retries=5, backoff_factor=1)
    all_rows = []

    while True:
        response = session.get(
            search_url,
            params=query,
            headers={"Accept": "application/json", "User-Agent": "EMMA/1.0"},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()

        entries = payload.get("data", [])
        meta = payload.get("meta", {})
        total_pages = meta.get("total_pages", 1)
        total_count = meta.get("total_count", 0)

        print(
            f"Fetched SABIO page {query['page']} of {total_pages} "
            f"({len(entries)} entries)"
        )

        for entry in entries:
            all_rows.extend(flatten_sabio_entry(entry))

        if query["page"] >= total_pages:
            break

        query["page"] += 1
        time.sleep(1.1)

    df = pd.DataFrame(all_rows)
    df = df.dropna(subset=["UniprotID"])
    SABIO_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SABIO_RESULTS_PATH, sep="\t", index=False, encoding="utf-8")
    print(f"Results saved to {SABIO_RESULTS_PATH}")
    print(f"Original entries: {total_count}, Rows with UniprotID: {len(df)}")


def get_sabio_data():
    download_sabio_data()


get_sabio_data()

sabio_data = pd.read_csv(SABIO_RESULTS_PATH, sep='\t')


def extract_substrate(df):
    # only keep data points with Km values (that ar nonzero):
    data = df.copy()
    data = data.loc[data["UniprotID"] != ""]
    data = data.loc[~pd.isnull(data["UniprotID"])]
    sub_km = data.loc[data["parameter.type"].isin(["Km"])]
    sub_km = sub_km.loc[sub_km["parameter.startValue"] != 0]
    sub_km = sub_km.loc[sub_km["parameter.unit"] == "M"]
    sub_km["parameter.startValue"] = (sub_km["parameter.startValue"].astype(float) * 1e9)
    substrate = data.copy()
    substrate["Substrate"] = substrate["Substrate"].str.split(";")
    substrate_2 = substrate.explode("Substrate")
    enz_sub_km = pd.DataFrame(data={"Uni_SwissProt": sub_km["UniprotID"], "EC_ID": sub_km["ECNumber"],
                                    "standard_type": sub_km["parameter.type"],
                                    "standard_value": sub_km["parameter.startValue"],
                                    "Substrate": sub_km["parameter.associatedSpecies"]})

    enz_sub = pd.DataFrame(data={"Uni_SwissProt": substrate_2["UniprotID"], "EC_ID": substrate_2["ECNumber"],
                                 "standard_type": None,
                                 "standard_value": None,
                                 "Substrate": substrate_2["Substrate"]})

    final_data = pd.concat([enz_sub, enz_sub_km])
    final_data = final_data.groupby(['Uni_SwissProt', 'Substrate'], as_index=False).apply(
        lambda x: x[x['standard_value'].notna()].head(1) if x['standard_value'].notna().any() else x.head(
            1)).reset_index(drop=True)

    final_data.reset_index(drop=True, inplace=True)

    return final_data


def extract_inhibitors(df):
    data = df.copy()
    data = data.loc[data["UniprotID"] != ""]
    data = data.loc[~pd.isnull(data["UniprotID"])]
    inh_kic = data.loc[data["parameter.type"].isin(["Ki", 'IC50', "Kis", "Kii"])]
    inh_kic = inh_kic.loc[inh_kic["parameter.startValue"] != 0]
    inh_kic = inh_kic.loc[inh_kic["parameter.unit"] == "M"]
    inh_kic["parameter.startValue"] = inh_kic["parameter.startValue"] * 1e9
    inh = data.copy()
    inh["Inhibitor"] = inh["Inhibitor"].str.split(";")
    inh_2 = inh.explode("Inhibitor")
    inh_2.dropna(subset=["Inhibitor"], inplace=True)
    enz_inh_kiic = pd.DataFrame(data={"Uni_SwissProt": inh_kic["UniprotID"], "EC_ID": inh_kic["ECNumber"],
                                      "standard_type": inh_kic["parameter.type"],
                                      "standard_value": inh_kic["parameter.startValue"],
                                      "Inhibitor": inh_kic["parameter.associatedSpecies"]})

    enz_inh = pd.DataFrame(data={"Uni_SwissProt": inh_2["UniprotID"], "EC_ID": inh_2["ECNumber"],
                                 "standard_type": None,
                                 "standard_value": None,
                                 "Inhibitor": inh_2["Inhibitor"]})
    enz_inh.reset_index(drop=True, inplace=True)

    final_data = pd.concat([enz_inh, enz_inh_kiic])
    final_data = final_data.groupby(['Uni_SwissProt', 'Inhibitor'], as_index=False).apply(
        lambda x: x[x['standard_value'].notna()].head(1) if x['standard_value'].notna().any() else x.head(
            1)).reset_index(drop=True)

    return final_data


substrate_df = extract_substrate(sabio_data)
inhibitors_df = extract_inhibitors(sabio_data)
final_sabio=pd.concat([substrate_df, inhibitors_df])
print(data_report(final_sabio))
#######################################
# Pubchem
#######################################
mol_unique = list(set(substrate_df['Substrate'].unique().tolist() + inhibitors_df['Inhibitor'].unique().tolist()))
cid_to_name_dict = get_pubchem_ids(mol_unique)

substrate_df['molecule_ID'] = substrate_df['Substrate'].map(cid_to_name_dict)
inhibitors_df['molecule_ID'] = inhibitors_df['Inhibitor'].map(cid_to_name_dict)

substrate_df["Substrate"] = [name.lower() for name in substrate_df["Substrate"]]
inhibitors_df["Inhibitor"] = [name.lower() for name in inhibitors_df["Inhibitor"]]
mol2ids = pd.read_pickle(
    PROJECT_ROOT / "data" / "raw_data" / "molecule_name_to_ids" / "mol2ids.pkl")
mol2ids_dict = dict(zip(mol2ids['molecule_name'], mol2ids['molecule_ID']))
substrate_df['molecule_ID'].fillna(substrate_df['Substrate'].map(mol2ids_dict), inplace=True)
inhibitors_df['molecule_ID'].fillna(inhibitors_df['Inhibitor'].map(mol2ids_dict), inplace=True)
##################################
# Remove small molecules
##################################
# check additional_code folder to see how cofactors_list.txt has been created
with open(PROJECT_ROOT / "data" / "processed_data" / "cofactors_list.txt", "r") as f:
    remove_cofactor_energy_ids = [line.strip() for line in f.readlines()]
inhibitors_df["molecule_ID"] = inhibitors_df["molecule_ID"].astype(str)
inhibitors_df = inhibitors_df.loc[~inhibitors_df["molecule_ID"].isin(remove_cofactor_energy_ids)]
inhibitors_df.dropna(subset=['molecule_ID'], inplace=True)
inhibitors_df.reset_index(drop=True, inplace=True)
substrate_df["molecule_ID"] = substrate_df["molecule_ID"].astype(str)
substrate_df = substrate_df.loc[~substrate_df["molecule_ID"].isin(remove_cofactor_energy_ids)]
substrate_df.dropna(subset=['molecule_ID'], inplace=True)
substrate_df.reset_index(drop=True, inplace=True)

#######################################
# Get sequence
#######################################
uniprot_IDs = list(set(substrate_df['Uni_SwissProt'].unique().tolist() + inhibitors_df['Uni_SwissProt'].unique().tolist()))
sequences = get_protein_sequences_with_retry(uniprot_IDs)
sequence_df = pd.DataFrame(list(sequences.items()), columns=['Uniprot_ID', 'Protein_Sequence'])
substrate_df['Protein_Sequence'] = np.nan
inhibitors_df['Protein_Sequence'] = np.nan
for _, row in sequence_df.iterrows():
    uniprot_id = row['Uniprot_ID']
    sequence = row['Protein_Sequence']
    if pd.notna(sequence):
        substrate_df.loc[substrate_df['Uni_SwissProt'] == uniprot_id, 'Protein_Sequence'] = sequence
        inhibitors_df.loc[inhibitors_df['Uni_SwissProt'] == uniprot_id, 'Protein_Sequence'] = sequence

substrate_df.dropna(subset=['Protein_Sequence'], inplace=True)
inhibitors_df.dropna(subset=['Protein_Sequence'], inplace=True)


def clean_molecule_ids(df):
    df['molecule_ID'] = df['molecule_ID'].replace(['', 'nan', 'None', None], np.nan)
    df['molecule_ID'] = df['molecule_ID'].astype(str)
    df['molecule_ID'] = df['molecule_ID'].replace('nan', np.nan)
    df.dropna(subset=['molecule_ID'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# Apply to both dataframes
substrate_df = clean_molecule_ids(substrate_df)
inhibitors_df = clean_molecule_ids(inhibitors_df)

molecule_ids = list(set(substrate_df['molecule_ID'].unique().tolist() + inhibitors_df['molecule_ID'].unique().tolist()))

# Initialize lists for each identifier type
chebi_ids = []
pubchem_ids = []
kegg_ids = []

# Categorize each identifier
for molecule_id in molecule_ids:
    molecule_id = str(molecule_id)
    if re.match(r'^CHEBI:', molecule_id):
        chebi_ids.append(molecule_id)
    elif re.match(r'^\d+$', molecule_id):
        pubchem_ids.append(molecule_id)
    elif re.match(r'^C\d+', molecule_id):
        kegg_ids.append(molecule_id)
##############################
# Map KEGG ID  to SMILES
##############################
dict_kegg2smiles = kegg2smiles(kegg_ids)
substrate_df['SMILES'] = substrate_df['molecule_ID'].map(dict_kegg2smiles)
inhibitors_df['SMILES'] = inhibitors_df['molecule_ID'].map(dict_kegg2smiles)
##############################
# Map ChEBI ID  to SMILES
##############################
dict_chebi2smiles = chebi2smiles(chebi_ids)
substrate_df['SMILES'].fillna(substrate_df['molecule_ID'].map(dict_chebi2smiles), inplace=True)
inhibitors_df['SMILES'].fillna(inhibitors_df['molecule_ID'].map(dict_chebi2smiles), inplace=True)
##############################
# Map PubChem ID  to SMILES
##############################
cid_to_smiles_dict = pubchem2smiles(pubchem_ids)
substrate_df['SMILES'].fillna(substrate_df['molecule_ID'].map(cid_to_smiles_dict), inplace=True)
inhibitors_df['SMILES'].fillna(inhibitors_df['molecule_ID'].map(cid_to_smiles_dict), inplace=True)
substrate_df["Evidence"] = "BAA"
substrate_df["activity_comment"] = None
inhibitors_df["Evidence"] = "BAA"
inhibitors_df["activity_comment"] = None
substrate_df = substrate_df[
    ['Uni_SwissProt', 'molecule_ID', 'Protein_Sequence', 'standard_type', 'standard_value', 'SMILES', "EC_ID",
     "Evidence", "activity_comment"]]
inhibitors_df = inhibitors_df[
    ['Uni_SwissProt', 'molecule_ID', 'Protein_Sequence', 'standard_type', 'standard_value', 'SMILES', "EC_ID",
     "Evidence", "activity_comment"]]
substrate_df.dropna(subset=['SMILES'], inplace=True)
substrate_df.dropna(subset=['standard_value'], inplace=True)
inhibitors_df.dropna(subset=['standard_value'], inplace=True)
substrate_df.reset_index(drop=True, inplace=True)
inhibitors_df.dropna(subset=['SMILES'], inplace=True)
inhibitors_df.reset_index(drop=True, inplace=True)
inhibitors_df.loc[inhibitors_df['standard_type'] == "IC50", 'standard_value'] *= 0.50
substrate_df.to_pickle(SABIO_DIR / "10-sabio_enz_sub.pkl")
inhibitors_df.to_pickle(SABIO_DIR / "10-sabio_enz_inh.pkl")
print(data_report(substrate_df))
print(data_report(inhibitors_df))
