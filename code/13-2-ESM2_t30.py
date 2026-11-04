# 13-1-MoLFormer-XL_2.py
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import sys
import argparse
import os
from os.path import join
from importlib.metadata import version

pkgs = ["numpy",
        "torch",
        "transformers" # For OpenAI's pretrained weights
       ]
for p in pkgs:
    print(f"{p} version: {version(p)}")

def main(args):
    input_path = args.input_path
    output_path = args.output_path
    SMILES_BERT = "ibm-research/MoLFormer-XL-both-10pct"
    MAX_LENGTH = 202
    BATCH_SIZE = 3000

    # Load tokenizer and model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(SMILES_BERT, trust_remote_code=True)
    model = AutoModel.from_pretrained(SMILES_BERT, trust_remote_code=True).to(device)
    print(f"Model max position embeddings: {model.config.max_position_embeddings}")

    # Load input data
    data = pd.read_pickle(input_path)
    unique_data = data.drop_duplicates(subset=["molecule_ID"])

    batch_num = 1
    total_batches = int(np.ceil(len(unique_data) / BATCH_SIZE))

    for part, smiles_batch in enumerate(np.array_split(unique_data[["molecule_ID", "SMILES"]], total_batches)):
        smiles_reprs = {}

        # After creating the batch, move all tokens to device
        for _, row in smiles_batch.iterrows():
            smiles = row["SMILES"]

            tokens = tokenizer(
                smiles,
                max_length = MAX_LENGTH,
                padding = False,
                truncation = True,
                return_tensors = "pt"
            )

            # Move to device and run model
            with torch.no_grad():
                outputs = model(**{k: v.to(device) for k, v in tokens.items()})

            token_embeddings = outputs.last_hidden_state.squeeze(0).cpu()

            smiles_reprs[row["molecule_ID"]] = token_embeddings

        # Save batch embeddings as a .pt file
        os.makedirs(output_path, exist_ok=True)
        output_file = join(output_path, f"SMILES_repr_{part}.pt")
        torch.save(smiles_reprs, output_file)

        print(f"{batch_num} batches out of {total_batches} processed")
        batch_num += 1

    print("**Finished without error**")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SMILES embeddings using MoLFormer-XL.")
    parser.add_argument("--input-path", type=str, required=True, help="Path to the input data (pickle file).")
    parser.add_argument("--output-path", type=str, required=True, help="Directory where the embeddings will be saved.")
    args = parser.parse_args()
    main(args)