# 13-1-MoLFormer-XL.py
#
# Writes two representations per batch, from a single forward pass:
#   SMILES_repr_{part}.pt    token-level, dict[molecule_ID] -> torch.Tensor (L, 768)
#                            consumed by 16-1-Training_Emma.py (the transformer needs
#                            a token axis to attend over)
#   SMILES_pooled_{part}.pt  mean-pooled, dict[molecule_ID] -> np.ndarray (768,)
#                            consumed by 16-2-RandomForest.py, which needs 1-D features
#
# Pooling is a mean over the token axis, so the second output costs nothing extra.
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
        smiles_pooled = {}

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
            # 1-D mean over the token axis, for the Random Forest baseline.
            smiles_pooled[row["molecule_ID"]] = token_embeddings.mean(dim=0).numpy().astype(np.float32)

        # Save batch embeddings as .pt files
        os.makedirs(output_path, exist_ok=True)
        output_file = join(output_path, f"SMILES_repr_{part}.pt")
        torch.save(smiles_reprs, output_file)
        pooled_file = join(output_path, f"SMILES_pooled_{part}.pt")
        torch.save(smiles_pooled, pooled_file)

        print(f"{batch_num} batches out of {total_batches} processed")
        batch_num += 1

    print("**Finished without error**")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate SMILES embeddings using MoLFormer-XL.")
    parser.add_argument("--input-path", type=str, required=True, help="Path to the input data (pickle file).")
    parser.add_argument("--output-path", type=str, required=True, help="Directory where the embeddings will be saved.")
    args = parser.parse_args()
    main(args)