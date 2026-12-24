# 13-2-ESM2_t30.py
#
# Writes two representations per shard, from a single forward pass:
#   Protein_embeddings_V{v}.pt  per-residue, dict[Uni_SwissProt] -> np.ndarray (L, 640)
#                               consumed by 16-1-Training_Emma.py (the transformer needs
#                               a residue axis to attend over)
#   Protein_pooled_V{v}.pt      mean-pooled, dict[Uni_SwissProt] -> np.ndarray (640,)
#                               consumed by 16-2-RandomForest.py, which needs 1-D features
#
# Pooling is a mean over the residue axis of an already-computed representation,
# so the second output costs no extra GPU time.
#
# Shards are written straight from the forward pass. The previous version saved one
# .pt per protein into a temp/ directory and re-read all ~20k of them in a second
# pass; that doubled peak disk (temp/ was only deleted at the very end) and made the
# run stall on I/O while re-reading them. Nothing is written twice now.
import os
import numpy as np
import torch
import argparse
import pandas as pd
from os.path import join
from esm import Alphabet, FastaBatchedDataset, ProteinBertModel, pretrained
from Bio import SeqIO
import sys
import gc

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

CURRENT_DIR = os.getcwd()
REPR_LAYER = 30
MAX_LEN = 1022          # ESM2 position limit; sequences are truncated to this in the fasta


def main(args):
    input_path = args.input_path
    output_path = args.output_path
    shard_size = args.shard_size
    want_full = args.write in ("both", "full")
    want_pooled = args.write in ("both", "pooled")
    store_dtype = np.float16 if args.dtype == "float16" else np.float32

    data = pd.read_pickle(input_path)
    data_df = data.drop_duplicates(subset=["Uni_SwissProt"])
    os.makedirs(output_path, exist_ok=True)
    fasta_file = join(output_path, "all_sequences.fasta")

    with open(fasta_file, "w") as seq_file:
        for _, row in data_df.iterrows():
            uni_id, seq = row['Uni_SwissProt'], row['Protein_Sequence']
            seq_file.write(f">{uni_id}\n{seq[:MAX_LEN]}\n")
    n_prot = len(data_df)
    n_shards = (n_prot + shard_size - 1) // shard_size
    print(f"{n_prot} unique proteins -> {n_shards} shard(s) of {shard_size}")

    model, alphabet = pretrained.load_model_and_alphabet("esm2_t30_150M_UR50D")
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Transferred model to {device}")
    use_amp = device.type == 'cuda'

    dataset = FastaBatchedDataset.from_file(fasta_file)
    # toks_per_batch, NOT sequences per batch. The old value of 128 was below the
    # length of almost every protein, so each batch held a single sequence and the
    # GPU ran one short forward pass ~20k times.
    batches = dataset.get_batch_indices(args.toks_per_batch, extra_toks_per_seq=1)
    print(f"{len(batches)} batches at {args.toks_per_batch} tokens per batch "
          f"({n_prot / max(len(batches), 1):.1f} sequences per batch on average)")
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=alphabet.get_batch_converter(),
        batch_sampler=batches,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

    with open(join(output_path, "failed_InFreeSASA.txt"), 'w') as f:
        pass

    buf_full, buf_pooled, version, done = {}, {}, 0, 0

    def flush(final=False):
        """Write the buffered proteins as one shard pair and clear the buffers."""
        nonlocal buf_full, buf_pooled, version
        buffered = len(buf_full) if want_full else len(buf_pooled)
        if not buffered:
            return
        if want_full:
            torch.save(buf_full, join(output_path, f"Protein_embeddings_V{version}.pt"))
        if want_pooled:
            torch.save(buf_pooled, join(output_path, f"Protein_pooled_V{version}.pt"))
        print(f"  wrote shard V{version} ({buffered} proteins){' [last]' if final else ''}",
              flush=True)
        buf_full, buf_pooled = {}, {}
        version += 1

    with torch.no_grad():
        for batch_idx, (labels, strs, toks) in enumerate(data_loader):
            toks = toks[:, :MAX_LEN + 2].to(device=device, non_blocking=(device.type == 'cuda'))

            if use_amp:
                with torch.autocast(device_type='cuda'):
                    out = model(toks, repr_layers=[REPR_LAYER], return_contacts=False)
            else:
                out = model(toks, repr_layers=[REPR_LAYER], return_contacts=False)

            reps = out["representations"][REPR_LAYER].to(device="cpu", dtype=torch.float32)

            for i, label in enumerate(labels):
                # drop the BOS token and anything past this sequence's own length
                rep = reps[i, 1: len(strs[i]) + 1].numpy()
                if want_full:
                    buf_full[label] = rep.astype(store_dtype)
                if want_pooled:
                    # pooled stays float32: it is the Random Forest's whole feature vector
                    buf_pooled[label] = rep.mean(axis=0).astype(np.float32)
                done += 1

            if len(buf_full if want_full else buf_pooled) >= shard_size:
                flush()

            del out, reps, toks
            if batch_idx % 50 == 0:
                print(f"batch {batch_idx + 1}/{len(batches)} | {done}/{n_prot} proteins", flush=True)
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()

    flush(final=True)

    print(f"Finished successfully: {done} proteins in {version} shard(s) "
          f"(write={args.write})")
    if done != n_prot:
        print(f"WARNING: expected {n_prot} proteins but wrote {done}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate protein embeddings with ESM2-t30.")
    parser.add_argument("--input-path", type=str, required=True, help="Path to the input data (pickle file).")
    parser.add_argument("--output-path", type=str, required=True, help="Directory where the embeddings will be saved.")
    parser.add_argument("--toks-per-batch", type=int, default=4096,
                        help="Residues per batch, not sequences. 128 (the old value) is below the "
                             "length of nearly every protein and gives one sequence per batch. "
                             "Lower this if the GPU runs out of memory.")
    parser.add_argument("--shard-size", type=int, default=1000,
                        help="Proteins per output shard. Each shard is held in RAM until written.")
    parser.add_argument("--write", type=str, default="both", choices=["both", "full", "pooled"],
                        help="Which outputs to write. 'pooled' alone is ~80 MB in total and is all "
                             "16-2-RandomForest.py needs; 'full' is the per-residue set the "
                             "transformer needs and runs to tens of GB.")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16"],
                        help="Storage dtype for the per-residue embeddings. float16 halves the "
                             "disk footprint; the pooled vectors are always float32.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    args = parser.parse_args()
    main(args)
