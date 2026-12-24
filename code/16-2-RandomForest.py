"""Random Forest baseline on mean-pooled embeddings.

The transformer in 16-1 consumes token-level embeddings; a Random Forest needs
fixed-length 1-D features, so this script reads the mean-pooled files written
alongside them by 13-1/13-2 (SMILES_pooled_{}.pt, Protein_pooled_V{}.pt).

Both models therefore see the same underlying representation, pooled for RF and
token-level for EMMA, so any difference is attributable to the model rather than
to different upstream features.
"""
import argparse
import itertools
import pickle
import random
import sys
import pandas as pd

import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import numpy as np
import os
from os.path import join
current_dir = os.path.dirname(os.path.abspath(__file__))

# Binding == 0: inhibitor
# Binding == 1: substrate
# Binding == 2: non-interacting

SPLIT_SCENARIO = "3S"
args_candidates = 150          # overridden by --candidates in __main__


def split_file(split, set_name, scenario=SPLIT_SCENARIO):
    """Path of one split file, as written by 14-3-generate_split.py."""
    return join(current_dir, "..", "data", "splits", split,
                f"{set_name}_{split}_{scenario}.pkl")


def _load_shards(path, pattern, wanted, max_files=64):
    """Collect embeddings for `wanted` ids from the sharded .pt dicts in `path`."""
    found = {key: None for key in wanted}
    for i in range(max_files):
        file_path = join(path, pattern.format(i))
        if not os.path.exists(file_path):
            continue
        shard = torch.load(file_path, map_location="cpu", weights_only=False)
        for key in found:
            if found[key] is None and key in shard:
                found[key] = np.asarray(shard[key], dtype=np.float32)
        if all(v is not None for v in found.values()):
            break
    missing = [k for k, v in found.items() if v is None]
    if missing:
        raise ValueError(
            f"No pooled embedding found for {len(missing)} id(s) in {path}, e.g. {missing[:3]}. "
            f"Re-run 13-1/13-2 against the current dataset."
        )
    return found


def add_pooled_embeddings(df):
    """Attach the 1-D mean-pooled protein and molecule embeddings to `df`."""
    protein_dict = _load_shards(
        join(current_dir, "..", "data", "Embedded_sequences_t30"),
        "Protein_pooled_V{}.pt",
        df["Uni_SwissProt"].unique(),
    )
    molecule_dict = _load_shards(
        join(current_dir, "..", "data", "Embedded_smiles"),
        "SMILES_pooled_{}.pt",
        df["molecule_ID"].unique(),
    )
    df["ESM2t30"] = df["Uni_SwissProt"].map(protein_dict)
    df["MolFormer"] = df["molecule_ID"].map(molecule_dict)
    return df


# A split whose hyperparameters were never tuned borrows them from its closest
# tuned relative: the I-splits are the identity-based counterparts of the C-splits.
# Anything borrowed is announced, so it never silently enters a reported result.
HPS_FALLBACK = {"I1e": "C1e", "I1f": "C1f", "I2": "C2", "C1": "C1e"}


def resolve_hps(hps, split, head, seed):
    """Hyperparameters for one (split, head, seed), falling back when untuned."""
    key = (split, head, str(seed))
    if key in hps:
        return hps[key]

    donor = HPS_FALLBACK.get(split)
    if donor and (donor, head, str(seed)) in hps:
        print(f"  NOTE: no tuned hyperparameters for {key}; borrowing {donor}'s "
              f"({head}, seed {seed}). Run with --tune-missing to tune {split} properly.")
        return hps[(donor, head, str(seed))]

    same = [v for (s, h, sd), v in hps.items() if h == head and sd == str(seed) and isinstance(v, dict)]
    if same:
        print(f"  NOTE: no tuned hyperparameters for {key} and no mapped donor; "
              f"using the first tuned {head} setting for seed {seed}.")
        return same[0]

    raise KeyError(
        f"No hyperparameters for {key} in rf_hps.pkl, and nothing to fall back on. "
        f"Tuned splits present: {sorted({s for s, _, _ in hps if isinstance(s, str)})}"
    )


def prep_df(df):
    """Feature matrices for the two tasks.

    Interaction: every pair, labelled 1 for interacting (inhibitor or substrate), 0 for
    non-interacting. Subclass: interacting pairs only, labelled 1 substrate / 0 inhibitor.
    Built column-wise rather than row-by-row -- the per-row version walked 133k
    iterrows() and dominated the runtime.
    """
    binding = df["Binding"].to_numpy()
    if not np.isin(binding, (0, 1, 2)).all():
        bad = sorted(set(binding) - {0, 1, 2})
        raise ValueError(f"Invalid binding type(s): {bad}")

    X = np.hstack([np.vstack(df["ESM2t30"].to_numpy()),
                   np.vstack(df["MolFormer"].to_numpy())]).astype(np.float32)

    inter_y = (binding != 2).astype(int)        # 0 inhibitor, 1 substrate -> interacting
    interacting = binding != 2
    sub_X = X[interacting]
    sub_y = (binding[interacting] == 1).astype(int)   # 1 substrate, 0 inhibitor
    print(f"Done loading: {X.shape[0]} pairs x {X.shape[1]} features "
          f"({sub_X.shape[0]} interacting)")
    return (X, inter_y), (sub_X, sub_y)


def rf_split(split, seed, n_jobs=None, tune_missing=False):
    train = add_pooled_embeddings(pd.read_pickle(split_file(split, "train")))
    test = add_pooled_embeddings(pd.read_pickle(split_file(split, "test")))
    with open(join(current_dir, "rf_hps.pkl"), "rb") as f:
        hps = pickle.load(f)

    if tune_missing:
        for head in ("inter", "sub"):
            if (split, head, str(seed)) not in hps:
                print(f"Tuning {head} hyperparameters for {split}, seed {seed}")
                tune_rf(split, seed, candidates=args_candidates, head=head, persist=True, n_jobs=n_jobs or -1)
        with open(join(current_dir, "rf_hps.pkl"), "rb") as f:
            hps = pickle.load(f)

    (train_inter_X, train_inter_y), (train_sub_X, train_sub_y) = prep_df(train)
    (test_inter_X, test_inter_y), (test_sub_X, test_sub_y) = prep_df(test)
    print("Training RF on interaction data")
    inter_rf = RandomForestClassifier(random_state=seed, n_jobs=n_jobs,
                                      **resolve_hps(hps, split, "inter", seed))
    inter_rf.fit(train_inter_X, train_inter_y)
    inter_pred = inter_rf.predict_proba(test_inter_X)[:, 1]

    print("\nTraining RF on subclass data")
    sub_rf = RandomForestClassifier(random_state=seed, n_jobs=n_jobs,
                                    **resolve_hps(hps, split, "sub", seed))
    sub_rf.fit(train_sub_X, train_sub_y)
    sub_pred = sub_rf.predict_proba(test_sub_X)[:, 1]
    results_path=join(current_dir,"..","data", "training_test_results","Random_Forest")
    os.makedirs(results_path, exist_ok=True)
    np.save(join(results_path, f"interaction_y_test_pred_{split}_RS{seed}.npy"), inter_pred)
    np.save(join(results_path, f"interaction_y_test_true_{split}_RS{seed}.npy"), test_inter_y)
    np.save(join(results_path, f"subclass_y_test_pred_{split}_RS{seed}.npy"), sub_pred)
    np.save(join(results_path, f"subclass_y_test_true_{split}_RS{seed}.npy"), test_sub_y)


def tune_rf(split, seed, candidates=3, head="inter", persist=False, n_jobs=-1):
    # Use the split's own validation set. A random cut of train would run across
    # the DataSAIL cluster boundaries and leak for C1e/C1f/C2.
    df_train = add_pooled_embeddings(pd.read_pickle(split_file(split, "train")))
    df_val = add_pooled_embeddings(pd.read_pickle(split_file(split, "val")))

    (train_inter_X, train_inter_y), (train_sub_X, train_sub_y) = prep_df(df_train)
    (val_inter_X, val_inter_y), (val_sub_X, val_sub_y) = prep_df(df_val)

    if head == "sub":
        train_X, train_y, val_X, val_y = train_sub_X, train_sub_y, val_sub_X, val_sub_y
    else:
        train_X, train_y, val_X, val_y = train_inter_X, train_inter_y, val_inter_X, val_inter_y

    search_space = {
        'n_estimators': [100, 150, 200, 250, 300],
        'max_depth': [4, 6, 8, 10, 12],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [4, 6, 8, 10],
        'max_samples': [0.2, 0.4, 0.6, 0.8, 1.0],
    }

    combs = list(itertools.product(
        search_space['n_estimators'],
        search_space['max_depth'],
        search_space['min_samples_split'],
        search_space['min_samples_leaf'],
        search_space['max_samples']
    ))
    random.shuffle(combs)
    print(len(combs))
    results = []
    for n_estimators, max_depth, min_samples_split, min_samples_leaf, max_samples in combs[:candidates]:
        rf = RandomForestClassifier(n_estimators=n_estimators,
                                    max_depth=max_depth,
                                    min_samples_split=min_samples_split,
                                    min_samples_leaf=min_samples_leaf,
                                    max_samples=max_samples,
                                    random_state=42,
                                    n_jobs=n_jobs)
        rf.fit(train_X, train_y)
        # AUROC needs scores, not hard 0/1 labels -- predict() here was selecting
        # hyperparameters on a degraded metric.
        val_pred = rf.predict_proba(val_X)[:, 1]
        auroc = roc_auc_score(val_y, val_pred)
        results.append((auroc, n_estimators, max_depth, min_samples_split, min_samples_leaf, max_samples))
        print(f"n_estimators: {n_estimators}, max_depth: {max_depth}, "
              f"min_samples_split: {min_samples_split}, min_samples_leaf: {min_samples_leaf}, "
              f"max_samples: {max_samples} => AUROC: {auroc}")
    table = pd.DataFrame(results, columns=['AUROC', 'n_estimators', 'max_depth', 'min_samples_split',
                                           'min_samples_leaf', 'max_samples']).sort_values(by='AUROC',
                                                                                           ascending=False)
    table.to_csv(join(current_dir, f"rf_hyperparam_tuning_{split}_{head}_{seed}.csv"), index=False)

    best = table.iloc[0]
    chosen = {'n_estimators': int(best['n_estimators']), 'max_depth': int(best['max_depth']),
              'min_samples_split': int(best['min_samples_split']),
              'min_samples_leaf': int(best['min_samples_leaf']),
              'max_samples': float(best['max_samples'])}
    print(f"  best for ({split}, {head}, {seed}): AUROC {best['AUROC']:.4f} -> {chosen}")

    if persist:
        path = join(current_dir, "rf_hps.pkl")
        with open(path, "rb") as f:
            store = pickle.load(f)
        store[(split, head, str(seed))] = chosen
        with open(path, "wb") as f:
            pickle.dump(store, f)
        print(f"  saved to rf_hps.pkl")
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Random Forest baseline on mean-pooled ESM2/MolFormer embeddings.")
    parser.add_argument("n_jobs", nargs="?", type=int, default=None,
                        help="CPU cores for fitting each forest. Omitted means one core; -1 means all.")
    parser.add_argument("--splits", nargs="+", default=["R", "I1e", "I1f", "C1e", "C1f", "C2"],
                        help="Split methods to run.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 999],
                        help="Random seeds to run.")
    parser.add_argument("--tune-missing", dest="tune_missing", action="store_true",
                        help="Tune and save hyperparameters for any (split, head, seed) absent "
                             "from rf_hps.pkl instead of borrowing them. Slow but correct.")
    parser.add_argument("--candidates", type=int, default=150,
                        help="Hyperparameter candidates to try per head when tuning.")
    args = parser.parse_args()
    args_candidates = args.candidates

    for split in args.splits:
        for seed in args.seeds:
            print(f"=== Split: {split}, Seed: {seed} ===")
            rf_split(split, seed, n_jobs=args.n_jobs, tune_missing=args.tune_missing)
            print()
