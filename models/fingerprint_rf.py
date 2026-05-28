"""
Morgan fingerprint + Random Forest baseline for solubility prediction.

Usage:
    python models/fingerprint_rf.py
"""

import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_PATH = os.path.join(DATA_DIR, "..", "results.csv")


def smiles_to_fingerprint(smiles, radius=2, n_bits=2048):
    """Canonicalize SMILES and convert to Morgan fingerprint bit vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))  # canonicalize
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp)


def load_split(split_type):
    """Load train/valid/test CSVs for a given split type (random or scaffold)."""
    split_dir = os.path.join(DATA_DIR, split_type)
    splits = {}
    for part in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(split_dir, f"{part}.csv"))
        fps = []
        labels = []
        skipped = 0
        for _, row in df.iterrows():
            fp = smiles_to_fingerprint(row["Drug"])
            if fp is not None:
                fps.append(fp)
                labels.append(row["Y"])
            else:
                skipped += 1
        if skipped > 0:
            print(f"  Warning: skipped {skipped} invalid SMILES in {split_type}/{part}")
        splits[part] = (np.array(fps), np.array(labels))
    return splits


def train_and_evaluate(split_type):
    """Train RF on a split and return test metrics."""
    print(f"\n{'='*50}")
    print(f"  Split: {split_type.upper()}")
    print(f"{'='*50}")

    splits = load_split(split_type)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    # Combine train + valid for final model (RF doesn't need early stopping)
    X_train_full = np.concatenate([X_train, X_valid])
    y_train_full = np.concatenate([y_train, y_valid])

    print(f"  Train: {len(X_train_full)} | Test: {len(X_test)}")

    rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42)
    rf.fit(X_train_full, y_train_full)

    y_pred = rf.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")

    return {"model": "RF + Morgan FP", "split": split_type, "rmse": rmse, "r2": r2}


def main():
    print("Phase 1 — Random Forest + Morgan Fingerprints")

    results = []
    for split_type in ["random", "scaffold"]:
        results.append(train_and_evaluate(split_type))

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
