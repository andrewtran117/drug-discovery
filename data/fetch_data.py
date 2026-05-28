"""
Fetch AqSolDB solubility data from TDC and save random + scaffold splits.

Usage:
    python data/fetch_data.py
"""

import os
import pandas as pd
import numpy as np
from tdc.single_pred import ADME

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def fetch_and_split():
    print("Fetching AqSolDB solubility dataset from TDC...")
    data = ADME(name="Solubility_AqSolDB")

    # --- Dataset overview ---
    df = data.get_data()
    print(f"\nDataset size: {len(df)} molecules")
    print(f"Columns: {list(df.columns)}")
    print(f"\nLabel (solubility) statistics:")
    print(df["Y"].describe())

    print(f"\nExample SMILES:")
    for _, row in df.head(5).iterrows():
        print(f"  {row['Drug']:60s}  solubility = {row['Y']:.3f}")

    # --- Random split ---
    print("\n--- Random Split ---")
    random_split = data.get_split(method="random", seed=42)
    for name, split_df in random_split.items():
        out_path = os.path.join(SCRIPT_DIR, "random", f"{name}.csv")
        split_df.to_csv(out_path, index=False)
        print(f"  {name:>5s}: {len(split_df):5d} molecules → {out_path}")

    # --- Scaffold split ---
    print("\n--- Scaffold Split ---")
    scaffold_split = data.get_split(method="scaffold", seed=42)
    for name, split_df in scaffold_split.items():
        out_path = os.path.join(SCRIPT_DIR, "scaffold", f"{name}.csv")
        split_df.to_csv(out_path, index=False)
        print(f"  {name:>5s}: {len(split_df):5d} molecules → {out_path}")

    # --- Quick sanity check: label distributions across splits ---
    print("\n--- Label Distribution by Split ---")
    for split_name, split_dict in [("random", random_split), ("scaffold", scaffold_split)]:
        print(f"\n  {split_name.upper()} split:")
        for part, split_df in split_dict.items():
            print(
                f"    {part:>5s}: mean={split_df['Y'].mean():.3f}  "
                f"std={split_df['Y'].std():.3f}  "
                f"min={split_df['Y'].min():.3f}  "
                f"max={split_df['Y'].max():.3f}"
            )

    print("\nDone! Data saved to data/random/ and data/scaffold/")


if __name__ == "__main__":
    fetch_and_split()
