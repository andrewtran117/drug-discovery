"""
Morgan fingerprint + MLP in PyTorch for solubility prediction.

Usage:
    python models/fingerprint_mlp.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import mean_squared_error, r2_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_PATH = os.path.join(DATA_DIR, "..", "results.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- Reuse fingerprint logic from Phase 1 ---

def smiles_to_fingerprint(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def load_split(split_type):
    split_dir = os.path.join(DATA_DIR, split_type)
    splits = {}
    for part in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(split_dir, f"{part}.csv"))
        fps, labels, skipped = [], [], 0
        for _, row in df.iterrows():
            fp = smiles_to_fingerprint(row["Drug"])
            if fp is not None:
                fps.append(fp)
                labels.append(row["Y"])
            else:
                skipped += 1
        if skipped > 0:
            print(f"  Warning: skipped {skipped} invalid SMILES in {split_type}/{part}")
        splits[part] = (np.array(fps), np.array(labels, dtype=np.float32))
    return splits


# --- MLP model ---

class SolubilityMLP(nn.Module):
    def __init__(self, input_dim=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_model(model, train_loader, valid_loader, epochs=100, lr=1e-3, patience=10):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_valid_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(train_loader.dataset)

        # Validate
        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                pred = model(X_batch)
                valid_loss += loss_fn(pred, y_batch).item() * len(X_batch)
        valid_loss /= len(valid_loader.dataset)

        if epoch % 10 == 0:
            print(f"    Epoch {epoch:3d} | Train MSE: {train_loss:.4f} | Valid MSE: {valid_loss:.4f}")

        # Early stopping
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model


def evaluate(model, X, y):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        y_pred = model(X_t).cpu().numpy()
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    return rmse, r2


def train_and_evaluate(split_type):
    print(f"\n{'='*50}")
    print(f"  Split: {split_type.upper()}")
    print(f"{'='*50}")

    splits = load_split(split_type)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    print(f"  Train: {len(X_train)} | Valid: {len(X_valid)} | Test: {len(X_test)}")

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    valid_ds = TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=256)

    model = SolubilityMLP().to(DEVICE)
    model = train_model(model, train_loader, valid_loader)

    rmse, r2 = evaluate(model, X_test, y_test)
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")

    return {"model": "MLP + Morgan FP", "split": split_type, "rmse": rmse, "r2": r2}


def main():
    print(f"Phase 2 — MLP + Morgan Fingerprints (device: {DEVICE})")

    results = []
    for split_type in ["random", "scaffold"]:
        results.append(train_and_evaluate(split_type))

    # Append to existing results
    new_df = pd.DataFrame(results)
    if os.path.exists(RESULTS_PATH):
        existing = pd.read_csv(RESULTS_PATH)
        # Remove old MLP rows if re-running
        existing = existing[existing["model"] != "MLP + Morgan FP"]
        results_df = pd.concat([existing, new_df], ignore_index=True)
    else:
        results_df = new_df

    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
