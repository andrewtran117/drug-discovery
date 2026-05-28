"""
Compare all models: table + scatter plots + gap analysis.

Re-trains all three models and generates predictions for plotting.

Usage:
    python analysis/compare.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
from torch_geometric.data import Data, Dataset as GeomDataset, DataLoader as GeomDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

from rdkit import Chem
from rdkit.Chem import AllChem

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# Shared utilities
# ============================================================

def smiles_to_fingerprint(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    return np.array(fp, dtype=np.float32)


def load_fp_split(split_type):
    split_dir = os.path.join(DATA_DIR, split_type)
    splits = {}
    for part in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(split_dir, f"{part}.csv"))
        fps, labels = [], []
        for _, row in df.iterrows():
            fp = smiles_to_fingerprint(row["Drug"])
            if fp is not None:
                fps.append(fp)
                labels.append(row["Y"])
        splits[part] = (np.array(fps), np.array(labels, dtype=np.float32))
    return splits


# ============================================================
# GNN utilities (copied from models/gnn.py)
# ============================================================

ATOM_FEATURES = {
    "atomic_num": list(range(1, 119)),
    "degree": [0, 1, 2, 3, 4, 5],
    "formal_charge": [-2, -1, 0, 1, 2],
    "hybridization": [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
    "is_aromatic": [False, True],
}
ATOM_FEATURE_DIM = sum(len(v) for v in ATOM_FEATURES.values())


def one_hot(value, choices):
    encoding = [0] * len(choices)
    if value in choices:
        encoding[choices.index(value)] = 1
    return encoding


def atom_features(atom):
    return (
        one_hot(atom.GetAtomicNum(), ATOM_FEATURES["atomic_num"])
        + one_hot(atom.GetDegree(), ATOM_FEATURES["degree"])
        + one_hot(atom.GetFormalCharge(), ATOM_FEATURES["formal_charge"])
        + one_hot(atom.GetHybridization(), ATOM_FEATURES["hybridization"])
        + one_hot(atom.GetIsAromatic(), ATOM_FEATURES["is_aromatic"])
    )


def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)
    edge_src, edge_dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_src += [i, j]
        edge_dst += [j, i]
    if len(edge_src) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


class MoleculeDataset(GeomDataset):
    def __init__(self, smiles_list, labels):
        super().__init__()
        self.graphs = []
        for smi, y in zip(smiles_list, labels):
            graph = smiles_to_graph(smi)
            if graph is not None:
                graph.y = torch.tensor([y], dtype=torch.float)
                self.graphs.append(graph)

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx]


class SolubilityGNN(nn.Module):
    def __init__(self, input_dim=ATOM_FEATURE_DIM, hidden_dim=128):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.bn1(torch.relu(self.conv1(x, edge_index)))
        x = self.bn2(torch.relu(self.conv2(x, edge_index)))
        x = self.bn3(torch.relu(self.conv3(x, edge_index)))
        x = global_mean_pool(x, batch)
        return self.head(x).squeeze(-1)


# ============================================================
# MLP model
# ============================================================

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


# ============================================================
# Training helpers
# ============================================================

def train_nn(model, train_loader, valid_loader, epochs=100, lr=1e-3, patience=15, is_graph=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_valid_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        train_loss, n = 0.0, 0
        for batch in train_loader:
            if is_graph:
                batch = batch.to(DEVICE)
                optimizer.zero_grad()
                pred = model(batch)
                target = batch.y.squeeze()
                bs = batch.num_graphs
            else:
                X_b, y_b = batch[0].to(DEVICE), batch[1].to(DEVICE)
                optimizer.zero_grad()
                pred = model(X_b)
                target = y_b
                bs = len(X_b)
            loss = loss_fn(pred, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bs
            n += bs
        train_loss /= n

        model.eval()
        valid_loss, nv = 0.0, 0
        with torch.no_grad():
            for batch in valid_loader:
                if is_graph:
                    batch = batch.to(DEVICE)
                    pred = model(batch)
                    target = batch.y.squeeze()
                    bs = batch.num_graphs
                else:
                    X_b, y_b = batch[0].to(DEVICE), batch[1].to(DEVICE)
                    pred = model(X_b)
                    target = y_b
                    bs = len(X_b)
                valid_loss += loss_fn(pred, target).item() * bs
                nv += bs
        valid_loss /= nv

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


# ============================================================
# Prediction collectors
# ============================================================

def get_predictions_rf(split_type):
    splits = load_fp_split(split_type)
    X_tr = np.concatenate([splits["train"][0], splits["valid"][0]])
    y_tr = np.concatenate([splits["train"][1], splits["valid"][1]])
    rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    y_true = splits["test"][1]
    y_pred = rf.predict(splits["test"][0])
    return y_true, y_pred


def get_predictions_mlp(split_type):
    splits = load_fp_split(split_type)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    X_test, y_test = splits["test"]

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    valid_ds = TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid))
    train_loader = TorchDataLoader(train_ds, batch_size=256, shuffle=True)
    valid_loader = TorchDataLoader(valid_ds, batch_size=256)

    model = SolubilityMLP().to(DEVICE)
    model = train_nn(model, train_loader, valid_loader, patience=10, is_graph=False)

    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_test).to(DEVICE)).cpu().numpy()
    return y_test, y_pred


def get_predictions_gnn(split_type):
    split_dir = os.path.join(DATA_DIR, split_type)
    dfs = {}
    for part in ["train", "valid", "test"]:
        dfs[part] = pd.read_csv(os.path.join(split_dir, f"{part}.csv"))

    train_ds = MoleculeDataset(dfs["train"]["Drug"].tolist(), dfs["train"]["Y"].tolist())
    valid_ds = MoleculeDataset(dfs["valid"]["Drug"].tolist(), dfs["valid"]["Y"].tolist())
    test_ds = MoleculeDataset(dfs["test"]["Drug"].tolist(), dfs["test"]["Y"].tolist())

    train_loader = GeomDataLoader(train_ds, batch_size=64, shuffle=True)
    valid_loader = GeomDataLoader(valid_ds, batch_size=64)
    test_loader = GeomDataLoader(test_ds, batch_size=64)

    model = SolubilityGNN().to(DEVICE)
    model = train_nn(model, train_loader, valid_loader, patience=15, is_graph=True)

    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(DEVICE)
            all_pred.append(model(batch).cpu().numpy())
            all_true.append(batch.y.squeeze().cpu().numpy())
    return np.concatenate(all_true), np.concatenate(all_pred)


# ============================================================
# Plotting
# ============================================================

def plot_scatter(all_results):
    """Predicted vs actual scatter for each model × split."""
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    models = ["RF + Morgan FP", "MLP + Morgan FP", "GNN (GCN)"]
    splits = ["random", "scaffold"]

    for i, model_name in enumerate(models):
        for j, split in enumerate(splits):
            ax = axes[i][j]
            y_true, y_pred = all_results[(model_name, split)]
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)

            ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
            lims = [min(y_true.min(), y_pred.min()) - 0.5, max(y_true.max(), y_pred.max()) + 0.5]
            ax.plot(lims, lims, "r--", linewidth=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_xlabel("Actual Solubility (log mol/L)")
            ax.set_ylabel("Predicted Solubility (log mol/L)")
            ax.set_title(f"{model_name} — {split} split\nRMSE={rmse:.2f}  R²={r2:.2f}")
            ax.set_aspect("equal")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "scatter_plots.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_gap(all_results):
    """Bar chart comparing random vs scaffold R² for each model."""
    models = ["RF + Morgan FP", "MLP + Morgan FP", "GNN (GCN)"]
    random_r2 = []
    scaffold_r2 = []

    for m in models:
        y_t, y_p = all_results[(m, "random")]
        random_r2.append(r2_score(y_t, y_p))
        y_t, y_p = all_results[(m, "scaffold")]
        scaffold_r2.append(r2_score(y_t, y_p))

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, random_r2, width, label="Random Split", color="steelblue")
    bars2 = ax.bar(x + width / 2, scaffold_r2, width, label="Scaffold Split", color="coral")

    # Add gap annotations
    for i in range(len(models)):
        gap = random_r2[i] - scaffold_r2[i]
        mid_y = (random_r2[i] + scaffold_r2[i]) / 2
        ax.annotate(f"gap: {gap:.2f}", xy=(x[i] + width / 2 + 0.05, mid_y),
                    fontsize=10, color="gray")

    ax.set_ylabel("R²")
    ax.set_title("Random vs Scaffold Split Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "split_gap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Main
# ============================================================

def main():
    print("Phase 4 — Retraining all models and generating plots...\n")

    model_fns = {
        "RF + Morgan FP": get_predictions_rf,
        "MLP + Morgan FP": get_predictions_mlp,
        "GNN (GCN)": get_predictions_gnn,
    }

    all_results = {}
    results_rows = []

    for model_name, pred_fn in model_fns.items():
        for split in ["random", "scaffold"]:
            print(f"  Training {model_name} on {split} split...")
            y_true, y_pred = pred_fn(split)
            all_results[(model_name, split)] = (y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            results_rows.append({"model": model_name, "split": split, "rmse": rmse, "r2": r2})
            print(f"    RMSE: {rmse:.4f}  R²: {r2:.4f}")

    # Print comparison table
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON")
    print("=" * 60)
    results_df = pd.DataFrame(results_rows)
    print(results_df.to_string(index=False))

    # Save results
    results_path = os.path.join(DATA_DIR, "..", "results.csv")
    results_df.to_csv(results_path, index=False)

    # Generate plots
    print("\nGenerating plots...")
    plot_scatter(all_results)
    plot_gap(all_results)

    print("\nDone! Check the figures/ directory.")


if __name__ == "__main__":
    main()
