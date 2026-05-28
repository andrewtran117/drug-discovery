"""
Graph Neural Network (MPNN) for solubility prediction.

Learns molecular representations directly from the molecular graph
instead of using precomputed fingerprints.

Usage:
    python models/gnn.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data, Dataset, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from rdkit import Chem
from sklearn.metrics import mean_squared_error, r2_score

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_PATH = os.path.join(DATA_DIR, "..", "results.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Atom and bond featurization ---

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


ATOM_FEATURE_DIM = sum(len(v) for v in ATOM_FEATURES.values())  # 131


def smiles_to_graph(smiles):
    """Convert a SMILES string to a PyTorch Geometric Data object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Node features
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    # Edge index (COO format, undirected)
    edge_src, edge_dst = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_src += [i, j]
        edge_dst += [j, i]

    if len(edge_src) == 0:
        # Single-atom molecule — self-loop
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


# --- Dataset ---

class MoleculeDataset(Dataset):
    def __init__(self, smiles_list, labels):
        super().__init__()
        self.graphs = []
        self.labels = []
        for smi, y in zip(smiles_list, labels):
            graph = smiles_to_graph(smi)
            if graph is not None:
                graph.y = torch.tensor([y], dtype=torch.float)
                self.graphs.append(graph)

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx]


# --- GNN Model ---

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

        # 3 message-passing layers
        x = self.bn1(torch.relu(self.conv1(x, edge_index)))
        x = self.bn2(torch.relu(self.conv2(x, edge_index)))
        x = self.bn3(torch.relu(self.conv3(x, edge_index)))

        # Pool all atom representations into one graph-level vector
        x = global_mean_pool(x, batch)

        # Predict solubility
        return self.head(x).squeeze(-1)


# --- Training ---

def load_split(split_type):
    split_dir = os.path.join(DATA_DIR, split_type)
    splits = {}
    for part in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(split_dir, f"{part}.csv"))
        splits[part] = MoleculeDataset(df["Drug"].tolist(), df["Y"].tolist())
    return splits


def train_model(model, train_loader, valid_loader, epochs=100, lr=1e-3, patience=15):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_valid_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        n_train = 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            pred = model(batch)
            loss = loss_fn(pred, batch.y.squeeze())
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.num_graphs
            n_train += batch.num_graphs
        train_loss /= n_train

        # Validate
        model.eval()
        valid_loss = 0.0
        n_valid = 0
        with torch.no_grad():
            for batch in valid_loader:
                batch = batch.to(DEVICE)
                pred = model(batch)
                valid_loss += loss_fn(pred, batch.y.squeeze()).item() * batch.num_graphs
                n_valid += batch.num_graphs
        valid_loss /= n_valid

        if epoch % 10 == 0:
            print(f"    Epoch {epoch:3d} | Train MSE: {train_loss:.4f} | Valid MSE: {valid_loss:.4f}")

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


def evaluate(model, loader):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            pred = model(batch)
            all_pred.append(pred.cpu().numpy())
            all_true.append(batch.y.squeeze().cpu().numpy())
    y_pred = np.concatenate(all_pred)
    y_true = np.concatenate(all_true)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return rmse, r2


def train_and_evaluate(split_type):
    print(f"\n{'='*50}")
    print(f"  Split: {split_type.upper()}")
    print(f"{'='*50}")

    splits = load_split(split_type)
    print(f"  Train: {len(splits['train'])} | Valid: {len(splits['valid'])} | Test: {len(splits['test'])}")

    train_loader = DataLoader(splits["train"], batch_size=64, shuffle=True)
    valid_loader = DataLoader(splits["valid"], batch_size=64)
    test_loader = DataLoader(splits["test"], batch_size=64)

    model = SolubilityGNN().to(DEVICE)
    model = train_model(model, train_loader, valid_loader)

    rmse, r2 = evaluate(model, test_loader)
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")

    return {"model": "GNN (GCN)", "split": split_type, "rmse": rmse, "r2": r2}


def main():
    print(f"Phase 3 — Graph Neural Network (device: {DEVICE})")

    results = []
    for split_type in ["random", "scaffold"]:
        results.append(train_and_evaluate(split_type))

    # Append to existing results
    new_df = pd.DataFrame(results)
    if os.path.exists(RESULTS_PATH):
        existing = pd.read_csv(RESULTS_PATH)
        existing = existing[existing["model"] != "GNN (GCN)"]
        results_df = pd.concat([existing, new_df], ignore_index=True)
    else:
        results_df = new_df

    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nResults saved to {RESULTS_PATH}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
