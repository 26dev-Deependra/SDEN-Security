# tabular_transformer_sdn.py
"""
Transformer classifier for SDN traffic (tabular data -> binary: normal / attack).
Assumes input CSV with features columns and a target column (0/1 or similar).
"""

import os
import random
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ----------------------------
# Config / Hyperparameters
# ----------------------------
RANDOM_SEED = 42
BATCH_SIZE = 512
NUM_EPOCHS = 20
LR = 3e-4
WEIGHT_DECAY = 1e-4
D_MODEL = 128        # transformer embedding dim
N_HEADS = 8
N_LAYERS = 4
DIM_FF = 512
DROPOUT = 0.1
NUM_CLASSES = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CSV path and column names (change as needed)
CSV_PATH = "inSDN.csv"        # path to your CSV
# name of target column in CSV (0/1 or categorical)
TARGET_COL = "label"
# columns to drop (IDs, timestamps); put names here if any
ID_COLS = []

# ----------------------------
# Reproducibility
# ----------------------------
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# ----------------------------
# Dataset and DataLoader
# ----------------------------


class TabularDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X: numpy array of shape (N, n_features)
        y: numpy array shape (N,)
        """
        assert X.ndim == 2
        assert len(X) == len(y)
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def prepare_dataloaders(csv_path: str,
                        target_col: str,
                        id_cols: Optional[list] = None,
                        test_size: float = 0.1,
                        val_size: float = 0.1,
                        batch_size: int = BATCH_SIZE,
                        use_weighted_sampler: bool = True):
    """
    Loads CSV, preprocesses, returns train/val/test DataLoaders and scaler, feature_names
    """
    id_cols = id_cols or []
    df = pd.read_csv(csv_path)
    # drop ID-like columns if present
    df = df.drop(
        columns=[c for c in id_cols if c in df.columns], errors="ignore")

    if target_col not in df.columns:
        raise ValueError(f"target column '{target_col}' not found in CSV")

    # basic preprocessing: fill missing values with median
    features = df.drop(columns=[target_col])
    features = features.copy()
    features = features.fillna(features.median())

    # If there are categorical columns (strings), you should encode them before scaling.
    # Here we assume numerical features only. If not, convert with pd.get_dummies or similar.

    X = features.values
    y = df[target_col].values
    # If labels are strings - map to ints
    if y.dtype.kind not in "iu":
        unique_labels = np.unique(y)
        mapping = {lab: i for i, lab in enumerate(unique_labels)}
        y = np.array([mapping[lab] for lab in y])

    # Train / test / val split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )
    # split train into train+val
    val_relative = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_relative, random_state=RANDOM_SEED, stratify=y_train_full
    )

    # scale features (fit only on training set)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Datasets
    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test, y_test)

    # Sampler for imbalance if requested
    if use_weighted_sampler:
        class_sample_count = np.array(
            [sum(y_train == t) for t in np.unique(y_train)])
        # avoid division by zero
        class_weights = 1. / (class_sample_count + 1e-12)
        samples_weights = np.array([class_weights[t] for t in y_train])
        samples_weights = torch.from_numpy(samples_weights).double()
        sampler = WeightedRandomSampler(
            weights=samples_weights, num_samples=len(samples_weights), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, pin_memory=True)
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, pin_memory=True)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    feature_names = list(features.columns)
    return train_loader, val_loader, test_loader, scaler, feature_names

# ----------------------------
# Model: Tabular Transformer
# ----------------------------


class TabularTransformer(nn.Module):
    def __init__(self,
                 n_features: int,
                 d_model: int = D_MODEL,
                 n_heads: int = N_HEADS,
                 num_layers: int = N_LAYERS,
                 dim_feedforward: int = DIM_FF,
                 dropout: float = DROPOUT,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # project scalar feature value (1 dim) into d_model
        self.value_proj = nn.Linear(1, d_model)

        # learned embedding per feature (acts like positional + feature ID)
        self.feature_embed = nn.Embedding(n_features, d_model)

        # learned CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # classification head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, num_classes)
        )

        # initialization
        self._reset_parameters()

    def _reset_parameters(self):
        # default initialization is fine; small gain
        nn.init.xavier_uniform_(self.value_proj.weight)
        if self.value_proj.bias is not None:
            nn.init.zeros_(self.value_proj.bias)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x):
        """
        x: (batch_size, n_features)  -- numeric features
        Returns logits: (batch_size, num_classes)
        """
        bsz = x.size(0)
        n_feat = x.size(1)
        assert n_feat == self.n_features, f"Expected {self.n_features} features, got {n_feat}"

        # project each scalar to d_model
        # shape -> (bsz, n_features, d_model)
        x_v = self.value_proj(x.unsqueeze(-1))

        # feature embeddings -> (n_features, d_model), expand to batch
        feat_ids = torch.arange(self.n_features, device=x.device)
        feat_emb = self.feature_embed(feat_ids)  # (n_features, d_model)
        feat_emb = feat_emb.unsqueeze(0).expand(
            bsz, -1, -1)  # (bsz, n_features, d_model)

        tokens = x_v + feat_emb  # (bsz, n_features, d_model)

        # prepend cls token
        cls_tokens = self.cls_token.expand(bsz, -1, -1)  # (bsz, 1, d_model)
        # (bsz, n_features+1, d_model)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        # transformer expects shape (seq_len, batch, d_model) by default for older versions,
        # but we constructed encoder_layer with batch_first=False and will transpose:
        # our transformer uses batch_first=False so pass as (S, N, E)
        tokens = tokens.transpose(0, 1)  # (seq_len, bsz, d_model)
        out = self.transformer(tokens)   # (seq_len, bsz, d_model)
        out = out[0]                     # cls token output -> (bsz, d_model)

        logits = self.head(out)          # (bsz, num_classes)
        return logits

# ----------------------------
# Training / Eval utilities
# ----------------------------


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    for X_batch, y_batch in tqdm(dataloader, desc="Train batches", leave=False):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.append(preds)
        all_targets.append(y_batch.detach().cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = accuracy_score(all_targets, all_preds)
    avg_loss = running_loss / len(dataloader.dataset)
    return avg_loss, acc


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for X_batch, y_batch in tqdm(dataloader, desc="Eval batches", leave=False):
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            running_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1).detach().cpu().numpy()
            all_preds.append(preds)
            all_targets.append(y_batch.detach().cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="binary", zero_division=0)
    avg_loss = running_loss / len(dataloader.dataset)
    return avg_loss, acc, precision, recall, f1

# ----------------------------
# Main: put it all together
# ----------------------------


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Update CSV_PATH variable at top of script.")

    # Prepare dataloaders
    train_loader, val_loader, test_loader, scaler, feature_names = prepare_dataloaders(
        CSV_PATH, TARGET_COL, id_cols=ID_COLS, batch_size=BATCH_SIZE, use_weighted_sampler=True
    )
    n_features = len(feature_names)
    print(
        f"Number of features: {n_features}; batch_size: {BATCH_SIZE}; device: {DEVICE}")

    model = TabularTransformer(n_features=n_features,
                               d_model=D_MODEL,
                               n_heads=N_HEADS,
                               num_layers=N_LAYERS,
                               dim_feedforward=DIM_FF,
                               dropout=DROPOUT,
                               num_classes=NUM_CLASSES).to(DEVICE)

    # If dataset is imbalanced you can compute class weights and pass to CrossEntropyLoss
    # Here, for simplicity, we compute weights from the training loader dataset labels:
    all_train_labels = []
    for _, y_batch in train_loader:
        all_train_labels.append(y_batch.numpy())
    all_train_labels = np.concatenate(all_train_labels)
    classes, counts = np.unique(all_train_labels, return_counts=True)
    # compute class weights inversely proportional to frequency
    class_weights = torch.tensor(
        [1.0 / (counts[i] + 1e-12) for i in range(len(classes))], dtype=torch.float32)
    # reindex if classes not 0..C-1
    # for binary usually classes = [0,1]
    if len(class_weights) != NUM_CLASSES:
        class_weights = torch.ones(NUM_CLASSES, dtype=torch.float32)

    class_weights = class_weights.to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=True)

    best_val_f1 = 0.0
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
            model, val_loader, criterion, DEVICE)

        print(f"Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f}")
        print(
            f"Val   loss: {val_loss:.4f} | Val   acc: {val_acc:.4f} | P: {val_prec:.4f} R: {val_rec:.4f} F1: {val_f1:.4f}")

        scheduler.step(val_loss)

        # Save best model by F1
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "model_state": model.state_dict(),
                "scaler": scaler,
                "feature_names": feature_names
            }, "best_tabular_transformer.pth")
            print("Saved best model.")

    # Load best model and evaluate on test set
    checkpoint = torch.load(
        "best_tabular_transformer.pth", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc, test_prec, test_rec, test_f1 = evaluate(
        model, test_loader, criterion, DEVICE)
    print("\nTest results:")
    print(f"Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | P: {test_prec:.4f} R: {test_rec:.4f} F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()
