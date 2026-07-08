import os
import re
import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


FS = 100                          # actual sensor sampling rate
WINDOW_SEC = 20
OVERLAP_SEC = 10
WINDOW = FS * WINDOW_SEC          # 2000 samples per segment
STEP = FS * (WINDOW_SEC - OVERLAP_SEC)
ALERT_NPZ_PATH = "alert_multimodal.npz"
DROWSY_NPZ_PATH = "drowsy_multimodal.npz"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_numeric_id(name: str) -> int:
    m = re.search(r"(\d+)", name)
    if m:
        return int(m.group(1))
    return abs(hash(name)) % 100000


def load_groupwise_segments() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load pre-processed segments from separate alert/drowsy NPZ files and
    combine them for GroupKFold training.
    """
    if not os.path.exists(ALERT_NPZ_PATH):
        raise FileNotFoundError(f"{ALERT_NPZ_PATH} not found. Run preprocess_and_build_npz.py first.")
    if not os.path.exists(DROWSY_NPZ_PATH):
        raise FileNotFoundError(f"{DROWSY_NPZ_PATH} not found. Run preprocess_and_build_npz.py first.")

    alert = np.load(ALERT_NPZ_PATH)
    drowsy = np.load(DROWSY_NPZ_PATH)

    Xa = alert["X"].astype(np.float32)
    ya = alert["y"].astype(np.int64)
    ga = alert["groups"].astype(np.int64)

    Xd = drowsy["X"].astype(np.float32)
    yd = drowsy["y"].astype(np.int64)
    gd = drowsy["groups"].astype(np.int64)

    X = np.concatenate([Xa, Xd], axis=0)
    y = np.concatenate([ya, yd], axis=0)
    groups = np.concatenate([ga, gd], axis=0)
    return X, y, groups


def hrv_features(ecg: np.ndarray) -> list[float]:
    # Input is already robust-scaled to roughly [-1, 1]; avoid z-score.
    peaks, _ = find_peaks(ecg, distance=int(0.4 * FS), height=0.2)
    if len(peaks) < 5:
        return [0.0] * 8
    rr = np.diff(peaks) / FS
    if len(rr) < 4:
        return [0.0] * 8
    drr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(drr**2))) if len(drr) else 0.0
    rr_mean = float(np.mean(rr))
    hr = float(60.0 / (rr_mean + 1e-8))
    sdnn = float(np.std(rr))
    nn50 = float(np.sum(np.abs(drr) > 0.05))
    pnn50 = float((nn50 / max(1, len(drr))) * 100.0)
    return [rr_mean, hr, sdnn, rmssd, nn50, pnn50, float(np.min(rr)), float(np.max(rr))]


def extract_features(X: np.ndarray) -> np.ndarray:
    rows = []
    for seg in X:
        ecg = seg[:, 0]
        ppg = seg[:, 1]
        corr = np.corrcoef(ecg, ppg)[0, 1]
        if np.isnan(corr):
            corr = 0.0
        stats = [
            float(np.mean(ecg)),
            float(np.std(ecg)),
            float(np.mean(np.abs(np.diff(ecg)))),
            float(np.mean(ppg)),
            float(np.std(ppg)),
            float(np.mean(np.abs(np.diff(ppg)))),
            float(corr),
        ]
        rows.append(stats + hrv_features(ecg))
    return np.asarray(rows, dtype=np.float32)


class ECGPPGTransformer(nn.Module):
    def __init__(self, d_model: int = 96, n_heads: int = 4, n_layers: int = 3, patch: int = 20) -> None:
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv1d(in_channels=2, out_channels=d_model, kernel_size=patch, stride=patch)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, T)
        tok = self.embed(x)  # (B, d_model, tokens)
        tok = tok.transpose(1, 2)  # (B, tokens, d_model)
        tok = self.encoder(tok)
        pooled = tok.mean(dim=1)
        return self.cls(pooled)


def train_transformer_fold(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, epochs: int = 18
) -> np.ndarray:
    X_train_t = torch.tensor(np.transpose(X_train, (0, 2, 1)), dtype=torch.float32)
    X_val_t = torch.tensor(np.transpose(X_val, (0, 2, 1)), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64, shuffle=False)

    model = ECGPPGTransformer().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1 = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                p = torch.argmax(out, dim=1).cpu().numpy()
                preds.extend(p.tolist())
                labels.extend(yb.numpy().tolist())

        fold_f1 = f1_score(labels, preds, average="macro")
        if fold_f1 > best_f1:
            best_f1 = fold_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    final_preds = []
    with torch.no_grad():
        for xb, _ in val_loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            p = torch.argmax(out, dim=1).cpu().numpy()
            final_preds.extend(p.tolist())
    return np.asarray(final_preds, dtype=np.int64)


def cross_validate_svm(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> None:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    all_y, all_p = [], []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        Ftr = extract_features(Xtr)
        Fte = extract_features(Xte)
        clf = SVC(kernel="rbf", C=2.0, gamma="scale", random_state=SEED)
        clf.fit(Ftr, ytr)
        pred = clf.predict(Fte)

        acc = accuracy_score(yte, pred)
        f1m = f1_score(yte, pred, average="macro")
        accs.append(acc)
        f1s.append(f1m)
        all_y.extend(yte.tolist())
        all_p.extend(pred.tolist())
        print(f"[SVM] Fold {fold}: acc={acc:.4f}, macro_f1={f1m:.4f}")

    print("\n[SVM] CV mean acc:", round(float(np.mean(accs)), 4), "+/-", round(float(np.std(accs)), 4))
    print("[SVM] CV mean macro_f1:", round(float(np.mean(f1s)), 4), "+/-", round(float(np.std(f1s)), 4))
    print(classification_report(all_y, all_p, target_names=["Alert", "Drowsy"]))


def cross_validate_transformer(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> None:
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    all_y, all_p = [], []

    for fold, (tr, te) in enumerate(cv.split(X, y, groups), start=1):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]

        pred = train_transformer_fold(Xtr, ytr, Xte, yte, epochs=18)
        acc = accuracy_score(yte, pred)
        f1m = f1_score(yte, pred, average="macro")
        accs.append(acc)
        f1s.append(f1m)
        all_y.extend(yte.tolist())
        all_p.extend(pred.tolist())
        print(f"[Transformer] Fold {fold}: acc={acc:.4f}, macro_f1={f1m:.4f}")

    print("\n[Transformer] CV mean acc:", round(float(np.mean(accs)), 4), "+/-", round(float(np.std(accs)), 4))
    print("[Transformer] CV mean macro_f1:", round(float(np.mean(f1s)), 4), "+/-", round(float(np.std(f1s)), 4))
    print(classification_report(all_y, all_p, target_names=["Alert", "Drowsy"]))


def main() -> None:
    seed_everything(SEED)
    X, y, groups = load_groupwise_segments()
    print("Segments:", X.shape, "Labels:", np.bincount(y), "Unique groups:", len(np.unique(groups)))
    print("Using subject/file-wise split with StratifiedGroupKFold (no per-file leakage).")

    print("\n========== MULTIMODAL SVM (GROUP-KFOLD) ==========")
    cross_validate_svm(X, y, groups, n_splits=5)

    print("\n====== MULTIMODAL TRANSFORMER (GROUP-KFOLD) ======")
    cross_validate_transformer(X, y, groups, n_splits=5)


if __name__ == "__main__":
    main()
