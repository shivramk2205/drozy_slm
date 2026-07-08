import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.signal import find_peaks
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset


NPZ_PATH = "combined_multimodal.npz"
SEED = 42
TRAIN_SUBJECTS_PER_CLASS = 18
VAL_SUBJECTS_PER_CLASS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 120
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 15


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hrv_features(ecg: np.ndarray, fs: int = 100) -> list[float]:
    peaks, _ = find_peaks(ecg, distance=int(0.4 * fs), height=0.2)
    if len(peaks) < 5:
        return [0.0] * 8
    rr = np.diff(peaks) / fs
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
        rows.append(
            [
                float(np.mean(ecg)),
                float(np.std(ecg)),
                float(np.mean(np.abs(np.diff(ecg)))),
                float(np.min(ecg)),
                float(np.max(ecg)),
                float(np.mean(ppg)),
                float(np.std(ppg)),
                float(np.mean(np.abs(np.diff(ppg)))),
                float(np.min(ppg)),
                float(np.max(ppg)),
                float(corr),
            ]
            + hrv_features(ecg)
        )
    return np.asarray(rows, dtype=np.float32)


def subject_split(y: np.ndarray, groups: np.ndarray, train_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    alert_subjects = np.unique(groups[y == 0])
    drowsy_subjects = np.unique(groups[y == 1])

    alert_train = np.sort(rng.choice(alert_subjects, size=train_per_class, replace=False))
    drowsy_train = np.sort(rng.choice(drowsy_subjects, size=train_per_class, replace=False))
    alert_test = np.setdiff1d(alert_subjects, alert_train)
    drowsy_test = np.setdiff1d(drowsy_subjects, drowsy_train)

    train_subjects = np.concatenate([alert_train, drowsy_train])
    test_subjects = np.concatenate([alert_test, drowsy_test])
    tr_mask = np.isin(groups, train_subjects)
    te_mask = np.isin(groups, test_subjects)
    return tr_mask, te_mask, alert_train, alert_test, drowsy_train, drowsy_test


def inner_val_subject_split(ytr: np.ndarray, gtr: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    alert_subjects = np.unique(gtr[ytr == 0])
    drowsy_subjects = np.unique(gtr[ytr == 1])
    a_val = np.sort(rng.choice(alert_subjects, size=VAL_SUBJECTS_PER_CLASS, replace=False))
    d_val = np.sort(rng.choice(drowsy_subjects, size=VAL_SUBJECTS_PER_CLASS, replace=False))
    val_subjects = np.concatenate([a_val, d_val])
    val_mask = np.isin(gtr, val_subjects)
    tr_mask = ~val_mask
    return tr_mask, val_mask


def subject_level_accuracy(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    sids = np.unique(groups)
    correct = 0
    for sid in sids:
        idx = groups == sid
        t = int(np.bincount(y_true[idx]).argmax())
        p = int(np.bincount(y_pred[idx]).argmax())
        if t == p:
            correct += 1
    return float(correct / max(1, len(sids)))


def print_subject_table(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> None:
    sids = np.unique(groups)
    correct = 0
    print("\nSubject-level predictions (majority vote by subject):")
    for sid in sids:
        idx = groups == sid
        t = int(np.bincount(y_true[idx]).argmax())
        p = int(np.bincount(y_pred[idx]).argmax())
        seg_acc = float(np.mean(y_true[idx] == y_pred[idx]))
        ok = t == p
        if ok:
            correct += 1
        t_name = "Alert" if t == 0 else "Drowsy"
        p_name = "Alert" if p == 0 else "Drowsy"
        status = "OK" if ok else "FAIL"
        print(f"  subject={sid:4d} true={t_name:6s} pred={p_name:6s} seg_acc={seg_acc:.3f}  [{status}]")
    print(f"\nSubject-level accuracy: {correct}/{len(sids)} = {correct/max(1, len(sids)):.4f}")


class ANN(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(DEVICE)
        out = model(xb)
        p = torch.argmax(out, dim=1).cpu().numpy()
        preds.append(p)
    return np.concatenate(preds, axis=0)


def main() -> None:
    seed_everything(SEED)
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(f"{NPZ_PATH} not found. Run preprocess_and_build_npz.py first.")

    data = np.load(NPZ_PATH)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    tr_mask, te_mask, a_tr, a_te, d_tr, d_te = subject_split(y, groups, TRAIN_SUBJECTS_PER_CLASS, SEED)
    Xtr_raw, ytr, gtr = X[tr_mask], y[tr_mask], groups[tr_mask]
    Xte_raw, yte, gte = X[te_mask], y[te_mask], groups[te_mask]

    in_tr_mask, in_val_mask = inner_val_subject_split(ytr, gtr, SEED)

    Ftr = extract_features(Xtr_raw)
    Fte = extract_features(Xte_raw)

    scaler = RobustScaler()
    Ftr_s = scaler.fit_transform(Ftr)
    Fte_s = scaler.transform(Fte)

    F_in_tr = Ftr_s[in_tr_mask].astype(np.float32)
    y_in_tr = ytr[in_tr_mask]
    F_in_val = Ftr_s[in_val_mask].astype(np.float32)
    y_in_val = ytr[in_val_mask]

    train_loader = DataLoader(
        TensorDataset(torch.tensor(F_in_tr), torch.tensor(y_in_tr, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(F_in_val), torch.tensor(y_in_val, dtype=torch.long)),
        batch_size=128,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(Fte_s.astype(np.float32)), torch.tensor(yte, dtype=torch.long)),
        batch_size=128,
        shuffle=False,
    )

    counts = np.bincount(y_in_tr, minlength=2).astype(np.float32)
    class_w = counts.sum() / np.maximum(counts, 1.0)
    class_w = class_w / np.mean(class_w)
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=DEVICE)

    model = ANN(in_dim=Ftr.shape[1]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_f1 = -1.0
    best_state = None
    patience_left = PATIENCE

    print("Using NPZ:", NPZ_PATH)
    print("Train subjects (Alert):", a_tr.tolist())
    print("Test subjects  (Alert):", a_te.tolist())
    print("Train subjects (Drowsy):", d_tr.tolist())
    print("Test subjects  (Drowsy):", d_te.tolist())
    print("\nTrain segments:", Xtr_raw.shape, "Test segments:", Xte_raw.shape)
    print(f"Inner-val segments: train={len(y_in_tr)}, val={len(y_in_val)}")
    print("Device:", DEVICE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * xb.size(0)
            n += xb.size(0)
        train_loss = total_loss / max(1, n)

        val_pred = predict(model, val_loader)
        val_f1 = float(f1_score(y_in_val, val_pred, average="macro"))
        test_pred = predict(model, test_loader)
        test_acc = float(accuracy_score(yte, test_pred))
        test_f1 = float(f1_score(yte, test_pred, average="macro"))

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1

        print(
            f"Epoch {epoch:03d}/{EPOCHS} loss={train_loss:.4f} "
            f"val_macro_f1={val_f1:.4f} test_acc={test_acc:.4f} test_macro_f1={test_f1:.4f} "
            f"patience={patience_left}"
        )
        if patience_left <= 0:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    pred = predict(model, test_loader)
    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro"))
    sacc = float(subject_level_accuracy(yte, pred, gte))

    print("\n=== Final ANN (best by val macro-F1) ===")
    print(f"Sample-level Accuracy : {acc:.4f}")
    print(f"Sample-level Macro F1 : {f1m:.4f}")
    print(f"Subject-level Accuracy: {sacc:.4f}")
    print(classification_report(yte, pred, target_names=["Alert", "Drowsy"]))
    print_subject_table(yte, pred, gte)


if __name__ == "__main__":
    main()

