import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler


NPZ_PATH = "combined_multimodal.npz"
SEED = 42
TRAIN_SUBJECTS_PER_CLASS = 18
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model/training hyperparams (kept simple for fair comparison)
EPOCHS = 35
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
VAL_RATIO = 0.2
PATIENCE = 10
VAL_SUBJECTS_PER_CLASS = 3


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subject_split(y: np.ndarray, groups: np.ndarray, train_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    alert_subjects = np.unique(groups[y == 0])
    drowsy_subjects = np.unique(groups[y == 1])

    if len(alert_subjects) < train_per_class or len(drowsy_subjects) < train_per_class:
        raise ValueError("Not enough subjects per class for requested split.")

    alert_train = np.sort(rng.choice(alert_subjects, size=train_per_class, replace=False))
    drowsy_train = np.sort(rng.choice(drowsy_subjects, size=train_per_class, replace=False))

    alert_test = np.setdiff1d(alert_subjects, alert_train)
    drowsy_test = np.setdiff1d(drowsy_subjects, drowsy_train)

    train_subjects = np.concatenate([alert_train, drowsy_train])
    test_subjects = np.concatenate([alert_test, drowsy_test])

    tr_mask = np.isin(groups, train_subjects)
    te_mask = np.isin(groups, test_subjects)
    return tr_mask, te_mask, alert_train, alert_test, drowsy_train, drowsy_test


def subject_level_accuracy(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    test_subjects = np.unique(groups)
    correct = 0
    for sid in test_subjects:
        idx = groups == sid
        true_cls = int(np.bincount(y_true[idx]).argmax())
        pred_cls = int(np.bincount(y_pred[idx]).argmax())
        if true_cls == pred_cls:
            correct += 1
    return float(correct / max(1, len(test_subjects)))


def print_subject_table(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> None:
    test_subjects = np.unique(groups)
    correct = 0
    total = len(test_subjects)
    print("\nSubject-level predictions (majority vote by subject):")
    for sid in test_subjects:
        idx = groups == sid
        true_cls = int(np.bincount(y_true[idx]).argmax())
        pred_cls = int(np.bincount(y_pred[idx]).argmax())
        subj_acc = float(np.mean(y_true[idx] == y_pred[idx]))
        status = "OK" if true_cls == pred_cls else "FAIL"
        if true_cls == pred_cls:
            correct += 1
        cls_name_t = "Alert" if true_cls == 0 else "Drowsy"
        cls_name_p = "Alert" if pred_cls == 0 else "Drowsy"
        print(f"  subject={sid:4d} true={cls_name_t:6s} pred={cls_name_p:6s} seg_acc={subj_acc:.3f}  [{status}]")
    print(f"\nSubject-level accuracy: {correct}/{total} = {correct/total:.4f}")


def subject_level_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> float:
    sids = np.unique(groups)
    yt = []
    yp = []
    for sid in sids:
        idx = groups == sid
        yt.append(int(np.bincount(y_true[idx]).argmax()))
        yp.append(int(np.bincount(y_pred[idx]).argmax()))
    return float(f1_score(yt, yp, average="macro"))


def build_subjectwise_inner_split(
    ytr: np.ndarray,
    gtr: np.ndarray,
    seed: int,
    val_subjects_per_class: int = VAL_SUBJECTS_PER_CLASS,
):
    rng = np.random.default_rng(seed)
    alert_subjects = np.unique(gtr[ytr == 0])
    drowsy_subjects = np.unique(gtr[ytr == 1])

    if len(alert_subjects) <= val_subjects_per_class or len(drowsy_subjects) <= val_subjects_per_class:
        raise ValueError("Inner split requires more train subjects per class.")

    alert_val = np.sort(rng.choice(alert_subjects, size=val_subjects_per_class, replace=False))
    drowsy_val = np.sort(rng.choice(drowsy_subjects, size=val_subjects_per_class, replace=False))
    val_subjects = np.concatenate([alert_val, drowsy_val])

    val_mask = np.isin(gtr, val_subjects)
    tr_mask = ~val_mask
    return tr_mask, val_mask, alert_val, drowsy_val


class ECGPPGCNN(nn.Module):
    """
    Input: (B, 2, T)
    Output: logits (B, 2)
    """

    def __init__(self, channels: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.1),
            nn.Conv1d(32, 64, kernel_size=9, padding=4),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.15),
            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        return self.head(x)


class AugmentedSignalDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = self.X[idx].copy()  # (2, T)
        label = int(self.y[idx])

        # Mild real-time-like perturbations for robustness.
        if np.random.rand() < 0.8:
            x += np.random.normal(0.0, 0.01, size=x.shape).astype(np.float32)  # jitter
        if np.random.rand() < 0.5:
            gain = np.float32(np.random.uniform(0.95, 1.05))
            x *= gain
        if np.random.rand() < 0.5:
            shift = int(np.random.randint(-20, 21))
            x = np.roll(x, shift=shift, axis=1)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = (1.0 - pt) ** self.gamma * ce
        if self.alpha is not None:
            at = self.alpha[targets]
            focal = at * focal
        return focal.mean()


def train_one_epoch(model: nn.Module, loader: DataLoader, opt: optim.Optimizer, criterion: nn.Module) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += float(loss.item()) * xb.size(0)
        n += xb.size(0)
    return total_loss / max(1, n)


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
    X = data["X"].astype(np.float32)  # (N, T, 2)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    tr_mask, te_mask, a_tr, a_te, d_tr, d_te = subject_split(
        y=y, groups=groups, train_per_class=TRAIN_SUBJECTS_PER_CLASS, seed=SEED
    )

    Xtr, ytr, gtr = X[tr_mask], y[tr_mask], groups[tr_mask]
    Xte, yte, gte = X[te_mask], y[te_mask], groups[te_mask]

    # To torch layout: (B, 2, T)
    Xtr_np = np.transpose(Xtr, (0, 2, 1)).astype(np.float32)
    Xte_t = torch.tensor(np.transpose(Xte, (0, 2, 1)), dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    # Subject-wise train/val split inside training pool for early stopping.
    in_tr_mask, in_val_mask, alert_val_subj, drowsy_val_subj = build_subjectwise_inner_split(ytr, gtr, seed=SEED)
    X_train_np, y_train_np, g_train_np = Xtr_np[in_tr_mask], ytr[in_tr_mask], gtr[in_tr_mask]
    X_val_t = torch.tensor(Xtr_np[in_val_mask], dtype=torch.float32)
    y_val_np = ytr[in_val_mask]
    y_val_t = torch.tensor(y_val_np, dtype=torch.long)
    g_val_np = gtr[in_val_mask]

    # Class-weighted focal loss to reduce one-class collapse.
    counts = np.bincount(y_train_np, minlength=2).astype(np.float32)
    class_w = counts.sum() / np.maximum(counts, 1.0)
    class_w = class_w / np.mean(class_w)
    class_weights = torch.tensor(class_w, dtype=torch.float32, device=DEVICE)

    sample_weights = np.array([class_w[label] for label in y_train_np], dtype=np.float64)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(
        AugmentedSignalDataset(X_train_np, y_train_np),
        batch_size=BATCH_SIZE,
        sampler=sampler,
    )
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=256, shuffle=False)
    test_loader = DataLoader(TensorDataset(Xte_t, yte_t), batch_size=256, shuffle=False)

    print("Using NPZ:", NPZ_PATH)
    print("Train subjects (Alert):", a_tr.tolist())
    print("Test subjects  (Alert):", a_te.tolist())
    print("Train subjects (Drowsy):", d_tr.tolist())
    print("Test subjects  (Drowsy):", d_te.tolist())
    print("\nTrain segments:", Xtr.shape, "Test segments:", Xte.shape)
    print(
        "Inner val subjects (Alert/Drowsy):",
        alert_val_subj.tolist(),
        drowsy_val_subj.tolist(),
    )
    print(f"Inner validation split: {X_train_np.shape[0]} train / {X_val_t.shape[0]} val")
    print("Device:", DEVICE)

    model = ECGPPGCNN(channels=2).to(DEVICE)
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_subj_f1 = -1.0
    best_seg_f1 = -1.0
    best_state = None
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, train_loader, opt, criterion)
        val_pred = predict(model, val_loader)
        val_y = y_val_np
        val_seg_f1 = float(f1_score(val_y, val_pred, average="macro"))
        val_subj_f1 = subject_level_macro_f1(val_y, val_pred, g_val_np)
        test_pred = predict(model, test_loader)
        test_acc = float(accuracy_score(yte, test_pred))
        test_f1 = float(f1_score(yte, test_pred, average="macro"))

        improved = (val_subj_f1 > best_subj_f1 + 1e-6) or (
            abs(val_subj_f1 - best_subj_f1) <= 1e-6 and val_seg_f1 > best_seg_f1 + 1e-6
        )
        if improved:
            best_subj_f1 = val_subj_f1
            best_seg_f1 = val_seg_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = PATIENCE
        else:
            patience_left -= 1

        print(
            f"Epoch {epoch:02d}/{EPOCHS} loss={loss:.4f} "
            f"val_seg_f1={val_seg_f1:.4f} val_subj_f1={val_subj_f1:.4f} test_acc={test_acc:.4f} "
            f"test_macro_f1={test_f1:.4f} patience={patience_left}"
        )

        if patience_left <= 0:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    pred = predict(model, test_loader)
    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro"))
    subj_acc = subject_level_accuracy(yte, pred, gte)

    print("\n=== Final (best checkpoint by macro-F1) ===")
    print(f"Sample-level Accuracy : {acc:.4f}")
    print(f"Sample-level Macro F1 : {f1m:.4f}")
    print(f"Subject-level Accuracy: {subj_acc:.4f}")
    print(classification_report(yte, pred, target_names=["Alert", "Drowsy"]))
    print_subject_table(yte, pred, gte)


if __name__ == "__main__":
    main()

