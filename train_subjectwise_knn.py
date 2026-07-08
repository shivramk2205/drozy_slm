import os
import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler


NPZ_PATH = "combined_multimodal.npz"
SEED = 42
TRAIN_SUBJECTS_PER_CLASS = 18
VAL_SUBJECTS_PER_CLASS = 3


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
    train_mask = ~val_mask
    return train_mask, val_mask


def print_subject_table(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> None:
    subjects = np.unique(groups)
    correct = 0
    print("\nSubject-level predictions (majority vote by subject):")
    for sid in subjects:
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
    print(f"\nSubject-level accuracy: {correct}/{len(subjects)} = {correct/max(1, len(subjects)):.4f}")


def main() -> None:
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(f"{NPZ_PATH} not found. Run preprocess_and_build_npz.py first.")

    data = np.load(NPZ_PATH)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    tr_mask, te_mask, a_tr, a_te, d_tr, d_te = subject_split(y, groups, TRAIN_SUBJECTS_PER_CLASS, SEED)
    Xtr, ytr, gtr = X[tr_mask], y[tr_mask], groups[tr_mask]
    Xte, yte, gte = X[te_mask], y[te_mask], groups[te_mask]

    print("Using NPZ:", NPZ_PATH)
    print("Train subjects (Alert):", a_tr.tolist())
    print("Test subjects  (Alert):", a_te.tolist())
    print("Train subjects (Drowsy):", d_tr.tolist())
    print("Test subjects  (Drowsy):", d_te.tolist())
    print("\nTrain segments:", Xtr.shape, "Test segments:", Xte.shape)

    Ftr = extract_features(Xtr)
    Fte = extract_features(Xte)

    in_train_mask, in_val_mask = inner_val_subject_split(ytr, gtr, seed=SEED)
    F_in_tr, y_in_tr = Ftr[in_train_mask], ytr[in_train_mask]
    F_in_val, y_in_val = Ftr[in_val_mask], ytr[in_val_mask]

    # Non-zscore scaling: robust to outliers and better for KNN distance.
    scaler = RobustScaler()
    F_in_tr_s = scaler.fit_transform(F_in_tr)
    F_in_val_s = scaler.transform(F_in_val)

    best_cfg = None
    best_val_f1 = -1.0
    for k in [3, 5, 7, 9, 11, 13]:
        for w in ["uniform", "distance"]:
            clf = KNeighborsClassifier(n_neighbors=k, weights=w, metric="minkowski", p=2)
            clf.fit(F_in_tr_s, y_in_tr)
            pred_val = clf.predict(F_in_val_s)
            f1m = float(f1_score(y_in_val, pred_val, average="macro"))
            if f1m > best_val_f1:
                best_val_f1 = f1m
                best_cfg = (k, w)

    print(f"\nSelected KNN config from inner-val: k={best_cfg[0]}, weights={best_cfg[1]}, val_macro_f1={best_val_f1:.4f}")

    scaler = RobustScaler()
    Ftr_s = scaler.fit_transform(Ftr)
    Fte_s = scaler.transform(Fte)

    knn = KNeighborsClassifier(n_neighbors=best_cfg[0], weights=best_cfg[1], metric="minkowski", p=2)
    knn.fit(Ftr_s, ytr)
    pred = knn.predict(Fte_s)

    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro"))
    print(f"\nSample-level Accuracy : {acc:.4f}")
    print(f"Sample-level Macro F1 : {f1m:.4f}")
    print(classification_report(yte, pred, target_names=["Alert", "Drowsy"]))
    print_subject_table(yte, pred, gte)


if __name__ == "__main__":
    main()

