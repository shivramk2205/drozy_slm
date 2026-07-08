import os
import numpy as np
from scipy.signal import find_peaks
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import RobustScaler


NPZ_PATH = "combined_multimodal.npz"
SEED = 42
TRAIN_SUBJECTS_PER_CLASS = 18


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


def evaluate_model(name: str, model, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, gte: np.ndarray):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = float(accuracy_score(yte, pred))
    f1m = float(f1_score(yte, pred, average="macro"))
    sacc = float(subject_level_accuracy(yte, pred, gte))
    print(f"\n===== {name} =====")
    print(f"Sample-level Accuracy : {acc:.4f}")
    print(f"Sample-level Macro F1 : {f1m:.4f}")
    print(f"Subject-level Accuracy: {sacc:.4f}")
    print(classification_report(yte, pred, target_names=["Alert", "Drowsy"]))
    print_subject_table(yte, pred, gte)
    return acc, f1m, sacc


def main() -> None:
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(f"{NPZ_PATH} not found. Run preprocess_and_build_npz.py first.")

    data = np.load(NPZ_PATH)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)

    tr_mask, te_mask, a_tr, a_te, d_tr, d_te = subject_split(y, groups, TRAIN_SUBJECTS_PER_CLASS, SEED)
    Xtr_raw, ytr = X[tr_mask], y[tr_mask]
    Xte_raw, yte, gte = X[te_mask], y[te_mask], groups[te_mask]

    print("Using NPZ:", NPZ_PATH)
    print("Train subjects (Alert):", a_tr.tolist())
    print("Test subjects  (Alert):", a_te.tolist())
    print("Train subjects (Drowsy):", d_tr.tolist())
    print("Test subjects  (Drowsy):", d_te.tolist())
    print("\nTrain segments:", Xtr_raw.shape, "Test segments:", Xte_raw.shape)

    Ftr = extract_features(Xtr_raw)
    Fte = extract_features(Xte_raw)

    # Robust scaler (no z-score), helps tree boosting when feature ranges vary.
    scaler = RobustScaler()
    Ftr_s = scaler.fit_transform(Ftr)
    Fte_s = scaler.transform(Fte)

    metrics = {}

    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.0,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
        metrics["XGBoost"] = evaluate_model("XGBoost", xgb, Ftr_s, ytr, Fte_s, yte, gte)
    except Exception as e:
        print("\n[WARN] XGBoost unavailable on this environment:", str(e))
        print("       On macOS this usually needs: brew install libomp")

    try:
        from lightgbm import LGBMClassifier

        lgbm = LGBMClassifier(
            n_estimators=500,
            num_leaves=31,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary",
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
        )
        metrics["LightGBM"] = evaluate_model("LightGBM", lgbm, Ftr_s, ytr, Fte_s, yte, gte)
    except Exception as e:
        print("\n[WARN] LightGBM unavailable on this environment:", str(e))

    if not metrics:
        raise RuntimeError("Neither XGBoost nor LightGBM could run on this environment.")

    print("\n===== Summary =====")
    for name, (acc, f1m, sacc) in metrics.items():
        print(f"{name:8s} -> acc={acc:.4f}, macro_f1={f1m:.4f}, subject_acc={sacc:.4f}")


if __name__ == "__main__":
    main()

