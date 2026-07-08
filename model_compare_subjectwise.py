import os
import warnings
import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


warnings.filterwarnings("ignore")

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


def eval_predictions(name: str, y_true: np.ndarray, pred: np.ndarray, groups: np.ndarray):
    return {
        "model": name,
        "sample_acc": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "subject_acc": float(subject_level_accuracy(y_true, pred, groups)),
    }


def main() -> None:
    if not os.path.exists(NPZ_PATH):
        raise FileNotFoundError(f"{NPZ_PATH} not found.")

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
    scaler = RobustScaler()
    Ftr_s = scaler.fit_transform(Ftr)
    Fte_s = scaler.transform(Fte)

    in_tr_mask, in_val_mask = inner_val_subject_split(ytr, gtr, SEED)
    Fi_tr, yi_tr = Ftr_s[in_tr_mask], ytr[in_tr_mask]
    Fi_val, yi_val = Ftr_s[in_val_mask], ytr[in_val_mask]

    results = []

    # SVM (simple tuning)
    best = None
    best_f1 = -1.0
    for C in [0.3, 1.0, 3.0, 6.0, 10.0]:
        for gamma in ["scale", 0.03, 0.1]:
            for cw in [None, "balanced"]:
                clf = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=cw, random_state=SEED)
                clf.fit(Fi_tr, yi_tr)
                pv = clf.predict(Fi_val)
                f1v = float(f1_score(yi_val, pv, average="macro"))
                if f1v > best_f1:
                    best_f1 = f1v
                    best = (C, gamma, cw)
    svm = SVC(kernel="rbf", C=best[0], gamma=best[1], class_weight=best[2], random_state=SEED)
    svm.fit(Ftr_s, ytr)
    results.append(eval_predictions("SVM", yte, svm.predict(Fte_s), gte))

    # KNN
    best = None
    best_f1 = -1.0
    for k in [3, 5, 7, 9, 11]:
        for w in ["uniform", "distance"]:
            clf = KNeighborsClassifier(n_neighbors=k, weights=w)
            clf.fit(Fi_tr, yi_tr)
            pv = clf.predict(Fi_val)
            f1v = float(f1_score(yi_val, pv, average="macro"))
            if f1v > best_f1:
                best_f1 = f1v
                best = (k, w)
    knn = KNeighborsClassifier(n_neighbors=best[0], weights=best[1])
    knn.fit(Ftr_s, ytr)
    results.append(eval_predictions("KNN", yte, knn.predict(Fte_s), gte))

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=700, random_state=SEED, class_weight="balanced_subsample", n_jobs=-1
    )
    rf.fit(Ftr_s, ytr)
    results.append(eval_predictions("RandomForest", yte, rf.predict(Fte_s), gte))

    # Logistic Regression
    best = None
    best_f1 = -1.0
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        for cw in [None, "balanced"]:
            clf = LogisticRegression(
                C=C, solver="liblinear", class_weight=cw, max_iter=2000, random_state=SEED
            )
            clf.fit(Fi_tr, yi_tr)
            pv = clf.predict(Fi_val)
            f1v = float(f1_score(yi_val, pv, average="macro"))
            if f1v > best_f1:
                best_f1 = f1v
                best = (C, cw)
    logreg = LogisticRegression(
        C=best[0], solver="liblinear", class_weight=best[1], max_iter=2000, random_state=SEED
    )
    logreg.fit(Ftr_s, ytr)
    results.append(eval_predictions("LogReg", yte, logreg.predict(Fte_s), gte))

    # XGBoost / LightGBM (if available)
    try:
        from xgboost import XGBClassifier

        xgb = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        )
        xgb.fit(Ftr_s, ytr)
        results.append(eval_predictions("XGBoost", yte, xgb.predict(Fte_s), gte))
    except Exception:
        pass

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
        lgbm.fit(Ftr_s, ytr)
        results.append(eval_predictions("LightGBM", yte, lgbm.predict(Fte_s), gte))
    except Exception:
        pass

    results = sorted(results, key=lambda r: (r["subject_acc"], r["macro_f1"], r["sample_acc"]), reverse=True)

    print("\n===== Subject-wise Model Comparison =====")
    print(f"{'Model':14s} {'SampleAcc':>10s} {'MacroF1':>10s} {'SubjectAcc':>11s}")
    print("-" * 50)
    for r in results:
        print(f"{r['model']:14s} {r['sample_acc']:10.4f} {r['macro_f1']:10.4f} {r['subject_acc']:11.4f}")


if __name__ == "__main__":
    main()

