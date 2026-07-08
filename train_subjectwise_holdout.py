import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC


NPZ_PATH = "combined_multimodal.npz"
SEED = 42
TRAIN_SUBJECTS_PER_CLASS = 18
N_RUNS = 30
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


def evaluate_subjectwise(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> None:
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


def run_one_split(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> dict:
    tr_mask, te_mask, a_tr, a_te, d_tr, d_te = subject_split(
        y=y, groups=groups, train_per_class=TRAIN_SUBJECTS_PER_CLASS, seed=seed
    )

    Xtr, ytr, gtr = X[tr_mask], y[tr_mask], groups[tr_mask]
    Xte, yte, gte = X[te_mask], y[te_mask], groups[te_mask]

    Ftr_raw = extract_features(Xtr)
    Fte_raw = extract_features(Xte)

    in_tr_mask, in_val_mask = inner_val_subject_split(ytr, gtr, seed=seed)
    yi_tr = ytr[in_tr_mask]
    yi_val = ytr[in_val_mask]
    gi_val = gtr[in_val_mask]

    # Candidate feature pipelines: with and without robust scaling.
    scaler = RobustScaler()
    Ftr_scaled = scaler.fit_transform(Ftr_raw)
    Fte_scaled = scaler.transform(Fte_raw)

    feature_pipelines = {
        "raw": (Ftr_raw, Fte_raw),
        "robust": (Ftr_scaled, Fte_scaled),
    }

    # Tune by inner subject-level accuracy first, then segment macro-F1.
    best_choice = None
    best_key = (-1.0, -1.0)

    for pipe_name, (Ftr_use, Fte_use) in feature_pipelines.items():
        Fi_tr = Ftr_use[in_tr_mask]
        Fi_val = Ftr_use[in_val_mask]

        # SVM grid
        for C in [0.1, 0.3, 1.0, 3.0, 6.0, 10.0, 20.0, 50.0]:
            for gamma in ["scale", 0.003, 0.01, 0.03, 0.1]:
                for cw in [None, "balanced"]:
                    svm_try = SVC(kernel="rbf", C=C, gamma=gamma, class_weight=cw, random_state=seed)
                    svm_try.fit(Fi_tr, yi_tr)
                    pv = svm_try.predict(Fi_val)
                    subj = float(subject_level_accuracy(yi_val, pv, gi_val))
                    f1v = float(f1_score(yi_val, pv, average="macro"))
                    key = (subj, f1v)
                    if key > best_key:
                        best_key = key
                        best_choice = ("SVM-RBF", pipe_name, (C, gamma, cw), svm_try)

        # RF grid
        for n_estimators in [300, 500, 800]:
            for max_depth in [None, 8, 12]:
                for min_leaf in [1, 2]:
                    for cw in [None, "balanced_subsample"]:
                        rf_try = RandomForestClassifier(
                            n_estimators=n_estimators,
                            max_depth=max_depth,
                            min_samples_leaf=min_leaf,
                            class_weight=cw,
                            random_state=seed,
                            n_jobs=-1,
                        )
                        rf_try.fit(Fi_tr, yi_tr)
                        pv = rf_try.predict(Fi_val)
                        subj = float(subject_level_accuracy(yi_val, pv, gi_val))
                        f1v = float(f1_score(yi_val, pv, average="macro"))
                        key = (subj, f1v)
                        if key > best_key:
                            best_key = key
                            best_choice = ("RandomForest", pipe_name, (n_estimators, max_depth, min_leaf, cw), rf_try)

    model_name, pipe_name, cfg, _ = best_choice
    Ftr_use, Fte_use = feature_pipelines[pipe_name]

    if model_name == "SVM-RBF":
        model = SVC(kernel="rbf", C=cfg[0], gamma=cfg[1], class_weight=cfg[2], random_state=seed)
    else:
        model = RandomForestClassifier(
            n_estimators=cfg[0],
            max_depth=cfg[1],
            min_samples_leaf=cfg[2],
            class_weight=cfg[3],
            random_state=seed,
            n_jobs=-1,
        )
    model.fit(Ftr_use, ytr)
    pred = model.predict(Fte_use)

    sample_acc = float(accuracy_score(yte, pred))
    macro_f1 = float(f1_score(yte, pred, average="macro"))
    subj_acc = subject_level_accuracy(yte, pred, gte)
    return {
        "seed": seed,
        "model_name": model_name,
        "selected_pipeline": pipe_name,
        "selected_cfg": cfg,
        "inner_val_subject_acc": best_key[0],
        "inner_val_macro_f1": best_key[1],
        "sample_acc": sample_acc,
        "macro_f1": macro_f1,
        "subject_acc": subj_acc,
        "yte": yte,
        "pred": pred,
        "gte": gte,
        "a_tr": a_tr,
        "a_te": a_te,
        "d_tr": d_tr,
        "d_te": d_te,
        "n_train_segments": int(Xtr.shape[0]),
        "n_test_segments": int(Xte.shape[0]),
    }


def main():
    data = np.load(NPZ_PATH)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(np.int64)
    print("Using NPZ:", NPZ_PATH)
    print(
        f"Running {N_RUNS} subject-wise holdout splits "
        f"(train {TRAIN_SUBJECTS_PER_CLASS}/25 per class, test 7/25 per class)."
    )

    results = []
    for i in range(N_RUNS):
        run_seed = SEED + i
        out = run_one_split(X, y, groups, run_seed)
        results.append(out)
        print(
            f"Run {i + 1:02d}/{N_RUNS} seed={run_seed} "
            f"model={out['model_name']:12s} sample_acc={out['sample_acc']:.4f} "
            f"macro_f1={out['macro_f1']:.4f} subject_acc={out['subject_acc']:.4f} "
            f"pipeline={out['selected_pipeline']}"
        )

    sample_accs = np.array([r["sample_acc"] for r in results], dtype=np.float64)
    macro_f1s = np.array([r["macro_f1"] for r in results], dtype=np.float64)
    subject_accs = np.array([r["subject_acc"] for r in results], dtype=np.float64)

    print("\n=== Aggregate over random subject splits ===")
    print(f"Sample-level Accuracy : mean={sample_accs.mean():.4f} std={sample_accs.std():.4f}")
    print(f"Sample-level Macro F1 : mean={macro_f1s.mean():.4f} std={macro_f1s.std():.4f}")
    print(f"Subject-level Accuracy: mean={subject_accs.mean():.4f} std={subject_accs.std():.4f}")

    # Show the best split by subject-level accuracy, then macro F1.
    best_idx = int(np.argmax(subject_accs + 1e-3 * macro_f1s))
    best = results[best_idx]

    print("\n=== Best split details ===")
    print("Best run seed:", best["seed"])
    print("Selected model:", best["model_name"])
    print("Best selected pipeline:", best["selected_pipeline"])
    print("Best model config:", best["selected_cfg"])
    print(
        "Inner-val performance:",
        f"subject_acc={best['inner_val_subject_acc']:.4f}, macro_f1={best['inner_val_macro_f1']:.4f}",
    )
    print("Train subjects (Alert):", best["a_tr"].tolist())
    print("Test subjects  (Alert):", best["a_te"].tolist())
    print("Train subjects (Drowsy):", best["d_tr"].tolist())
    print("Test subjects  (Drowsy):", best["d_te"].tolist())
    print(
        "\nTrain segments:",
        best["n_train_segments"],
        "Test segments:",
        best["n_test_segments"],
    )
    print(f"\nBest split sample-level Accuracy : {best['sample_acc']:.4f}")
    print(f"Best split sample-level Macro F1 : {best['macro_f1']:.4f}")
    print(classification_report(best["yte"], best["pred"], target_names=["Alert", "Drowsy"]))
    evaluate_subjectwise(best["yte"], best["pred"], best["gte"])


if __name__ == "__main__":
    main()
