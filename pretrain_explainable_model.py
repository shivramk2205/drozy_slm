import os
import json
import joblib
import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score


FS = 200
RANDOM_STATE = 42
ART_DIR = "artifacts"


FEATURE_NAMES = [
    "ecg_mean",
    "ecg_std",
    "ecg_diff_mean",
    "ppg_mean",
    "ppg_std",
    "ppg_diff_mean",
    "ecg_ppg_corr",
    "rr_mean",
    "hr_mean",
    "sdnn",
    "rmssd",
    "nn50",
    "pnn50",
    "rr_min",
    "rr_max",
]


def load_npz_pair() -> tuple[np.ndarray, np.ndarray]:
    alert = np.load("finalalert.npz")
    drowsy = np.load("finaldrowsy.npz")
    X = np.concatenate([alert["X"], drowsy["X"]], axis=0).astype(np.float32)
    y = np.concatenate([alert["y"], drowsy["y"]], axis=0).astype(np.int64)
    return X, y


def compute_hrv_features(ecg_segment: np.ndarray, fs: int = FS) -> list[float]:
    ecg = (ecg_segment - np.mean(ecg_segment)) / (np.std(ecg_segment) + 1e-8)
    peaks, _ = find_peaks(ecg, distance=int(0.4 * fs), height=0.5)
    if len(peaks) < 5:
        return [0.0] * 8
    rr = np.diff(peaks) / fs
    if len(rr) < 4:
        return [0.0] * 8
    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diff_rr**2))) if len(diff_rr) else 0.0
    rr_mean = float(np.mean(rr))
    hr_mean = float(60.0 / (rr_mean + 1e-8))
    sdnn = float(np.std(rr))
    nn50 = float(np.sum(np.abs(diff_rr) > 0.05))
    pnn50 = float((nn50 / max(1, len(diff_rr))) * 100.0)
    rr_min = float(np.min(rr))
    rr_max = float(np.max(rr))
    return [rr_mean, hr_mean, sdnn, rmssd, nn50, pnn50, rr_min, rr_max]


def extract_features(X: np.ndarray) -> np.ndarray:
    rows = []
    for seg in X:
        ecg = seg[:, 0]
        ppg = seg[:, 1]
        corr = float(np.corrcoef(ecg, ppg)[0, 1])
        if np.isnan(corr):
            corr = 0.0
        stats = [
            float(np.mean(ecg)),
            float(np.std(ecg)),
            float(np.mean(np.abs(np.diff(ecg)))),
            float(np.mean(ppg)),
            float(np.std(ppg)),
            float(np.mean(np.abs(np.diff(ppg)))),
            corr,
        ]
        hrv = compute_hrv_features(ecg)
        rows.append(stats + hrv)
    return np.asarray(rows, dtype=np.float32)


def main() -> None:
    if not os.path.exists(ART_DIR):
        os.makedirs(ART_DIR, exist_ok=True)

    X, y = load_npz_pair()
    F = extract_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        F, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train_s, y_train)

    pred = model.predict(X_test_s)
    prob = model.predict_proba(X_test_s)

    print("Explainable model accuracy:", round(accuracy_score(y_test, pred), 4))
    print(classification_report(y_test, pred, target_names=["Alert", "Drowsy"]))

    # Project-specific explanation priors for each class.
    mu_alert = X_train[y_train == 0].mean(axis=0)
    mu_drowsy = X_train[y_train == 1].mean(axis=0)
    std_all = X_train.std(axis=0) + 1e-8

    meta = {
        "feature_names": FEATURE_NAMES,
        "feature_importance": model.feature_importances_.tolist(),
        "mu_alert": mu_alert.tolist(),
        "mu_drowsy": mu_drowsy.tolist(),
        "std_all": std_all.tolist(),
        "label_map": {"0": "Alert", "1": "Drowsy"},
    }

    joblib.dump(model, os.path.join(ART_DIR, "explain_rf_model.joblib"))
    joblib.dump(scaler, os.path.join(ART_DIR, "explain_scaler.joblib"))
    with open(os.path.join(ART_DIR, "explain_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved artifacts:")
    print("-", os.path.join(ART_DIR, "explain_rf_model.joblib"))
    print("-", os.path.join(ART_DIR, "explain_scaler.joblib"))
    print("-", os.path.join(ART_DIR, "explain_meta.json"))
    print("Model is now pretrained on your project data.")


if __name__ == "__main__":
    main()
