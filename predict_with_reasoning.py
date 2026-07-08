import json
import joblib
import numpy as np
from scipy.signal import find_peaks


FS = 200
TOP_K_REASONS = 4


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


def extract_features_one(segment: np.ndarray) -> np.ndarray:
    ecg = segment[:, 0]
    ppg = segment[:, 1]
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
    return np.asarray(stats + hrv, dtype=np.float32)


def reason_from_trained_priors(feat: np.ndarray, pred: int, conf: float, meta: dict) -> str:
    names = meta["feature_names"]
    importances = np.asarray(meta["feature_importance"], dtype=np.float64)
    mu_alert = np.asarray(meta["mu_alert"], dtype=np.float64)
    mu_drowsy = np.asarray(meta["mu_drowsy"], dtype=np.float64)
    std_all = np.asarray(meta["std_all"], dtype=np.float64)

    if pred == 0:
        target_mu = mu_alert
        other_mu = mu_drowsy
        label = "Alert"
    else:
        target_mu = mu_drowsy
        other_mu = mu_alert
        label = "Drowsy"

    # How much each feature supports predicted class vs opposite class.
    target_dist = np.abs((feat - target_mu) / std_all)
    other_dist = np.abs((feat - other_mu) / std_all)
    support = (other_dist - target_dist) * importances

    top_idx = np.argsort(-support)[:TOP_K_REASONS]
    lines = [f"Prediction: {label}", f"Confidence: {conf:.3f}", "Reasoning:"]
    for i in top_idx:
        fname = names[int(i)]
        direction = "closer to predicted profile"
        lines.append(
            f"- {fname}: {feat[int(i)]:.4f} ({direction}, support={support[int(i)]:.4f})"
        )
    return "\n".join(lines)


def main() -> None:
    model = joblib.load("artifacts/explain_rf_model.joblib")
    scaler = joblib.load("artifacts/explain_scaler.joblib")
    with open("artifacts/explain_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Demo on one Alert and one Drowsy segment from pretrained project NPZs.
    alert = np.load("finalalert.npz")
    drowsy = np.load("finaldrowsy.npz")

    sample_alert = alert["X"][0]
    sample_drowsy = drowsy["X"][0]

    # Alert first
    feat_a = extract_features_one(sample_alert)
    pred_a = int(model.predict(scaler.transform(feat_a.reshape(1, -1)))[0])
    conf_a = float(model.predict_proba(scaler.transform(feat_a.reshape(1, -1)))[0, pred_a])
    print("[ALERT SAMPLE]")
    print(reason_from_trained_priors(feat_a, pred_a, conf_a, meta))

    # Drowsy second
    feat_d = extract_features_one(sample_drowsy)
    pred_d = int(model.predict(scaler.transform(feat_d.reshape(1, -1)))[0])
    conf_d = float(model.predict_proba(scaler.transform(feat_d.reshape(1, -1)))[0, pred_d])
    print("\n[DROWSY SAMPLE]")
    print(reason_from_trained_priors(feat_d, pred_d, conf_d, meta))


if __name__ == "__main__":
    main()
