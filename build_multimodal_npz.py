import os
import numpy as np


FS = 200
WINDOW_SEC = 20
OVERLAP_SEC = 10
WINDOW = FS * WINDOW_SEC
STEP = FS * (WINDOW_SEC - OVERLAP_SEC)

MULTIMODAL_DIR = "multimodal_data"


def segment_multichannel(arr: np.ndarray, window: int, step: int) -> np.ndarray:
    segments = []
    for start in range(0, len(arr) - window + 1, step):
        seg = arr[start : start + window]
        if seg.shape[0] == window:
            segments.append(seg)
    if not segments:
        return np.empty((0, window, 2), dtype=np.float32)
    return np.asarray(segments, dtype=np.float32)


def per_channel_zscore(seg: np.ndarray) -> np.ndarray:
    # seg shape: (window, 2)
    mean = np.mean(seg, axis=0, keepdims=True)
    std = np.std(seg, axis=0, keepdims=True) + 1e-8
    return (seg - mean) / std


def load_group(prefix: str, expected_label: int) -> tuple[np.ndarray, np.ndarray]:
    if not os.path.exists(MULTIMODAL_DIR):
        raise FileNotFoundError(f"Missing folder: {MULTIMODAL_DIR}")

    files = sorted(
        [f for f in os.listdir(MULTIMODAL_DIR) if f.startswith(prefix) and f.endswith("_multimodal.csv")]
    )
    if not files:
        raise FileNotFoundError(f"No files found for prefix '{prefix}' in {MULTIMODAL_DIR}")

    all_x = []
    all_y = []

    for name in files:
        path = os.path.join(MULTIMODAL_DIR, name)
        raw = np.loadtxt(path, delimiter=",", skiprows=1)

        if raw.ndim == 1:
            raw = raw.reshape(1, -1)

        ecg = raw[:, 1]
        ppg = raw[:, 2]
        labels = raw[:, 3].astype(int)

        # Safety check: source file should contain one label type only.
        uniq = np.unique(labels)
        if uniq.size != 1 or int(uniq[0]) != expected_label:
            raise ValueError(f"Unexpected labels in {name}: {uniq}, expected only {expected_label}")

        stacked = np.column_stack([ecg, ppg])
        segments = segment_multichannel(stacked, window=WINDOW, step=STEP)

        if segments.shape[0] == 0:
            continue

        # Normalize each segment and each channel independently.
        for i in range(segments.shape[0]):
            segments[i] = per_channel_zscore(segments[i])

        all_x.append(segments)
        all_y.append(np.full((segments.shape[0],), expected_label, dtype=np.int64))

    if not all_x:
        return np.empty((0, WINDOW, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y


def main() -> None:
    X_alert, y_alert = load_group(prefix="ecg_", expected_label=0)
    X_drowsy, y_drowsy = load_group(prefix="drowsy_", expected_label=1)

    np.savez("finalalert.npz", X=X_alert, y=y_alert)
    np.savez("finaldrowsy.npz", X=X_drowsy, y=y_drowsy)

    print("Saved finalalert.npz:", X_alert.shape, y_alert.shape)
    print("Saved finaldrowsy.npz:", X_drowsy.shape, y_drowsy.shape)
    print("Window setup:", f"{WINDOW_SEC}s window, {OVERLAP_SEC}s overlap, fs={FS}")


if __name__ == "__main__":
    main()
