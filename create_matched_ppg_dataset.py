import os
import numpy as np


# ============================================
# CONFIG
# ============================================
FS = 200  # ECG sampling rate used in your project
ECG_ALERT_DIR = "ecg_data"
ECG_DROWSY_DIR = "Drowsy Datasets"

PPG_ALERT_DIR = "ppg_data/alert"
PPG_DROWSY_DIR = "ppg_data/drowsy"
MULTIMODAL_DIR = "multimodal_data"

# Larger value -> cleaner PPG, smaller -> noisier PPG
NOISE_LEVEL = 0.02
RANDOM_SEED = 42


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def read_single_column_csv(path: str) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",")
    data = np.asarray(data, dtype=np.float64).reshape(-1)
    return data


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win))
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="same")


def minmax_scale(x: np.ndarray) -> np.ndarray:
    xmin = np.min(x)
    xmax = np.max(x)
    return (x - xmin) / (xmax - xmin + 1e-8)


def synthesize_ppg_from_ecg(ecg: np.ndarray, fs: int, rng: np.random.Generator) -> np.ndarray:
    # 1) Normalize ECG into [0, 1]
    ecg_n = minmax_scale(ecg)

    # 2) Create a pulse-like envelope (rectify + smooth)
    high_emphasis = np.power(np.clip(ecg_n, 0, 1), 2.0)
    envelope = moving_average(high_emphasis, win=max(3, fs // 10))  # ~100 ms

    # 3) Add physiological delay for PPG vs ECG (~180 ms)
    delay = int(0.18 * fs)
    ppg = np.roll(envelope, delay)
    ppg[:delay] = ppg[delay] if len(ppg) > delay else ppg[0]

    # 4) Add slow baseline drift and low-level sensor noise
    t = np.arange(len(ppg), dtype=np.float64) / fs
    baseline = 0.03 * np.sin(2 * np.pi * 0.2 * t)
    noise = rng.normal(0.0, NOISE_LEVEL, size=len(ppg))
    ppg = ppg + baseline + noise

    # 5) Final smoothing and scale to ADC-like range
    ppg = moving_average(ppg, win=max(3, fs // 12))
    ppg = minmax_scale(ppg)
    ppg = (ppg * 1023.0).astype(np.float64)
    return ppg


def process_group(input_dir: str, output_ppg_dir: str, label: int, fs: int, rng: np.random.Generator) -> int:
    if not os.path.exists(input_dir):
        print(f"⚠️ Skipping missing folder: {input_dir}")
        return 0

    ensure_dir(output_ppg_dir)
    ensure_dir(MULTIMODAL_DIR)

    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".csv")])
    created = 0

    for name in files:
        in_path = os.path.join(input_dir, name)
        ecg = read_single_column_csv(in_path)

        if ecg.size < fs:
            print(f"⚠️ Too short, skipped: {in_path}")
            continue

        ppg = synthesize_ppg_from_ecg(ecg, fs=fs, rng=rng)
        ts = np.arange(len(ecg), dtype=np.float64) / fs

        # Save PPG-only file
        ppg_name = name.replace("ecg_", "ppg_").replace("drowsy_", "ppg_drowsy_")
        ppg_path = os.path.join(output_ppg_dir, ppg_name)
        np.savetxt(ppg_path, ppg, delimiter=",", fmt="%.6f")

        # Save aligned multimodal file
        multimodal_name = name.replace(".csv", "_multimodal.csv")
        multimodal_path = os.path.join(MULTIMODAL_DIR, multimodal_name)
        arr = np.column_stack([ts, ecg, ppg, np.full(len(ecg), label, dtype=np.int32)])
        np.savetxt(
            multimodal_path,
            arr,
            delimiter=",",
            fmt=["%.4f", "%.6f", "%.6f", "%d"],
            header="timestamp_sec,ecg,ppg,label",
            comments="",
        )

        created += 1

    return created


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    ensure_dir("ppg_data")
    ensure_dir(MULTIMODAL_DIR)

    alert_n = process_group(ECG_ALERT_DIR, PPG_ALERT_DIR, label=0, fs=FS, rng=rng)
    drowsy_n = process_group(ECG_DROWSY_DIR, PPG_DROWSY_DIR, label=1, fs=FS, rng=rng)

    print("\n====================================")
    print("PPG + MULTIMODAL DATASET GENERATED")
    print("====================================")
    print(f"Alert files processed : {alert_n}")
    print(f"Drowsy files processed: {drowsy_n}")
    print(f"PPG folder            : ppg_data/")
    print(f"Multimodal folder     : {MULTIMODAL_DIR}/")
    print("\nLabel meaning: 0=alert, 1=drowsy")
    print("Each multimodal CSV columns: timestamp_sec, ecg, ppg, label")


if __name__ == "__main__":
    main()
