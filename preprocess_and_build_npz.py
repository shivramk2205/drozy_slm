"""
preprocess_and_build_npz.py
============================
Real-time oriented preprocessing pipeline for raw ADC ECG + Pulse values.

Pipeline:
  1) Range-clip and cast ADC to float
  2) Pulse only: repair short 0-dropouts via interpolation
  3) Causal filtering only (forward pass):
       - ECG  : notch(50 Hz) + bandpass(0.5-35 Hz)
       - Pulse: lowpass(8 Hz)
  4) Robust, window-local scaling (median/IQR + tanh squash) to [-1, 1]
     (No z-score, no dataset-level statistics)
  5) Segment into overlapping windows and store as .npz
"""

import os
import re
import glob
import numpy as np
from scipy.signal import butter, iirnotch, lfilter, sosfilt

# ─── Configuration ────────────────────────────────────────────────────────────
FS          = 100          # Sampling rate inferred from data ~100 Hz (5300 rows ≈ 53 s)
ADC_ECG_MAX = 1023         # 10-bit ADC
ADC_PPG_MAX = 1023         # same ADC

# Filter corners (Hz)
ECG_LOW, ECG_HIGH = 0.5, 35.0
PULSE_LP = 8.0
NOTCH_FREQ = 50.0
NOTCH_Q = 30.0

# Window / overlap
WINDOW_SEC  = 20
OVERLAP_SEC = 10
WINDOW      = FS * WINDOW_SEC   # samples per segment
STEP        = FS * (WINDOW_SEC - OVERLAP_SEC)

ALERT_DIR   = "alert_datasets"
DROWSY_DIR  = "drowsy_datasets"
OUT_DIR     = "multimodal_data"

LABEL_ALERT  = 0
LABEL_DROWSY = 1

# ─── Signal Helpers ───────────────────────────────────────────────────────────

def make_bandpass_sos(low: float, high: float, fs: float, order: int = 4):
    """Butterworth bandpass SOS coefficients."""
    nyq = fs / 2.0
    return butter(order, [low / nyq, high / nyq], btype="band", output="sos")


def make_lowpass_sos(cutoff: float, fs: float, order: int = 4):
    """Butterworth lowpass SOS coefficients."""
    nyq = fs / 2.0
    return butter(order, cutoff / nyq, btype="low", output="sos")


def make_notch(freq: float, fs: float, q: float):
    """IIR notch filter coefficients."""
    return iirnotch(w0=freq, Q=q, fs=fs)


def interpolate_zeros(signal: np.ndarray, max_gap: int = 60) -> np.ndarray:
    """
    Replace runs of zeros (sensor dropout / inter-beat flatlines) with
    linear interpolation between the surrounding non-zero anchors.
    Only gaps shorter than `max_gap` samples are interpolated; longer
    runs are left as a near-zero baseline (0.001) to avoid artefacts.
    """
    s = signal.copy().astype(np.float64)
    n = len(s)
    i = 0
    while i < n:
        if s[i] <= 0.0:
            start = i
            while i < n and s[i] <= 0.0:
                i += 1
            end = i  # exclusive
            gap = end - start
            if gap < max_gap:
                left  = s[start - 1] if start > 0 else 0.0
                right = s[end]       if end < n   else 0.0
                s[start:end] = np.linspace(left, right, gap + 2)[1:-1]
            else:
                s[start:end] = 0.001
        else:
            i += 1
    return s


def adc_to_float(raw: np.ndarray, adc_max: float = 1023.0) -> np.ndarray:
    """Clip ADC range and map to approximately [-1, +1]."""
    clipped = np.clip(raw.astype(np.float64), 0.0, adc_max)
    return (clipped / adc_max) * 2.0 - 1.0


def robust_scale_to_unit(sig: np.ndarray, clip_gain: float = 2.5) -> np.ndarray:
    """
    Robust scaling without z-score:
    - center with median
    - scale with IQR
    - squash with tanh to bound to [-1, 1]
    """
    med = float(np.median(sig))
    q25, q75 = np.percentile(sig, [25.0, 75.0])
    iqr = float(max(q75 - q25, 1e-6))
    norm = (sig - med) / iqr
    return np.tanh(norm / clip_gain)


def preprocess_ecg(raw: np.ndarray, sos_bp, notch_ba) -> np.ndarray:
    """ADC -> notch -> bandpass (causal) -> robust scaling."""
    sig = adc_to_float(raw, ADC_ECG_MAX)
    b_notch, a_notch = notch_ba
    sig = lfilter(b_notch, a_notch, sig)
    sig = sosfilt(sos_bp, sig)
    return robust_scale_to_unit(sig)


def preprocess_ppg(raw: np.ndarray, sos_lp) -> np.ndarray:
    """ADC -> dropout interpolation -> lowpass (causal) -> robust scaling."""
    sig = interpolate_zeros(raw.astype(np.float64))
    sig = adc_to_float(sig, ADC_PPG_MAX)
    sig = sosfilt(sos_lp, sig)
    return robust_scale_to_unit(sig)


# ─── Segmentation ─────────────────────────────────────────────────────────────

def segment_multichannel(ecg: np.ndarray, ppg: np.ndarray,
                          window: int, step: int, label: int,
                          file_idx: int):
    """
    Slide a window over the two-channel signal.
    Returns list of (seg_array [window x 2], label, file_idx).
    """
    n = min(len(ecg), len(ppg))
    segments = []
    for start in range(0, n - window + 1, step):
        e = ecg[start:start + window]
        p = ppg[start:start + window]
        seg = np.column_stack([e, p]).astype(np.float32)
        segments.append((seg, label, file_idx))
    return segments


# ─── File I/O ─────────────────────────────────────────────────────────────────

def numeric_id(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else abs(hash(name)) % 100_000


def load_csv(path: str):
    """Load CSV with header 'ECG,Pulse'. Returns (ecg_raw, ppg_raw)."""
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    ecg = data[:, 0]
    ppg = data[:, 1]
    return ecg, ppg


def save_multimodal_csv(path: str, ecg: np.ndarray, ppg: np.ndarray,
                         label: int) -> None:
    """Save time-indexed multimodal CSV expected by train_multimodal_groupkfold.py."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = min(len(ecg), len(ppg))
    t = np.arange(n) / FS
    label_col = np.full(n, label, dtype=int)
    header = "time,ECG,Pulse,label"
    rows = np.column_stack([t, ecg[:n], ppg[:n], label_col])
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.6f,%.6f,%.6f,%d")


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def process_directory(directory: str, label: int, sos_ecg, notch_ecg, sos_ppg, prefix: str) -> list:
    """
    Process all CSVs in a directory.
    Returns list of (seg [W x 2], label, group_id).
    Also writes normalised multimodal CSVs to OUT_DIR.
    """
    csvs = sorted(glob.glob(os.path.join(directory, "*.csv")))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in {directory}")

    all_segments = []
    for path in csvs:
        fname = os.path.basename(path)
        fid   = numeric_id(fname)
        group = fid if label == LABEL_ALERT else 1000 + fid

        ecg_raw, ppg_raw = load_csv(path)

        ecg_proc = preprocess_ecg(ecg_raw, sos_ecg, notch_ecg)
        ppg_proc = preprocess_ppg(ppg_raw, sos_ppg)

        # Save the full preprocessed signal as multimodal CSV
        out_name = f"{prefix}_{fid:02d}_multimodal.csv"
        out_path = os.path.join(OUT_DIR, out_name)
        save_multimodal_csv(out_path, ecg_proc, ppg_proc, label)

        segs = segment_multichannel(ecg_proc, ppg_proc,
                                    WINDOW, STEP, label, group)
        print(f"  {fname:30s} → {len(segs):3d} segments  (group={group})")
        all_segments.extend(segs)

    return all_segments


def build_npz(all_segments: list, out_path: str) -> None:
    X      = np.stack([s[0] for s in all_segments], axis=0).astype(np.float32)
    y      = np.array([s[1] for s in all_segments], dtype=np.int64)
    groups = np.array([s[2] for s in all_segments], dtype=np.int64)

    np.savez_compressed(out_path, X=X, y=y, groups=groups)

    print(f"\n✓ Saved {out_path}")
    print(f"  X shape   : {X.shape}   (segments × window × channels)")
    print(f"  y         : {np.bincount(y)}  [alert, drowsy]")
    print(f"  groups    : {len(np.unique(groups))} unique (for GroupKFold)")
    return X, y, groups


def build_class_npz(all_segments: list, out_path: str) -> None:
    X = np.stack([s[0] for s in all_segments], axis=0).astype(np.float32)
    y = np.array([s[1] for s in all_segments], dtype=np.int64)
    groups = np.array([s[2] for s in all_segments], dtype=np.int64)
    np.savez_compressed(out_path, X=X, y=y, groups=groups)
    print(f"✓ Saved {out_path}: X={X.shape}, y={y.shape}, groups={groups.shape}")
    return X, y, groups


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    sos_ecg = make_bandpass_sos(ECG_LOW, ECG_HIGH, FS)
    notch_ecg = make_notch(NOTCH_FREQ, FS, NOTCH_Q)
    sos_ppg = make_lowpass_sos(PULSE_LP, FS)

    print("=" * 60)
    print("PREPROCESSING  →  ECG notch+bandpass (0.5–35 Hz)  |  Pulse lowpass (8 Hz)")
    print(f"Window: {WINDOW_SEC}s  |  Overlap: {OVERLAP_SEC}s  |  FS: {FS} Hz")
    print("=" * 60)

    print(f"\n[ALERT  → label {LABEL_ALERT}]  {ALERT_DIR}/")
    alert_segs  = process_directory(ALERT_DIR,  LABEL_ALERT, sos_ecg, notch_ecg, sos_ppg, "alert")

    print(f"\n[DROWSY → label {LABEL_DROWSY}]  {DROWSY_DIR}/")
    drowsy_segs = process_directory(DROWSY_DIR, LABEL_DROWSY, sos_ecg, notch_ecg, sos_ppg, "drowsy")

    print("\nBuilding separate NPZ files ...")
    build_class_npz(alert_segs, "alert_multimodal.npz")
    build_class_npz(drowsy_segs, "drowsy_multimodal.npz")

    all_segs = alert_segs + drowsy_segs
    print(f"\nTotal segments: {len(all_segs)}  "
          f"(alert={len(alert_segs)}, drowsy={len(drowsy_segs)})")

    print("\nBuilding NPZ ...")
    build_npz(all_segs, "combined_multimodal.npz")

    print("\n✓ Done!  Run training with:")
    print("     python train_multimodal_groupkfold.py")


if __name__ == "__main__":
    main()
