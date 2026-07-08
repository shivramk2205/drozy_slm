import mne
import numpy as np

def load_ecg(file_path):
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)

    print("Available channels:", raw.ch_names)

    # Find ECG channel automatically
    ecg_channel = None
    for ch in raw.ch_names:
        if "ECG" in ch.upper():
            ecg_channel = ch
            break

    if ecg_channel is None:
        raise ValueError("ECG channel not found")

    signal, times = raw[ecg_channel]
    signal = signal.flatten()

    return signal, raw.info["sfreq"]


def segment_signal(signal, sfreq, window_sec=20):
    window_size = int(sfreq * window_sec)
    segments = []

    for start in range(0, len(signal) - window_size, window_size):
        segment = signal[start:start+window_size]
        segments.append(segment)

    return np.array(segments)