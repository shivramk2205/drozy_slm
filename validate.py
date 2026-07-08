import numpy as np
import matplotlib.pyplot as plt

# ============================================
# LOAD NPZ FILE
# ============================================
data = np.load("final_ecg_dataset_clean.npz")

print("Keys inside NPZ:", data.files)

X = data["X"]
y = data["y"]

print("\nDataset Shape:")
print("X shape:", X.shape)
print("y shape:", y.shape)

# ============================================
# BASIC STATISTICS
# ============================================
print("\n=== STATISTICS ===")
print("Min value:", np.min(X))
print("Max value:", np.max(X))
print("Mean value:", np.mean(X))
print("Std deviation:", np.std(X))

# ============================================
# CHECK FOR BAD VALUES
# ============================================
print("\n=== DATA QUALITY CHECK ===")

print("NaN values:", np.isnan(X).sum())
print("Inf values:", np.isinf(X).sum())

# Check extreme values
if np.max(X) > 5 or np.min(X) < -5:
    print("⚠️ Warning: Extreme values present")
else:
    print("✅ Values are in normal range")

# ============================================
# VISUALIZE RANDOM SEGMENTS
# ============================================
print("\nShowing sample ECG segments...")

for i in range(3):  # show 3 samples
    plt.figure(figsize=(10,3))
    plt.plot(X[i])
    plt.title(f"Segment {i} | Label: {y[i]}")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.show()

# ============================================
# CHECK VARIATION (VERY IMPORTANT)
# ============================================
print("\n=== SIGNAL VARIATION CHECK ===")

variances = np.var(X, axis=1)

print("Mean variance:", np.mean(variances))

if np.mean(variances) < 0.01:
    print("❌ Signal too flat → BAD DATA")
else:
    print("✅ Signal has good variation")

# ============================================
# FINAL DECISION
# ============================================
print("\n=== FINAL VERDICT ===")

if (
    np.isnan(X).sum() == 0 and
    np.isinf(X).sum() == 0 and
    np.mean(variances) > 0.01 and
    np.max(X) < 5
):
    print("🎉 DATA LOOKS GOOD → You can proceed with ML")
else:
    print("⚠️ DATA HAS ISSUES → Fix before training model")