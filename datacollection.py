import serial
import time
import csv
import os

# ============================================
# CONFIGURATION
# ============================================
PORT = '/dev/ttyACM0'   # change if needed
BAUD = 115200

NUM_SAMPLES = 25
DURATION_SEC = 120      # 2 minutes
FS = 200                # approx sampling rate

SAVE_FOLDER = "ecg_data"

# ============================================
# CREATE FOLDER
# ============================================
if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# ============================================
# CONNECT SERIAL
# ============================================
ser = serial.Serial(PORT, BAUD)
time.sleep(2)

print("✅ Serial Connected")

# ============================================
# MAIN LOOP (25 RECORDINGS)
# ============================================
for sample_num in range(1, NUM_SAMPLES + 1):

    filename = f"{SAVE_FOLDER}/ecg_{sample_num:02d}.csv"

    print("\n==============================")
    print(f"📡 Recording Sample {sample_num}/25")
    print("==============================")

    # 🔔 Give user time to adjust electrodes
    print("Prepare subject... Starting in 5 seconds")
    time.sleep(5)

    start_time = time.time()
    sample_count = 0

    with open(filename, "w", newline="") as file:
        writer = csv.writer(file)

        while (time.time() - start_time) < DURATION_SEC:

            try:
                line = ser.readline().decode().strip()

                # Only accept valid numeric values
                if line.isdigit():
                    writer.writerow([int(line)])
                    sample_count += 1

            except:
                pass

    print(f"✅ Saved: {filename}")
    print(f"📊 Samples collected: {sample_count}")

    # Rest time between recordings
    if sample_num < NUM_SAMPLES:
        print("Rest for 5 seconds before next recording...")
        time.sleep(5)

print("\n🎉 ALL 25 ECG DATASETS COLLECTED SUCCESSFULLY")