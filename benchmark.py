"""
===========================================================
Raspberry Pi 5 + Hailo-8L AI Performance Benchmark
===========================================================

This script runs the SAME AI workload in two configurations:
1) CPU-only inference
2) Hailo-8L accelerated inference

The ONLY difference between the two experiments is:
    USE_HAILO = False  --> CPU-only
    USE_HAILO = True   --> Hailo acceleration

Everything else (video, model, hardware, measurements)
remains identical to ensure a fair comparison.

-----------------------------------------------------------
What this script does:
- Loads a video file (MP4)
- Runs AI inference on each frame (YOLO)
- Measures:
    * Inference time (ms)
    * CPU usage (%)
    * RAM usage (%)
    * CPU temperature (°C)
- Saves results to CSV
- Automatically generates plots (PNG)
-----------------------------------------------------------
"""

# ==============================
# IMPORT REQUIRED LIBRARIES
# ==============================

import time                    # Timing measurements
import os                      # File & directory handling
import csv                     # CSV logging
import subprocess              # System commands (temperature)
import cv2                     # Video processing
import psutil                  # CPU & RAM usage
import pandas as pd            # Data analysis
import matplotlib.pyplot as plt# Plotting graphs
from ultralytics import YOLO   # AI model (YOLO)

# ==============================
# EXPERIMENT CONFIGURATION
# ==============================

# 🔁 CHANGE THIS FLAG BETWEEN EXPERIMENTS
USE_HAILO = True
# False → Experiment 1: CPU-only
# True  → Experiment 2: Hailo-8L accelerated

# Input video path
VIDEO_PATH = "data/video.mp4"

# Model paths
CPU_MODEL_PATH   = "models/yolov8n.pt"
HAILO_MODEL_PATH = "models/yolov8n.hef"

# Output directory (auto-selected)
OUTPUT_DIR = "results/hailo" if USE_HAILO else "results/cpu"
CSV_PATH = f"{OUTPUT_DIR}/metrics.csv"

# Create output directory if it does not exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# SYSTEM METRICS FUNCTIONS
# ==============================

def get_cpu_temperature():
    """
    Reads the CPU temperature from Raspberry Pi system file.
    Returns temperature in Celsius.
    """
    try:
        temp = subprocess.check_output(
            ["cat", "/sys/class/thermal/thermal_zone0/temp"]
        )
        return float(temp) / 1000.0
    except:
        return None

# ==============================
# LOAD AI MODEL
# ==============================

if USE_HAILO:
    print("▶ Running Experiment 2: Hailo-8L Accelerated Inference")
    model = YOLO(HAILO_MODEL_PATH)
else:
    print("▶ Running Experiment 1: CPU-Only Inference")
    model = YOLO(CPU_MODEL_PATH)

# ==============================
# LOAD VIDEO
# ==============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("❌ Could not open video file.")

# ==============================
# CSV LOGGING SETUP
# ==============================

with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "frame_id",
        "inference_time_ms",
        "cpu_usage_percent",
        "ram_usage_percent",
        "cpu_temperature_c"
    ])

# ==============================
# MAIN INFERENCE LOOP
# ==============================

frame_id = 0
start_time = time.time()

print("▶ Starting inference loop...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    # --------------------------
    # Measure inference time
    # --------------------------
    t0 = time.time()

    # Run AI inference (CPU or Hailo)
    _ = model(frame, verbose=False)

    inference_time_ms = (time.time() - t0) * 1000
    

    # --------------------------
    # Collect system metrics
    # --------------------------
    cpu_usage = psutil.cpu_percent(interval=None)
    ram_usage = psutil.virtual_memory().percent
    cpu_temp  = get_cpu_temperature()

    # --------------------------
    # Write metrics to CSV
    # --------------------------
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            frame_id,
            inference_time_ms,
            cpu_usage,
            ram_usage,
            cpu_temp
        ])

    frame_id += 1

cap.release()

# ==============================
# PERFORMANCE SUMMARY
# ==============================

total_time = time.time() - start_time
fps = frame_id / total_time

print("▶ Experiment completed")
print(f"   Frames processed: {frame_id}")
print(f"   Total time: {total_time:.2f} sec")
print(f"   Average FPS: {fps:.2f}")
print(f"   Results saved to: {CSV_PATH}")

# ==============================
# PLOTTING RESULTS
# ==============================

print("▶ Generating plots...")

# Load CSV into DataFrame
df = pd.read_csv(CSV_PATH)

# ------------------------------
# Plot 1: Inference Time
# ------------------------------
plt.figure()
plt.plot(df["frame_id"], df["inference_time_ms"])
plt.xlabel("Frame ID")
plt.ylabel("Inference Time (ms)")
plt.title("Inference Time per Frame")
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/inference_time.png")
plt.close()

# ------------------------------
# Plot 2: CPU Temperature
# ------------------------------
plt.figure()
plt.plot(df["frame_id"], df["cpu_temperature_c"])
plt.xlabel("Frame ID")
plt.ylabel("CPU Temperature (°C)")
plt.title("CPU Temperature Over Time")
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/cpu_temperature.png")
plt.close()

# ------------------------------
# Plot 3: CPU Usage
# ------------------------------
plt.figure()
plt.plot(df["frame_id"], df["cpu_usage_percent"])
plt.xlabel("Frame ID")
plt.ylabel("CPU Usage (%)")
plt.title("CPU Usage Over Time")
plt.grid(True)
plt.savefig(f"{OUTPUT_DIR}/cpu_usage.png")
plt.close()

print("▶ Plots saved:")
print(f"   {OUTPUT_DIR}/inference_time.png")
print(f"   {OUTPUT_DIR}/cpu_temperature.png")
print(f"   {OUTPUT_DIR}/cpu_usage.png")
