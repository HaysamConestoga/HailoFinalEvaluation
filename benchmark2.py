import time
import os
import csv
import subprocess
import cv2
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ==============================
# EXPERIMENT CONFIGURATION
# ==============================
# 🔁 Toggle this: False for CPU Experiment, True for Hailo Experiment
USE_HAILO = False 

# Paths to your assets
VIDEO_PATH = "data/video.mp4"
CPU_MODEL_PATH = "models/yolov8n.pt"
HAILO_MODEL_PATH = "models/yolov8n.hef"

# Dynamic labeling and directory management
label = "hailo" if USE_HAILO else "cpu"
OUTPUT_DIR = f"results/{label}"
CSV_PATH = f"{OUTPUT_DIR}/metrics.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# HAILO HARDWARE INITIALIZATION
# ==============================
if USE_HAILO:
    from hailo_platform import (VDevice, HEF, InferVStreams, ConfigureParams, 
                               InputVStreamParams, OutputVStreamParams, 
                               FormatType, HailoStreamInterface)
    
    # 1. Open the PCIe device
    target = VDevice()
    # 2. Load the compiled HEF model
    hef = HEF(HAILO_MODEL_PATH)
    # 3. Configure the NPU resources
    configure_params = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
    network_group = target.configure(hef, configure_params)[0]
    
    # 4. Define stream parameters (UINT8 for images, FLOAT32 for output)
    input_vstreams_params = InputVStreamParams.make_from_network_group(network_group, format_type=FormatType.UINT8)
    output_vstreams_params = OutputVStreamParams.make_from_network_group(network_group, format_type=FormatType.FLOAT32)
    
    # 5. Extract input metadata (Width/Height)
    input_info = hef.get_input_vstream_infos()[0]
    height, width = input_info.shape[0], input_info.shape[1]
    input_name = input_info.name
else:
    # Standard PyTorch initialization for CPU
    model = YOLO(CPU_MODEL_PATH)

# ==============================
# SYSTEM MONITORING HELPERS
# ==============================
def get_cpu_temp():
    """Reads the Pi 5 SOC temperature."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return float(f.read()) / 1000.0
    except: return 0.0

# ==============================
# DATASET & LOGGING PREP
# ==============================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Error: Could not open video file.")
    exit()

# Write CSV Headers
print(f"▶ Initializing Experiment: {label.upper()}")
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame_id", "latency_ms", "cpu_util", "ram_util", "temp"])

# Initialize counters
frame_id = 0
start_bench = time.time()

# ==============================
# MAIN INFERENCE LOOP
# ==============================
print("▶ Starting looping and measuring performance...")

if USE_HAILO:
    # Activate NPU Hardware clusters
    with network_group.activate(): 
        # Create asynchronous pipeline
        with InferVStreams(network_group, input_vstreams_params, output_vstreams_params) as pipeline:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # Start Timing
                t0 = time.perf_counter()
                
                # Pre-processing: Resize to model's requirement
                resized = cv2.resize(frame, (width, height))
                
                # NPU Execution
                _ = pipeline.infer({input_name: np.expand_dims(resized, axis=0)})
                
                # Calculate Latency
                dt = (time.perf_counter() - t0) * 1000
                
                # Log telemetry every 5 frames to reduce Disk I/O overhead
                if frame_id % 5 == 0:
                    with open(CSV_PATH, "a") as log:
                        csv.writer(log).writerow([
                            frame_id, dt, psutil.cpu_percent(), 
                            psutil.virtual_memory().percent, get_cpu_temp()
                        ])
                frame_id += 1
else:
    # CPU inference path (using PyTorch/Ultralytics)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        t0 = time.perf_counter()
        _ = model(frame, verbose=False)
        dt = (time.perf_counter() - t0) * 1000
        
        if frame_id % 5 == 0:
            with open(CSV_PATH, "a") as log:
                csv.writer(log).writerow([
                    frame_id, dt, psutil.cpu_percent(), 
                    psutil.virtual_memory().percent, get_cpu_temp()
                ])
        frame_id += 1

# ==============================
# POST-PROCESSING & RESULTS
# ==============================
cap.release()
total_time = time.time() - start_bench
avg_fps = frame_id / total_time

print("-" * 30)
print(f"📊 {label.upper()} RESULTS SUMMARY")
print(f"   Avg FPS: {avg_fps:.2f}")
print(f"   Total Frames: {frame_id}")
print(f"   Total Duration: {total_time:.2f}s")
print("-" * 30)

# ==============================
# GENERATE DETAILED PLOTS
# ==============================
print(f"▶ Generating plots for {label.upper()}...")
df = pd.read_csv(CSV_PATH)

# Create a figure with 3 subplots
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
plt.subplots_adjust(hspace=0.4)

# 1. Latency Plot
color = 'tab:green' if USE_HAILO else 'tab:red'
ax1.plot(df['frame_id'], df['latency_ms'], color=color, linewidth=2)
ax1.set_title(f'Inference Latency ({label.upper()})', fontweight='bold')
ax1.set_ylabel('Latency (ms)')
ax1.grid(True, alpha=0.3)

# 2. CPU Utilization Plot
ax2.plot(df['frame_id'], df['cpu_util'], color='tab:blue', linewidth=2)
ax2.set_title(f'CPU Utilization During {label.upper()} Run', fontweight='bold')
ax2.set_ylabel('CPU Usage %')
ax2.set_ylim(0, 100 if USE_HAILO else 400) # CPU run can show >100% on Pi 5
ax2.grid(True, alpha=0.3)

# 3. Thermal Plot
ax3.plot(df['frame_id'], df['temp'], color='tab:orange', linewidth=2)
ax3.set_title('Pi 5 SOC Temperature (°C)', fontweight='bold')
ax3.set_xlabel('Frame Sequence')
ax3.set_ylabel('Temp °C')
ax3.grid(True, alpha=0.3)

# Save visual report
plt.savefig(f"{OUTPUT_DIR}/full_metrics_report.png")
print(f"✅ Success! Report saved to: {OUTPUT_DIR}/full_metrics_report.png")