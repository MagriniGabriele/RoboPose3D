import h5py
from pathlib import Path

# Root directory to scan
root_dir = Path("/path/to/RobotPose/processed_data")

# Iterate all .h5 files
counter = 0
for h5_file in root_dir.rglob("*.h5"):
    if "old" in h5_file.name or not "exo" in h5_file.name or "frames" in h5_file.name:
        continue  # skip old files
    try:
        with h5py.File(h5_file, "r") as f:
            if "frame_0" in f:
                counter += 1
            else:
                print(f"{h5_file} → does NOT contain frame_1")
    except Exception as e:
        print(f"{h5_file} → ERROR: {e}")

print(f"Number of files containing frame_1: {counter}")