import os
import h5py
import numpy as np
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_DIR = '/path/to/RobotPose/processed_data'
SENSOR_H, SENSOR_W = 360, 640

def events_to_frame(x, y, p, H, W):
    """ Generates (2, H, W) Event Frame (Neg, Pos) """
    frame = np.zeros((2, H, W), dtype=np.uint8)
    if len(x) == 0: return frame
    
    # Clip coordinates to sensor dims
    x = np.clip(x, 0, W-1)
    y = np.clip(y, 0, H-1)
    
    # Separate Polarity
    mask_pos = (p == 1)
    mask_neg = (p != 1)
    
    # Fast Histogram Accumulation
    # Channel 0: Negative, Channel 1: Positive
    np.add.at(frame[0], (y[mask_neg], x[mask_neg]), 1)
    np.add.at(frame[1], (y[mask_pos], x[mask_pos]), 1)
    
    return frame

def process_single_video(h5_path):
    """ Converts one raw H5 into _frames.h5 (Sequential) """
    
    base_name = h5_path.replace(".h5", "")
    path_frames = f"{base_name}_frames.h5"
    
    # Skip if already done
    if os.path.exists(path_frames):
        # print(f"[SKIP] Already exists: {path_frames}")
        return
    
    print(f"Processing: {h5_path}")
    print(f"      -> To: {path_frames}")
    
    try:
        with h5py.File(h5_path, 'r') as f_in, \
             h5py.File(path_frames, 'w') as f_frames:
            
            # Sort keys to ensure order (video_0, video_1, ...)
            keys = sorted([k for k in f_in.keys() if k.startswith('frame_') or k.startswith('video_')], 
                          key=lambda x: int(x.split('_')[-1]))
            
            for key in keys:
                grp_in = f_in[key]
                
                # Check for valid events
                if 'x' in grp_in and grp_in['x'].shape[0] > 0:
                    x = grp_in['x'][:].astype(int)
                    y = grp_in['y'][:].astype(int)
                    p = grp_in['p'][:].astype(int)
                    
                    # 1. Generate Frame (2, H, W)
                    frame_data = events_to_frame(x, y, p, SENSOR_H, SENSOR_W)
                    
                    # Save Frame (uint8 + gzip is extremely efficient for sparse frames)
                    f_frames.create_dataset(key, data=frame_data, compression="gzip", compression_opts=4)
                
                else:
                    # Save empty zeros
                    empty_frame = np.zeros((2, SENSOR_H, SENSOR_W), dtype=np.uint8)
                    f_frames.create_dataset(key, data=empty_frame)

    except Exception as e:
        print(f"ERROR processing {h5_path}: {e}")

def run_conversion():
    # 1. Find all Raw H5 Files
    print("Scanning for H5 files...")
    
    # Glob pattern to find deeply nested files
    all_files = glob.glob(os.path.join(BASE_DIR, '*', '*', '*', '*.h5'))
    
    # Filter out files we don't want (the ones we are creating or backups)
    raw_files = [f for f in all_files if "_frames" not in f and "_voxels" not in f and "old_" not in f]
    
    print(f"Found {len(raw_files)} raw videos to process.")
    
    # 2. Run Sequentially
    for h5_file in tqdm(raw_files):
        process_single_video(h5_file)

if __name__ == "__main__":
    run_conversion()