import os
import numpy as np
import h5py
import cv2
import glob
from tqdm import tqdm
from pathlib import Path
import shutil
import pickle

# --- CONFIGURATION ---
BASE_DIR = '/path/to/RobotPose/processed_data'

# --- TARGET VIEWS ---
# TARGET_VIEWS = ['exoL', 'ego1L', 'ego2L']
TARGET_VIEWS = ['exoL']

# The H5 file that ALREADY contains the pre-rendered frames
FRAME_H5_SUFFIX = '_frames.h5' 
# ---------------------

def extract_h5_frames_to_disk(h5_path, frames_dir, H, W, image_format='png', pbar=None):
    """
    Extracts pre-rendered H5 frames to individual files.
    """
    
    # Check if frame directory already exists before starting heavy processing
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)

    try:
        with h5py.File(h5_path, 'r') as f:
            # Get and sort keys numerically
            keys = sorted(f.keys(), key=lambda x: int(x.split('_')[-1]) if x.startswith('frame_') or x.startswith('video_') else -1)
            
            for key in keys:
                grp = f[key]
                frame_abs = int(key.split('_')[-1])
                output_frame_path = os.path.join(frames_dir, f'frame_{frame_abs:06d}.{image_format}')

                frame_data = None
                try:
                    frame_data = grp[:].astype(np.float32)
                except AttributeError:
                    if 'data' in grp:
                        frame_data = grp['data'][:].astype(np.float32)
                
                if frame_data is not None:
                    
                    if frame_data.ndim == 3 and frame_data.shape[0] == 2:
                        # Convert (C=2, H, W) float event frame visualization back to BGR image
                        frame_data = frame_data.transpose(1, 2, 0) # -> (H, W, C=2)
                        H_f, W_f, C_f = frame_data.shape
                        img_vis = np.zeros((H_f, W_f, 3), dtype=np.uint8)
                        img_vis[..., 2] = np.clip(frame_data[..., 0] * 255, 0, 255).astype(np.uint8) # R (Pos)
                        img_vis[..., 1] = np.clip(frame_data[..., 1] * 255, 0, 255).astype(np.uint8) # G (Neg)
                    else:
                        img_vis = np.clip(frame_data * 255, 0, 255).astype(np.uint8)
                        if img_vis.ndim == 3:
                            img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
                        
                    cv2.imwrite(output_frame_path, img_vis)
                    
    except Exception as e:
        print(f"\nError processing {h5_path}: {e}")

def main_frame_extraction():
    """ 
    Main script to find and extract frames for all robots and the 
    specified target views, with a total progress bar.
    """
    
    # 1. Discover all robot directories
    robot_dirs = sorted(glob.glob(os.path.join(BASE_DIR, '*', '*')))
    robot_dirs = [d for d in robot_dirs if os.path.isdir(d) and os.path.basename(d) not in ['data', 'config', 'index']]
    
    if not robot_dirs:
        print(f"Error: No robot directories found in {BASE_DIR}.")
        return

    # Calculate Total Progress Count
    # Total units = (Number of robots) * (Number of target views)
    total_units = len(robot_dirs) * len(TARGET_VIEWS)
    if total_units == 0:
        print("No combinations of robots and target views found.")
        return

    
    # Initialize the overall progress bar
    with tqdm(total=total_units, desc="Overall Data Preparation") as pbar_total:
        
        # Iterate over all robot directories found
        for robot_dir in robot_dirs:
            robot_name = os.path.basename(robot_dir)
            
            # 2. Iterate over the specified target views
            for view_name in TARGET_VIEWS:

                if 'ego' in view_name.lower():
                    H, W = 480, 640
                elif 'exo' in view_name.lower():
                    H, W = 720, 1280
                else:
                    raise ValueError(f"Unknown view name: {view_name}")
                

                view_dir = os.path.join(robot_dir, view_name)
                frame_h5_path = os.path.join(view_dir, f'{view_name}{FRAME_H5_SUFFIX}')
                frames_output_dir = os.path.join(view_dir, 'frames')
                
                current_task = f"{robot_name}/{view_name}"
                pbar_total.set_postfix_str(current_task)

                # Check if view directory exists
                if not os.path.exists(view_dir):
                    pbar_total.update(1)
                    continue

                # Check for the frame H5 file
                if os.path.exists(frame_h5_path):
                    
                    if not os.path.exists(frames_output_dir) or not os.listdir(frames_output_dir):
                        
                        # Use a nested tqdm to show progress within the extraction process,
                        # but since the number of frames can be high, we just use the function directly
                        # and let the main bar track the sequence.
                        print(f"\n---> Starting extraction for {current_task}...")
                        extract_h5_frames_to_disk(frame_h5_path, frames_output_dir, H, W, image_format='png')
                        
                        pbar_total.set_postfix_str(f"{current_task} -> Done")
                    else:
                        pbar_total.set_postfix_str(f"{current_task} -> Skipped (Exists)")
                else:
                    pbar_total.set_postfix_str(f"{current_task} -> No H5")

                # Update the main progress bar regardless of skipping or extraction status
                pbar_total.update(1)

    print("\n✅ Frame extraction complete for all target views.")

if __name__ == "__main__":
    main_frame_extraction()