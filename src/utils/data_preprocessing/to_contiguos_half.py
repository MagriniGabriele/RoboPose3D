import os
import glob
import h5py
import numpy as np
import cv2
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_DIR = '/home/gmagrini/datasets/RoboPose/'
OUTPUT_SUFFIX = '_contiguous_half.h5'

# NATIVE RESOLUTION (Must match your sensor!)
# We accumulate here first to capture all events correctly
ORIG_H, ORIG_W = 720, 1280 

# TARGET RESOLUTION (Half Size for speed)
TARGET_H, TARGET_W = 360, 640

CHUNK_SIZE = 1  
COMPRESSION = "lzf"

# Debug: Save 1 image per video to check quality
DEBUG_DIR = './debug_final_viz'
if not os.path.exists(DEBUG_DIR): os.makedirs(DEBUG_DIR)

def events_to_image(x, y, p, H, W):
    """ 
    Accumulates events and converts to a 3-channel BGR image.
    Channel 2 (Red): Negative Events
    Channel 1 (Green): Positive Events
    """
    if len(x) == 0: 
        return np.zeros((H, W, 3), dtype=np.uint8)

    # 1. Accumulate (2, H, W)
    # We use uint16 to prevent overflow if many events hit one pixel
    event_frame = np.zeros((2, H, W), dtype=np.uint16)
    
    # Clip to ensure safety
    x = np.clip(x, 0, W-1)
    y = np.clip(y, 0, H-1)
    
    mask_pos = (p == 1)
    mask_neg = (p != 1)
    
    # Fast Histogram
    np.add.at(event_frame[0], (y[mask_neg], x[mask_neg]), 1) # Neg
    np.add.at(event_frame[1], (y[mask_pos], x[mask_pos]), 1) # Pos

    # 2. Convert to Visualization (BGR)
    # We clip counts at 1 (Binary) or higher to make them visible.
    # If we multiply by 255 directly, any pixel with >=1 event becomes white.
    img = np.zeros((H, W, 3), dtype=np.uint8)
    
    # Negative -> Red (Channel 2)
    # We clip at 255 to stay in uint8 range. 
    # Logic: If count > 0, make it bright. 
    img[..., 2] = np.clip(event_frame[0] * 255, 0, 255).astype(np.uint8)
    
    # Positive -> Green (Channel 1)
    img[..., 1] = np.clip(event_frame[1] * 255, 0, 255).astype(np.uint8)
    
    return img

def process_raw_to_contiguous(base_dir):
    # Find RAW .h5 files (excluding the ones we generated)
    # We look for files that do NOT have "_frames" or "contiguous" in the name
    all_files = glob.glob(os.path.join(base_dir, '*', '*', '*', '*.h5'))
    raw_files = [f for f in all_files if "_frames" not in f and "contiguous" not in f and "old" not in f]
    
    print(f"Found {len(raw_files)} raw video files to process.")

    for h5_path in tqdm(raw_files):
        # Define Output Path
        dir_name = os.path.dirname(h5_path)
        base_name = os.path.basename(h5_path).replace('.h5', '')
        out_path = os.path.join(dir_name, f"{base_name}{OUTPUT_SUFFIX}")
        
        if os.path.exists(out_path):
            continue

        try:
            with h5py.File(h5_path, 'r') as f_in:
                # Find video keys (video_0, video_1, ...)
                keys = sorted([k for k in f_in.keys() if k.startswith('video_') or k.startswith('frame_')],
                              key=lambda x: int(x.split('_')[-1]))
                
                if not keys: continue

                N = len(keys)
                
                # Initialize Output File
                with h5py.File(out_path, 'w') as f_out:
                    dset = f_out.create_dataset(
                        'images', 
                        shape=(N, 3, TARGET_H, TARGET_W), 
                        dtype='uint8', 
                        chunks=(CHUNK_SIZE, 3, TARGET_H, TARGET_W), 
                        compression=COMPRESSION
                    )
                    
                    for i, key in enumerate(keys):
                        grp = f_in[key]
                        
                        if 'x' in grp and grp['x'].shape[0] > 0:
                            x = grp['x'][:].astype(int)
                            y = grp['y'][:].astype(int)
                            p = grp['p'][:].astype(int)
                            
                            # 1. Generate Full Res Image (Fixes resolution mismatch)
                            img_full = events_to_image(x, y, p, ORIG_H, ORIG_W)
                            
                            # 2. Resize to Target (Fixes CPU bottleneck)
                            img_small = cv2.resize(img_full, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
                            
                            # 3. Transpose to (3, H, W) for PyTorch
                            frame_final = img_small.transpose(2, 0, 1)
                            
                            # 4. Save
                            dset[i] = frame_final

                            # Debug Check (Save middle frame)
                            # if i == N // 2:
                            #     cv2.imwrite(os.path.join(DEBUG_DIR, f"{base_name}.jpg"), img_small)
                        else:
                            # Empty frame
                            dset[i] = np.zeros((3, TARGET_H, TARGET_W), dtype='uint8')

        except Exception as e:
            print(f"Error processing {h5_path}: {e}")

if __name__ == "__main__":
    process_raw_to_contiguous(BASE_DIR)