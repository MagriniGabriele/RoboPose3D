import h5py
import numpy as np
from tqdm import tqdm

input_path = '/path/to/RobotPose/processed_data/G019T001A005R003/atlas/exoL/exoL.h5'
output_path = './new_splitted_file_compressed.h5'

# The specific keys you want to preserve
target_keys = ['x', 'y', 't', 'p']

with h5py.File(input_path, 'r') as f_in, h5py.File(output_path, 'w') as f_out:
    # 1. Get the split lengths
    video_lengths = f_in['meta_split_counts'][:]
    
    # 2. Prepare pointers to the source datasets
    sources = {}
    for key in target_keys:
        if key in f_in:
            sources[key] = f_in[key]
        else:
            print(f"Warning: Key '{key}' not found in source file!")

    current_index = 0
    print(f"Splitting {len(video_lengths)} videos with GZIP compression...")

    # 3. Iterate through every video
    for i, length in tqdm(enumerate(video_lengths), total=len(video_lengths)):
        start = current_index
        end = current_index + length
        
        # Create a group for the video
        grp = f_out.create_group(f"video_{i}")
        
        # Save the 4 target arrays inside this group
        for key, source_dset in sources.items():
            # Slice the data
            data_chunk = source_dset[start:end]
            
            # --- CRITICAL FIX FOR SIZE: Downcast Types ---
            # Compression works poorly on 64-bit ints. We cast to smaller types.
            if key in ['x', 'y']:
                data_chunk = data_chunk.astype(np.uint16)
            elif key == 'p':
                data_chunk = data_chunk.astype(np.uint8)
            
            # --- APPLY COMPRESSION ---
            if data_chunk.shape[0] > 0:
                grp.create_dataset(
                    key, 
                    data=data_chunk, 
                    compression="gzip", 
                    compression_opts=4, 
                    chunks=True
                )
            else:
                # Cannot compress empty chunks effectively, write normally
                grp.create_dataset(key, data=data_chunk)
            
        # Update pointer
        current_index = end

    # Verification
    print(f"Done. Processed {current_index} total events.")


import cv2
import numpy as np
import h5py
from tqdm import tqdm

# --- CONFIGURATION ---
h5_path = './new_splitted_file_compressed.h5'
output_video_path = 'full_dataset_reconstructed.mp4'
FPS = 120  # Playback speed

# !!! SET YOUR KNOWN RESOLUTION HERE !!!
# e.g. 1280, 720 or 346, 260
FIXED_W = 1280 
FIXED_H = 720

def render_events_to_video():
    print(f"Opening {h5_path}...")
    
    with h5py.File(h5_path, 'r') as f:
        # Sort keys naturally: video_0, video_1, ...
        keys = sorted(list(f.keys()), key=lambda k: int(k.split('_')[-1]))
        print(f"Found {len(keys)} frames (H5 groups).")

        # 1. SET RESOLUTION
        W, H = FIXED_W, FIXED_H
        print(f"Using Fixed Resolution: {W}x{H}")

        # 2. INITIALIZE VIDEO WRITER
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, FPS, (W, H))
        
        if not out.isOpened():
            print("Error: Could not open video writer.")
            return

        # 3. RENDER LOOP
        print("Rendering frames...")
        
        for key in tqdm(keys):
            grp = f[key]
            
            # Load raw event coordinates
            x = grp['x'][:]
            y = grp['y'][:]
            p = grp['p'][:]
            
            # Create a blank black frame
            frame = np.zeros((H, W, 3), dtype=np.uint8)
            
            if len(x) > 0:
                # Ensure coordinates are within bounds 
                # (Clip to W-1/H-1 to prevent index errors if data is noisy)
                x = np.clip(x, 0, W - 1).astype(int)
                y = np.clip(y, 0, H - 1).astype(int)
                
                # --- COLORING STRATEGY ---
                # Positive Events (p=1) -> Green
                mask_pos = (p == 1)
                frame[y[mask_pos], x[mask_pos], 1] = 255 
                
                # Negative Events (p!=1) -> Red
                mask_neg = (p != 1)
                frame[y[mask_neg], x[mask_neg], 2] = 255 

            # Optional: Overlay Frame Index
            cv2.putText(frame, key, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.8, (255, 255, 255), 1)

            out.write(frame)

        out.release()
        print(f"Done! Video saved to: {output_video_path}")

if __name__ == "__main__":
    render_events_to_video()