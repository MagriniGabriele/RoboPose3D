import h5py
import numpy as np
import argparse
import os
from tqdm import tqdm

def reformat_h5(input_path, output_path):
    # The specific keys you want to preserve
    target_keys = ['x', 'y', 't', 'p']

    print(f"Processing: {input_path} -> {output_path}")

    with h5py.File(input_path, 'r') as f_in, h5py.File(output_path, 'w') as f_out:
        # 1. Get the split lengths
        if 'meta_split_counts' not in f_in:
            print(f"SKIPPING: 'meta_split_counts' not found in {input_path}")
            return False

        video_lengths = f_in['meta_split_counts'][:]
        
        # 2. Prepare pointers to the source datasets
        sources = {}
        for key in target_keys:
            if key in f_in:
                sources[key] = f_in[key]
            else:
                print(f"Warning: Key '{key}' not found in source file!")

        current_index = 0
        print(f"Splitting {len(video_lengths)} frames with GZIP compression...")

        # 3. Iterate through every video
        for i, length in tqdm(enumerate(video_lengths), total=len(video_lengths)):
            start = current_index
            end = current_index + length
            
            # Create a group for the video
            # Note: You changed this to "frame_i" in your request. keeping that.
            grp = f_out.create_group(f"frame_{i}")
            
            # Save the 4 target arrays inside this group
            for key, source_dset in sources.items():
                # Slice the data
                data_chunk = source_dset[start:end]
                
                # --- CRITICAL FIX FOR SIZE: Downcast Types ---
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
                    grp.create_dataset(key, data=data_chunk)
                
            # Update pointer
            current_index = end

        # Verification
        print(f"Done. Processed {current_index} total events.")
        return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    reformat_h5(args.input, args.output)