import os
import glob
import imageio
import numpy as np
from tqdm import tqdm
from pathlib import Path
from natsort import natsorted
from concurrent.futures import ProcessPoolExecutor, as_completed

# -------------------------------------------------------------
# USER SETTINGS
# -------------------------------------------------------------
INPUT_BASE_DIR  = '/path/to/RobotPose/processed_data'
OUTPUT_BASE_DIR = './gifs_output'
TARGET_VIEWS    = ['exoL']

# --- SPEED & PLAYBACK ---
ORIGINAL_FPS    = 120
TARGET_GIF_FPS  = 30
FRAME_SKIP      = int(ORIGINAL_FPS / TARGET_GIF_FPS)

# --- SCALING ---
# Exo is big, so we shrink it (0.5 = half size)
EXO_SCALE_FACTOR = 0.5 

# Ego is already small, so we keep it original (1.0 = original size)
EGO_SCALE_FACTOR = 1.0 

# CPU Cores
MAX_WORKERS     = os.cpu_count()
# -------------------------------------------------------------

def process_single_gif_task(args):
    frames_dir, output_gif_path, fps, scale_factor, frame_skip = args

    if os.path.exists(output_gif_path):
        return None

    all_frame_paths = natsorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    
    if not all_frame_paths:
        return f"[SKIP] No frames found in: {frames_dir}"

    # 1. SKIP FRAMES (Speed Boost)
    frame_paths_to_process = all_frame_paths[::frame_skip]

    frames = []
    
    # 2. CALCULATE RESIZE STEPS
    # Note: We only subsample if scale < 1.0. 
    # If scale is 1.0, steps are 1 (which means "take every pixel")
    row_step = int(1 / scale_factor) if scale_factor < 1.0 else 1
    col_step = int(1 / scale_factor) if scale_factor < 1.0 else 1

    try:
        for fp in frame_paths_to_process:
            try:
                img = imageio.v2.imread(fp)
                
                # 3. APPLY SCALING
                # Only slice if we actually need to shrink the image
                if scale_factor < 1.0:
                    img = img[::row_step, ::col_step]
                
                frames.append(img)
            except Exception:
                continue

        if not frames:
            return f"[FAIL] All frames failed to load in: {frames_dir}"

        # 4. SAVE GIF
        imageio.mimsave(
            output_gif_path, 
            frames, 
            fps=fps, 
            subrectangles=False, # <--- FIXED: Disabled to prevent window/bounding box glitches on moving cameras
            palettesize=256
        )
        return None

    except Exception as e:
        return f"[ERROR] Failed to save {Path(output_gif_path).name}: {e}"


def main_gif_generation():
    input_base_path = Path(INPUT_BASE_DIR)
    output_base_path = Path(OUTPUT_BASE_DIR)
    output_base_path.mkdir(exist_ok=True)

    print(f"--- CONFIGURATION ---")
    print(f"Target FPS: {TARGET_GIF_FPS} (Frame Skip: {FRAME_SKIP})")
    print(f"Scaling: Exo={EXO_SCALE_FACTOR}x | Ego={EGO_SCALE_FACTOR}x")
    print(f"Optimization: subrectangles=False (Fixes moving camera glitches)")
    print(f"---------------------")

    robot_dirs_str = natsorted(glob.glob(str(input_base_path / '*' / '*')))
    robot_dirs = [Path(d) for d in robot_dirs_str if Path(d).is_dir() and Path(d).name not in ['data', 'config', 'index']]

    tasks = []
    
    for robot_dir in robot_dirs:
        try:
            rel_path = robot_dir.relative_to(input_base_path)
            robot_name_for_output = str(rel_path)
        except ValueError:
            robot_name_for_output = robot_dir.name 

        robot_output_dir = output_base_path / robot_name_for_output
        robot_output_dir.mkdir(parents=True, exist_ok=True)

        for view_name in TARGET_VIEWS:
            frames_dir = robot_dir / view_name / "frames"
            gif_path = robot_output_dir / f"{view_name}.gif"
            
            if frames_dir.exists():
                
                # --- APPLY CORRECT SCALE FACTOR ---
                if "ego" in view_name.lower():
                    current_scale = EGO_SCALE_FACTOR
                else:
                    current_scale = EXO_SCALE_FACTOR
                # ----------------------------------

                task_args = (
                    str(frames_dir), 
                    str(gif_path), 
                    TARGET_GIF_FPS, 
                    current_scale, 
                    FRAME_SKIP
                )
                tasks.append(task_args)

    print(f"Found {len(tasks)} GIFs to generate. Starting...")

    if not tasks:
        return

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_gif_task, t) for t in tasks]
        
        with tqdm(total=len(futures), desc="Processing GIFs") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result:
                    tqdm.write(result)
                pbar.update(1)

    print("\nProcessing complete.")

if __name__ == "__main__":
    main_gif_generation()