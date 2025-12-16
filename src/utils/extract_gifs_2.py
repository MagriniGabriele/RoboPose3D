import os
import torch
import cv2
import numpy as np
import imageio
from tqdm import tqdm
from torch.utils.data import DataLoader
# Assuming your loader file is named robopose.py or dataset_loader.py
from robopose import RobotPoseMultiDataset, SKELETON_EDGES 

# --- CONFIGURATION ---
BASE_DIR = '/home/gmagrini/datasets/RoboPose/'
OUTPUT_DIR = './loader_generated_gifs'
VIEW_NAME = 'exoL'

# 120 frames at 120Hz = 1 second of real time data
SEQ_LEN = 360          
SAMPLES_PER_ROBOT = 1 
TARGET_FPS = 30       

def create_2d_overlay_gif(images, p1, p2, collision, save_path, fps):
    """
    Generates a GIF with skeleton overlays and a collision status border.
    """
    # --- IMPORTANT: FRAME SKIPPING LOGIC ---
    INPUT_FPS = 120
    step = max(1, int(INPUT_FPS / fps)) # e.g., skip 4 frames
    
    # Slice the input to match target FPS
    images_sub = images[::step]
    p1_sub = p1[::step]
    p2_sub = p2[::step]
    coll_sub = collision[::step] # Subsample collision labels too
    # ---------------------------------------

    frames_viz = []
    
    for t in range(len(images_sub)):
        # Convert Torch (C,H,W) -> Numpy (H,W,C)
        img = images_sub[t].permute(1, 2, 0).numpy().copy()
        
        # Ensure correct format (uint8)
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        # Make contiguous for OpenCV
        img = np.ascontiguousarray(img)
        h, w, _ = img.shape
        
        # --- COLLISION BORDER & LABEL LOGIC ---
        # Assuming collision is > 0 if True. Adjust threshold if needed.
        is_collision = coll_sub[t].sum() == 0 
        
        if is_collision:
            border_color = (255, 0, 0) # RGB: Red
            status_text = "COLLISION"
        else:
            border_color = (0, 255, 0) # RGB: Green
            status_text = "SAFE"

        # 1. Draw Thick Border
        thickness = 15
        cv2.rectangle(img, (0, 0), (w-1, h-1), border_color, thickness)
        
        # 2. Add Text Label
        # (White text with colored outline for readability)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        text_pos = (30, 50)
        cv2.putText(img, status_text, text_pos, font, font_scale, border_color, 3)
        # ---------------------------------------
        
        # --- SKELETON DRAWING ---
        def draw_skel(pose, color):
            if pose.sum() == 0: return
            for u, v in SKELETON_EDGES:
                pt1 = (int(pose[u, 0]), int(pose[u, 1]))
                pt2 = (int(pose[v, 0]), int(pose[v, 1]))
                
                # Basic bounds check
                if (0 < pt1[0] < w and 0 < pt1[1] < h and 
                    0 < pt2[0] < w and 0 < pt2[1] < h):
                    cv2.line(img, pt1, pt2, color, 2)
                    cv2.circle(img, pt1, 3, color, -1)
                    cv2.circle(img, pt2, 3, color, -1)

        draw_skel(p1_sub[t], (0, 255, 0)) # Green Skeleton
        draw_skel(p2_sub[t], (255, 0, 0)) # Red Skeleton
        
        frames_viz.append(img)
    
    # Save GIF
    imageio.mimsave(save_path, frames_viz, fps=fps, loop=0)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Initializing Dataset (Seq Len: {SEQ_LEN})...")
    dataset = RobotPoseMultiDataset(
        BASE_DIR, 
        view_name=VIEW_NAME, 
        seq_len=SEQ_LEN, 
        transform=None,
        debug_viz=False, 
        overwrite_cache=False
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=4)

    print(f"Starting GIF Generation... Saving to: {OUTPUT_DIR}")
    print(f"Subsampling strategy: 120Hz Data -> {TARGET_FPS}Hz GIF")
    
    processed_counts = {}
    dataset.viz_dir = OUTPUT_DIR 

    for i, batch in enumerate(tqdm(loader)):
        
        # Extract Batch Data (batch_size=1)
        images = batch['event_frames'][0]
        p2d_1  = batch['pose_2d_1'][0]
        p2d_2  = batch['pose_2d_2'][0]
        p3d_1  = batch['pose_3d_1'][0]
        p3d_2  = batch['pose_3d_2'][0]
        coll   = batch['collision'][0] # <--- Extract Collision Data
        
        robot_name = batch['robot_name'][0]
        
        count = processed_counts.get(robot_name, 0)
        if count >= SAMPLES_PER_ROBOT:
            continue
        
        processed_counts[robot_name] = count + 1
        uid = f"{robot_name}_{count}"
        
        # Generate 2D GIF (Pass collision data)
        gif_path_2d = os.path.join(OUTPUT_DIR, f"{uid}_2d.gif")
        create_2d_overlay_gif(images, p2d_1, p2d_2, coll, gif_path_2d, fps=TARGET_FPS)
        
        # Optional: Generate 3D GIF
        # dataset._viz_3d_gif(uid, p3d_1, p3d_2)
        
        if len(processed_counts) >= 20 and all(c >= SAMPLES_PER_ROBOT for c in processed_counts.values()):
            print("Generated enough samples.")
            break
            
    print("Done.")

if __name__ == "__main__":
    main()