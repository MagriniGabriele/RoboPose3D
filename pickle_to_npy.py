import os
import numpy as np
import glob
import pickle
import joblib
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_DIR = '/path/to/RobotPose/processed_data'
TARGET_VIEWS = ['exoL', 'ego1L', 'ego2L']

# --- HELPER FUNCTIONS ---

def load_pickle_safe(path):
    """Loads a pickle file using joblib or standard pickle with latin1 encoding."""
    if not os.path.exists(path):
        return None
    try:
        # Try joblib first (faster for large numpy arrays)
        return joblib.load(path)
    except Exception:
        try:
            # Fallback to standard pickle
            with open(path, 'rb') as f:
                return pickle.load(f, encoding='latin1')
        except Exception as e:
            print(f"[Warning] Failed to load {path}: {e}")
            return None

def get_robot_pose_data(pkl_data, view_name):
    """Extracts 2D and 3D arrays for a specific view from the raw pickle data."""
    if pkl_data is None:
        return None, None

    # Access the specific view dictionary
    view_data = pkl_data.get(view_name, {})
    
    # Extract 2D Poses
    pose_2d = None
    if 'pose2D' in view_data:
        pose_2d = np.array(view_data['pose2D'], dtype=np.float32)
    elif 'pose2d' in view_data:
        pose_2d = np.array(view_data['pose2d'], dtype=np.float32)
    
    # Extract 3D Poses
    pose_3d = None
    if 'pose3D' in view_data:
        pose_3d = np.array(view_data['pose3D'], dtype=np.float32)
    elif 'pose3d' in view_data:
        pose_3d = np.array(view_data['pose3d'], dtype=np.float32)
        
    return pose_2d, pose_3d

def convert_collision(pkl_path):
    """Applies the specific user logic to convert collision data."""
    if not os.path.exists(pkl_path):
        return None
    try:
        a = joblib.load(pkl_path)
        # User provided logic: 0 if len(x)!=0 else 1
        b = [0 if len(x) != 0 else 1 for x in a]
        return np.array(b, dtype=bool) # Saving as bool is more efficient
    except Exception as e:
        print(f"[Warning] Error reading collision file {pkl_path}: {e}")
        return None

def process_dataset():
    # 1. Discover Experiment directories
    experiments = sorted(glob.glob(os.path.join(BASE_DIR, '*')))
    
    for exp_path in tqdm(experiments, desc="Processing Experiments"):
        if not os.path.isdir(exp_path): continue
        
        # 2. Discover Robots in Experiment
        robot_dirs = [d for d in glob.glob(os.path.join(exp_path, '*')) if os.path.isdir(d)]
        
        for robot_dir in robot_dirs:
            robot_name = os.path.basename(robot_dir)
            data_dir = os.path.join(robot_dir, 'data')
            
            if not os.path.exists(data_dir):
                continue

            # --- A. Load Raw Data (Once per Robot) ---
            pkl_1_path = os.path.join(data_dir, f'{robot_name}_1_data.pkl')
            pkl_2_path = os.path.join(data_dir, f'{robot_name}_2_data.pkl')
            
            # Find collision file: heuristic looks for 'collision' in filename inside data folder
            collision_candidates = glob.glob(os.path.join(data_dir, '*collision*.pkl'))
            if not collision_candidates:
                # Fallback: look for 'labels.pkl' or similar if specific naming is known
                collision_candidates = glob.glob(os.path.join(data_dir, '*label*.pkl'))
            
            collision_path = collision_candidates[0] if collision_candidates else None
            
            # Load Data into Memory
            data_r1 = load_pickle_safe(pkl_1_path)
            data_r2 = load_pickle_safe(pkl_2_path)
            
            collision_arr = None
            if collision_path:
                collision_arr = convert_collision(collision_path)
            else:
                # If no collision file found, we can't generate the specific format requested
                # or we fill with False. Warning printed for now.
                print(f"Skipping {robot_name}: No collision file found in {data_dir}")
                continue

            # --- B. Process Each View ---
            for view in TARGET_VIEWS:
                view_dir = os.path.join(robot_dir, view)
                if not os.path.exists(view_dir):
                    continue
                
                # Get poses specific to this view
                r1_2d, r1_3d = get_robot_pose_data(data_r1, view)
                r2_2d, r2_3d = get_robot_pose_data(data_r2, view)
                
                # Determine the common length (min length of available data)
                lengths = [len(x) for x in [r1_2d, r1_3d, r2_2d, r2_3d, collision_arr] if x is not None]
                if not lengths:
                    continue
                num_frames = min(lengths)

                # --- C. Build the Dictionary ---
                # We create the "dict of frames" structure requested
                consolidated_dict = {}
                
                for i in range(num_frames):
                    frame_key = f"frame_{i:06d}"
                    
                    entry = {
                        'pose_1_2d': r1_2d[i] if r1_2d is not None else None,
                        'pose_1_3d': r1_3d[i] if r1_3d is not None else None,
                        'pose_2_2d': r2_2d[i] if r2_2d is not None else None,
                        'pose_2_3d': r2_3d[i] if r2_3d is not None else None,
                        'collision': collision_arr[i] if collision_arr is not None else False
                    }
                    consolidated_dict[frame_key] = entry
                
                # --- D. Save to Disk ---
                output_path = os.path.join(view_dir, 'pose_data.npy')
                np.save(output_path, consolidated_dict)
                print(f"Saved {output_path} ({num_frames} frames)")

if __name__ == "__main__":
    process_dataset()
    print("\n✅ Conversion complete.")