import os
import glob
import h5py
import numpy as np
import joblib
import pickle
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_DIR = '/seidenas/datasets/RobotPose/processed_data'
TARGET_VIEWS = ['exoL', 'ego1L', 'ego2L']

def load_pickle_safe(path):
    """Robust pickle loader."""
    if not os.path.exists(path): return None
    try:
        return joblib.load(path)
    except:
        try:
            with open(path, 'rb') as f:
                return pickle.load(f, encoding='latin1')
        except Exception as e:
            # print(f"Failed to load {path}: {e}")
            return None

def get_poses(pkl_data, view_name):
    """Extracts poses for a specific view."""
    if pkl_data is None: return None, None
    view_data = pkl_data.get(view_name, {})
    
    # Try common keys
    p2d = view_data.get('pose2D', view_data.get('pose2d', None))
    p3d = view_data.get('pose3D', view_data.get('pose3d', None))
    
    if p2d is not None: p2d = np.array(p2d, dtype=np.float32)
    if p3d is not None: p3d = np.array(p3d, dtype=np.float32)
    
    return p2d, p3d

def process_labels_sibling():
    # 1. Identify Robot Directories
    # A directory is a "Robot" dir if it contains a 'data' folder
    print("Scanning for Robot directories...")
    robot_dirs = []
    
    # Efficient scan: Look for 'data' folders and take their parent
    for data_path in glob.glob(os.path.join(BASE_DIR, '*', '*', 'data')):
        robot_dirs.append(os.path.dirname(data_path))

    print(f"Found {len(robot_dirs)} robot directories.")

    for robot_dir in tqdm(robot_dirs):
        data_dir = os.path.join(robot_dir, 'data')
        
        # 2. Prepare Labels Output Directory
        labels_dir = os.path.join(robot_dir, 'labels')
        if not os.path.exists(labels_dir):
            os.makedirs(labels_dir)

        # 3. Load Pickles (Once per Robot)
        robot_name = os.path.basename(robot_dir)
        p1_path = os.path.join(data_dir, f'{robot_name}_1_data.pkl')
        p2_path = os.path.join(data_dir, f'{robot_name}_2_data.pkl')
        
        # Find collision file
        col_cands = glob.glob(os.path.join(data_dir, '*collision*.pkl'))
        if not col_cands: col_cands = glob.glob(os.path.join(data_dir, '*label*.pkl'))
        col_path = col_cands[0] if col_cands else None
        
        d1 = load_pickle_safe(p1_path)
        d2 = load_pickle_safe(p2_path)
        
        # Process Collision (Shared across all views)
        col_arr = None
        if col_path:
            raw_col = load_pickle_safe(col_path)
            if raw_col is not None:
                # User Logic: 0 if len!=0 else 1 (Collision=1, Safe=0 ?) 
                # OR is it Safe=0, Collision=1? 
                # Your code: 0 if len(x)!=0 else 1. 
                # Assuming empty list [] means no contact? 
                col_list = [0 if len(x) != 0 else 1 for x in raw_col]
                col_arr = np.array(col_list, dtype=np.uint8)

        # 4. Generate H5 for each View
        for view_name in TARGET_VIEWS:
            # Output: .../labels/exoL.h5
            out_h5 = os.path.join(labels_dir, f'{view_name}.h5')
            
            # Skip if exists
            if os.path.exists(out_h5): continue
            
            # Extract View Data
            r1_2d, r1_3d = get_poses(d1, view_name)
            r2_2d, r2_3d = get_poses(d2, view_name)
            
            # Sync Lengths
            valid_arrays = [x for x in [r1_2d, r1_3d, r2_2d, r2_3d, col_arr] if x is not None]
            if not valid_arrays: 
                # If no data for this view (e.g. ego2L missing), skip
                continue
                
            N = min(len(x) for x in valid_arrays)
            
            # Save
            with h5py.File(out_h5, 'w') as f:
                if r1_2d is not None: f.create_dataset('pose1_2d', data=r1_2d[:N], compression='lzf')
                if r1_3d is not None: f.create_dataset('pose1_3d', data=r1_3d[:N], compression='lzf')
                if r2_2d is not None: f.create_dataset('pose2_2d', data=r2_2d[:N], compression='lzf')
                if r2_3d is not None: f.create_dataset('pose2_3d', data=r2_3d[:N], compression='lzf')
                if col_arr is not None: f.create_dataset('collision', data=col_arr[:N], dtype='uint8')
                
                f.attrs['view'] = view_name
                f.attrs['orig_len'] = N

if __name__ == "__main__":
    process_labels_sibling()