# Save this in a separate file, e.g., verify_poses.py
import os
import numpy as np
import glob
import pickle
import shutil
from tqdm import tqdm
import joblib

# --- CONFIGURATION (Must match the paths from the preparation script) ---
BASE_DIR = '/path/to/RobotPose/processed_data'
POSE_PKL_TEMPLATE = '{robot_name}_{idx}_data.pkl'       
# The new NPY format: {robot_name}_{idx}_{view_name}_pose_data.npy
NPY_PATTERN = '*{view_name}_pose_data.npy'
# ---------------------

def _load_robot_data_pkl(path, view_name):
    """ Re-implemented for safety in a separate file. """
    if not os.path.exists(path): return {'2d': None, '3d': None}
    try:
        with open(path, 'rb') as f: data = pickle.load(f, encoding='latin1') 
    except Exception:
        try:
            data = joblib.load(path)
        except:
            return {'2d': None, '3d': None}

    view_data = data.get(view_name, {}) 
    res = {'2d': None, '3d': None}
    
    if 'pose2D' in view_data: res['2d'] = np.array(view_data['pose2D'], dtype=np.float32)
    elif 'pose2d' in view_data: res['2d'] = np.array(view_data['pose2d'], dtype=np.float32)
    
    if 'pose3D' in view_data: res['3d'] = np.array(view_data['pose3D'], dtype=np.float32)
    elif 'pose3d' in view_data: res['3d'] = np.array(view_data['pose3d'], dtype=np.float32)
    
    return res

def verify_pose_files():
    """ Verifies the NPY pose data against the original PKL source. """
    
    # 1. Find all generated NPY files
    all_npy_files = sorted(glob.glob(os.path.join(BASE_DIR, '*','*' ,'data', '*_pose_data.npy')))
    
    if not all_npy_files:
        print("🛑 No NPY pose files found to verify. Run the preparation script first.")
        return

    failed_files = []

    for npy_path in tqdm(all_npy_files, desc="Verifying NPY Pose Files"):
        try:
            # 2. Extract metadata from NPY filename (e.g., robot_1_exoL_pose_data.npy)
            filename = os.path.basename(npy_path)
            parts = filename.split('_')
            robot_name = parts[0]
            robot_idx = parts[1]
            view_name = parts[2]
            
            data_dir = os.path.dirname(npy_path)
            
            # 3. Construct the path to the original PKL file
            pkl_name = POSE_PKL_TEMPLATE.format(robot_name=robot_name, idx=robot_idx)
            pkl_path = os.path.join(data_dir, pkl_name)
            
            # 4. Load both files
            npy_data = np.load(npy_path, allow_pickle=True).item()
            pkl_data = _load_robot_data_pkl(pkl_path, view_name)
            
            # 5. Comparison Logic
            is_valid = True
            
            for key in ['2d', '3d']:
                npy_arr = npy_data.get(key)
                pkl_arr = pkl_data.get(key)

                if (npy_arr is None) and (pkl_arr is None):
                    continue
                
                # Check for mismatch in presence
                if (npy_arr is None) != (pkl_arr is None):
                    print(f"\n❌ Mismatch: {key} data existence differs between PKL and NPY for {filename}.")
                    is_valid = False
                    break
                    
                # Check for shape and content
                if npy_arr.shape != pkl_arr.shape:
                    print(f"\n❌ Mismatch: {key} shape mismatch for {filename}: NPY {npy_arr.shape} != PKL {pkl_arr.shape}.")
                    is_valid = False
                    break
                
                # Use numpy's check for array equality with tolerance for floating point numbers
                if not np.allclose(npy_arr, pkl_arr):
                    print(f"\n❌ Mismatch: {key} content differs for {filename} beyond tolerance.")
                    is_valid = False
                    break

            if not is_valid:
                failed_files.append(filename)
            
        except Exception as e:
            print(f"\n🚨 Error verifying {filename}: {e}")
            failed_files.append(filename)

    print("\n" + "="*50)
    if failed_files:
        print(f"🛑 Verification FAILED for {len(failed_files)} files:")
        for name in failed_files:
            print(f"  - {name}")
    else:
        print("✅ All NPY pose files verified successfully against PKL source.")
    print("="*50)

# --- Execute Verification Script ---
if __name__ == "__main__":
    verify_pose_files()