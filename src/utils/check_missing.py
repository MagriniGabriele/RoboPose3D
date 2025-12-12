import os
import glob
from tqdm import tqdm

# --- CONFIGURATION ---
BASE_DIR = '/path/to/RobotPose/processed_data'
TARGET_VIEWS = ['exoL', 'ego1L', 'ego2L']
EXPECTED_H5_SUFFIX = '.h5'

def find_missing_h5():
    # 1. Find all scene_data.pkl files
    # Structure: BASE / {VIDEO} / {ROBOT} / data / scene_data.pkl
    print(f"Scanning for scene_data.pkl in {BASE_DIR}...")
    scene_data_paths = sorted(glob.glob(os.path.join(BASE_DIR, '*', '*', 'data', 'scene_data.pkl')))
    
    print(f"Found {len(scene_data_paths)} valid robot directories (based on scene_data.pkl).")
    
    missing_entries = []

    # 2. Iterate through each robot folder
    for pkl_path in tqdm(scene_data_paths):
        # Go up two levels from '.../data/scene_data.pkl' to get '.../{ROBOT}'
        data_dir = os.path.dirname(pkl_path)
        robot_dir = os.path.dirname(data_dir)
        
        video_name = os.path.basename(os.path.dirname(robot_dir))
        robot_name = os.path.basename(robot_dir)

        # 3. Check each target view for this robot
        for view in TARGET_VIEWS:
            # Construct the expected path: .../{ROBOT}/{VIEW}/{VIEW}_frames.h5
            h5_filename = f"{view}{EXPECTED_H5_SUFFIX}"
            h5_path = os.path.join(robot_dir, view, h5_filename)
            
            if not os.path.exists(h5_path):
                missing_entries.append(f"{video_name}/{robot_name}/{view} -> Missing {h5_filename}")

    # 4. Report results
    print(f"\n--- REPORT: Found {len(missing_entries)} missing H5 files ---")
    if len(missing_entries) > 0:
        for entry in missing_entries:
            print(entry)
        
        # Optional: Save to file
        with open("missing_h5_report.txt", "w") as f:
            f.write("\n".join(missing_entries))
        print("\n(List saved to missing_h5_report.txt)")
    else:
        print("All expected H5 files exist!")

if __name__ == "__main__":
    find_missing_h5()