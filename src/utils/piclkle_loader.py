import pickle
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from typing import Any, List, Tuple

# --- Configuration ---
# NOTE: Replace 'robot_folder' and robot names with your actual paths/names
ROBOT_FOLDER = "/path/to/RobotPose/processed_data/G019T001A005R003/icub" 
ROBOT_NAME_1 = "icub"
ROBOT_NAME_2 = "icub" # Assuming robot2 is 'nao' based on your script example
CAMERA_MODE = "exoL" # Use the camera mode you want to visualize (e.g., 'exoR', 'exoL')

FILE_PATH_1 = f"{ROBOT_FOLDER}/data/{ROBOT_NAME_1}_1_data.pkl"
FILE_PATH_2 = f"{ROBOT_FOLDER}/data/{ROBOT_NAME_2}_2_data.pkl"

OUTPUT_FILENAME = 'multi_robot_pose_animation.mp4'
FPS = 120

# --- CORRECTED SKELETON EDGES (14 joints: 0-13) ---
SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (0, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13)
]

# --- Essential Data Loader ---
def load_data_essential(file_path: str) -> Any:
    # Use joblib as confirmed working for this dataset's serialization
    try:
        return joblib.load(file_path)
    except Exception as e:
        # Fallback in case joblib fails or protocol issues persist
        with open(file_path, 'rb') as f:
            return pickle.load(f, encoding='latin1')

# --- Visualization Function (Modified to plot two robots) ---
def visualize_two_robots(pose_data1: np.ndarray, pose_data2: np.ndarray, edges: List[Tuple[int, int]], output_file: str, fps: int, view_key: str):
    
    # Use the max frames between the two robots
    N_frames = min(pose_data1.shape[0], pose_data2.shape[0]) 
    
    fig = plt.figure(figsize=(12, 10))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0) 
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f'Multi-Robot 3D Pose ({view_key})')

    # --- Combine data to determine plot bounds ---
    combined_data = np.concatenate((pose_data1, pose_data2), axis=1)

    min_x, max_x = np.min(combined_data[..., 0]), np.max(combined_data[..., 0])
    min_y, max_y = np.min(combined_data[..., 1]), np.max(combined_data[..., 1])
    min_z, max_z = np.min(combined_data[..., 2]), np.max(combined_data[..., 2])
    padding = 0.1 * max(max_x - min_x, max_y - min_y, max_z - min_z)
    
    ax.set_xlim(min_x - padding, max_x + padding)
    ax.set_ylim(min_y - padding, max_y + padding)
    ax.set_zlim(min_z - padding, max_z + padding)
    
    ax.set_xlabel('X'), ax.set_ylabel('Y'), ax.set_zlabel('Z')
    
    # Initialize plot elements for Robot 1 (Red)
    scat1 = ax.scatter(pose_data1[0, :, 0], pose_data1[0, :, 1], pose_data1[0, :, 2], c='red', marker='o', s=50)
    lines1 = [ax.plot([0, 0], [0, 0], [0, 0], c='darkred', linewidth=2)[0] for _ in edges]

    # Initialize plot elements for Robot 2 (Blue)
    scat2 = ax.scatter(pose_data2[0, :, 0], pose_data2[0, :, 1], pose_data2[0, :, 2], c='blue', marker='o', s=50)
    lines2 = [ax.plot([0, 0], [0, 0], [0, 0], c='darkblue', linewidth=2)[0] for _ in edges]
    
    # Set a fixed view angle for better visualization
    ax.view_init(elev=15, azim=120) 
    
    def update_frame(frame_index):
        current_pose1 = pose_data1[frame_index]
        current_pose2 = pose_data2[frame_index]
        
        # --- Update Robot 1 ---
        scat1._offsets3d = (current_pose1[:, 0], current_pose1[:, 1], current_pose1[:, 2])
        for i, (p1_idx, p2_idx) in enumerate(edges):
            p1, p2 = current_pose1[p1_idx], current_pose1[p2_idx]
            lines1[i].set_data([p1[0], p2[0]], [p1[1], p2[1]])
            lines1[i].set_3d_properties([p1[2], p2[2]])

        # --- Update Robot 2 ---
        scat2._offsets3d = (current_pose2[:, 0], current_pose2[:, 1], current_pose2[:, 2])
        for i, (p1_idx, p2_idx) in enumerate(edges):
            p1, p2 = current_pose2[p1_idx], current_pose2[p2_idx]
            lines2[i].set_data([p1[0], p2[0]], [p1[1], p2[1]])
            lines2[i].set_3d_properties([p1[2], p2[2]])

        ax.set_title(f'Multi-Robot Pose (Frame {frame_index}/{N_frames})')
        return scat1, scat2, *lines1, *lines2

    # Create and Save Animation
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    ani = FuncAnimation(fig, update_frame, frames=N_frames, interval=1000/fps, blit=False, repeat=True)
    
    print(f"\n🎥 Starting rendering. Saving to {output_file}...")
    ani.save(output_file, writer=writer)
    print(f"✅ Animation saved successfully as: {output_file}")


# --- Main Execution ---
if __name__ == '__main__':
    
    data1 = load_data_essential(FILE_PATH_1)
    data2 = load_data_essential(FILE_PATH_2)
    
    pose1_list = data1[CAMERA_MODE].get("pose3D")
    pose2_list = data2[CAMERA_MODE].get("pose3D")

    if pose1_list is not None and pose2_list is not None:
        pose1_array = np.array(pose1_list, dtype=np.float32)
        pose2_array = np.array(pose2_list, dtype=np.float32)
        
        # --- AXIS SWAP (The most common fix for Z-Up plots from Z-Forward data) ---
        # The data is already in the camera frame, where Z is depth.
        # Swap columns: [X, Y, Z] -> [X, Z, Y] to make Y the depth axis and Z the vertical axis.
        pose1_final = pose1_array[:, :, [0, 2, 1]] 
        pose2_final = pose2_array[:, :, [0, 2, 1]] 
        
        # If the robot is still upside down, uncomment the next lines
        # pose1_final[:, :, 2] = -pose1_final[:, :, 2]
        # pose2_final[:, :, 2] = -pose2_final[:, :, 2]

        if pose1_final.ndim == 3 and pose2_final.ndim == 3:
            visualize_two_robots(pose1_final, pose2_final, SKELETON_EDGES, OUTPUT_FILENAME, FPS, CAMERA_MODE)
        else:
            print("Error: Extracted pose arrays do not have the expected (N_frames, N_joints, 3) shape.")
    else:
        print(f"Error: Could not find 'pose3D_total' data for both robots in the '{CAMERA_MODE}' view.")