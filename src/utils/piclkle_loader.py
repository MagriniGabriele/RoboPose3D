import os
import torch
import h5py
import pickle
import numpy as np
import cv2
import glob
import shutil
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# --- CONFIGURATION FROM YOUR SCRIPT ---
SKELETON_EDGES = [
    (0, 1), (0, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (0, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13)
]

class RobotPoseMultiDataset(Dataset):
    def __init__(self, base_dir, robot_name='all', view_name='exoL', 
                 seq_len=8, frame_step=1, 
                 transform=None, debug_viz=False, overwrite_cache=False):
        
        self.base_dir = base_dir
        self.view_name = view_name
        self.seq_len = seq_len
        self.frame_step = frame_step
        self.transform = transform
        self.debug_viz = debug_viz
        
        # Scale Factor (Images are 0.5x, so poses must match)
        self.SCALE_FACTOR = 0.5 
        
        self.window_span = (seq_len - 1) * frame_step + 1

        # Target robots setup
        self.target_robots = None if robot_name == 'all' else ([robot_name] if isinstance(robot_name, str) else robot_name)
        r_suffix = "all" if not self.target_robots else "_".join(self.target_robots)

        # Cache Setup
        cache_name = f"idx_{r_suffix}_{view_name}_half_l{seq_len}_s{frame_step}.pkl"
        self.cache_path = os.path.join(base_dir, cache_name)

        if os.path.exists(self.cache_path) and not overwrite_cache:
            print(f"Loading cache: {self.cache_path}")
            with open(self.cache_path, 'rb') as f:
                self.samples, self.file_paths = pickle.load(f)
        else:
            print("Indexing dataset...")
            self.samples, self.file_paths = self._build_index()
            with open(self.cache_path, 'wb') as f:
                pickle.dump((self.samples, self.file_paths), f)
        
        print(f"Dataset Ready: {len(self.samples)} sequences.")

        # Viz Setup
        if self.debug_viz:
            self.viz_dir = './check_loader_viz'
            if os.path.exists(self.viz_dir): shutil.rmtree(self.viz_dir)
            os.makedirs(self.viz_dir)
            print(f"Visualization enabled. Saving debug outputs to {self.viz_dir}")

    def _build_index(self):
        """Scans directories for _contiguous_half.h5 files."""
        file_paths = []
        samples = []
        
        experiments = sorted([d for d in glob.glob(os.path.join(self.base_dir, '*')) if os.path.isdir(d)])
        
        for exp in tqdm(experiments, desc="Indexing"):
            robots = [d for d in os.listdir(exp) if os.path.isdir(os.path.join(exp, d))]
            for rob in robots:
                if self.target_robots and rob not in self.target_robots: continue
                
                view_dir = os.path.join(exp, rob, self.view_name)
                candidates = glob.glob(os.path.join(view_dir, "*_contiguous_half.h5"))
                
                if not candidates: continue
                h5_path = candidates[0]
                
                try:
                    with h5py.File(h5_path, 'r') as f:
                        if 'images' not in f: continue
                        num_frames = f['images'].shape[0]
                except: continue

                if num_frames < self.window_span: continue

                f_idx = len(file_paths)
                file_paths.append(h5_path)

                max_start = num_frames - self.window_span
                for start in range(0, max_start + 1, self.frame_step):
                    samples.append((f_idx, start))
                    
        return samples, file_paths

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        f_idx, start_frame = self.samples[idx]
        
        h5_img_path = self.file_paths[f_idx]
        
        # Sibling Strategy: Find labels in parallel 'labels' folder
        img_dir = os.path.dirname(h5_img_path)
        robot_dir = os.path.dirname(img_dir)
        h5_lbl_path = os.path.join(robot_dir, 'labels', f'{self.view_name}.h5')

        with h5py.File(h5_img_path, 'r') as f_img, h5py.File(h5_lbl_path, 'r') as f_lbl:
            
            # Slicing
            if self.frame_step == 1:
                sl = slice(start_frame, start_frame + self.seq_len)
            else:
                sl = slice(start_frame, start_frame + (self.seq_len * self.frame_step))

            # Load Images (UINT8)
            raw_imgs = f_img['images'][sl]
            if self.frame_step > 1: raw_imgs = raw_imgs[::self.frame_step]
            seq_frames = torch.from_numpy(raw_imgs) 

            # Load Labels
            def load_slice(key):
                if key in f_lbl:
                    data = f_lbl[key][sl]
                    if self.frame_step > 1: data = data[::self.frame_step]
                    return torch.from_numpy(data)
                return torch.zeros((self.seq_len, 14, 3)) # Dummy backup

            p2d_1 = load_slice('pose1_2d')
            p3d_1 = load_slice('pose1_3d')
            p2d_2 = load_slice('pose2_2d')
            p3d_2 = load_slice('pose2_3d')
            coll  = load_slice('collision')

        # Scaling 2D only
        p2d_1 = p2d_1 * self.SCALE_FACTOR
        p2d_2 = p2d_2 * self.SCALE_FACTOR
        
        # VISUALIZATION
        if self.debug_viz and idx % 100 == 0: 
            print(f"Generating viz for sample {idx}...")
            self._viz_2d(idx, seq_frames, p2d_1, p2d_2)
            self._viz_3d_gif(idx, p3d_1, p3d_2)

        sample = {
            'event_frames': seq_frames,
            'pose_2d_1': p2d_1,
            'pose_3d_1': p3d_1,
            'pose_2d_2': p2d_2,
            'pose_3d_2': p3d_2,
            'collision': coll
        }
        
        return self.transform(sample) if self.transform else sample

    def _viz_2d(self, idx, frames, p1, p2):
        """ Draws 2D poses on images """
        for t in range(min(3, len(frames))): 
            img = frames[t].permute(1, 2, 0).numpy().copy()
            # If BGR/RGB issues occur, swap channels here:
            # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            def draw_pose(img, pose, color):
                if pose.sum() == 0: return
                for point in pose:
                    x, y = int(point[0]), int(point[1])
                    if x > 0 and y > 0:
                        cv2.circle(img, (x, y), 3, color, -1)

            draw_pose(img, p1[t], (0, 255, 0)) # Green
            draw_pose(img, p2[t], (0, 0, 255)) # Red (BGR for OpenCV)
            
            cv2.imwrite(os.path.join(self.viz_dir, f'sample_{idx}_t{t}.jpg'), img)

    def _viz_3d_gif(self, idx, p3d_1, p3d_2):
        """ 
        Creates an animated GIF of the 3D poses using YOUR specific logic.
        """
        # 1. Convert to Numpy
        pose_data1 = p3d_1.numpy() # (Seq, 14, 3)
        pose_data2 = p3d_2.numpy()
        
        # 2. APPLY AXIS SWAP (As per your script)
        # Swap columns: [X, Y, Z] -> [X, Z, Y] 
        pose_data1 = pose_data1[:, :, [0, 2, 1]]
        pose_data2 = pose_data2[:, :, [0, 2, 1]]

        N_frames = pose_data1.shape[0]
        
        fig = plt.figure(figsize=(10, 8))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0) 
        ax = fig.add_subplot(111, projection='3d')
        
        # Combine to find bounds
        combined = np.concatenate((pose_data1, pose_data2), axis=1)
        min_x, max_x = np.min(combined[..., 0]), np.max(combined[..., 0])
        min_y, max_y = np.min(combined[..., 1]), np.max(combined[..., 1])
        min_z, max_z = np.min(combined[..., 2]), np.max(combined[..., 2])
        
        # Add padding
        pad = 0.1 * max(max_x - min_x, max_y - min_y, max_z - min_z)
        if pad == 0: pad = 1.0 # Handle empty data case
        
        ax.set_xlim(min_x - pad, max_x + pad)
        ax.set_ylim(min_y - pad, max_y + pad)
        ax.set_zlim(min_z - pad, max_z + pad)
        
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        
        # Init plots
        # Robot 1 (Red)
        scat1 = ax.scatter(pose_data1[0, :, 0], pose_data1[0, :, 1], pose_data1[0, :, 2], c='red', s=50)
        lines1 = [ax.plot([], [], [], c='darkred', linewidth=2)[0] for _ in SKELETON_EDGES]

        # Robot 2 (Blue)
        scat2 = ax.scatter(pose_data2[0, :, 0], pose_data2[0, :, 1], pose_data2[0, :, 2], c='blue', s=50)
        lines2 = [ax.plot([], [], [], c='darkblue', linewidth=2)[0] for _ in SKELETON_EDGES]
        
        # Fixed View Angle (Your preference)
        ax.view_init(elev=15, azim=120) 
        
        def update(frame):
            # Robot 1
            curr1 = pose_data1[frame]
            scat1._offsets3d = (curr1[:, 0], curr1[:, 1], curr1[:, 2])
            for i, (u, v) in enumerate(SKELETON_EDGES):
                lines1[i].set_data([curr1[u, 0], curr1[v, 0]], [curr1[u, 1], curr1[v, 1]])
                lines1[i].set_3d_properties([curr1[u, 2], curr1[v, 2]])
            
            # Robot 2
            curr2 = pose_data2[frame]
            scat2._offsets3d = (curr2[:, 0], curr2[:, 1], curr2[:, 2])
            for i, (u, v) in enumerate(SKELETON_EDGES):
                lines2[i].set_data([curr2[u, 0], curr2[v, 0]], [curr2[u, 1], curr2[v, 1]])
                lines2[i].set_3d_properties([curr2[u, 2], curr2[v, 2]])
            
            ax.set_title(f"Sample {idx} | Frame {frame}")
            return scat1, scat2, *lines1, *lines2

        ani = FuncAnimation(fig, update, frames=N_frames, interval=200, blit=False)
        
        gif_path = os.path.join(self.viz_dir, f'sample_{idx}_3d.gif')
        # Using PillowWriter is safer for servers than FFMpegWriter
        writer = PillowWriter(fps=5) 
        ani.save(gif_path, writer=writer)
        plt.close(fig)
        print(f"Saved 3D GIF: {gif_path}")

# --- TEST BLOCK ---
if __name__ == "__main__":
    BASE_DIR = '/home/gmagrini/datasets/RoboPose/'
    
    # Initialize with debug_viz=True
    dataset = RobotPoseMultiDataset(
        BASE_DIR, 
        robot_name='all', 
        view_name='exoL', 
        debug_viz=True,      # <--- Triggers viz
        overwrite_cache=True
    )
    
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0) # 0 workers for safe plotting
    
    print("Fetching batch to trigger viz...")
    for i, batch in enumerate(loader):
        # Just run one batch
        break
    
    print(f"\n✅ Check '{dataset.viz_dir}' for JPGs and GIFs!")