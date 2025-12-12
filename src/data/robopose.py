import os
import torch
import h5py
import pickle
import numpy as np
import cv2
import glob
import shutil
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

class RobotPoseMultiDataset(Dataset):
    def __init__(self, base_dir, robot_name='all', view_name='exoL', 
                 seq_len=16, frame_step=1, sensor_resolution=(720, 1280), 
                 transform=None, debug_viz=False, overwrite_cache=False, 
                 load_frames_from_h5=False): # <--- NEW SETTING
        
        self.base_dir = base_dir
        self.view_name = view_name
        # --- NEW ATTRIBUTES ---
        self.load_frames_from_h5 = load_frames_from_h5
        self.h5_filename = f'{self.view_name}_frames.h5' if load_frames_from_h5 else f'{self.view_name}.h5'
        # ----------------------

        self.seq_len = seq_len
        self.frame_step = frame_step
        self.H, self.W = sensor_resolution
        self.transform = transform
        self.debug_viz = debug_viz
        self.window_span = (self.seq_len - 1) * self.frame_step + 1

        # Handle Robot Logic
        if robot_name == "all":
            self.target_robots = None
            cache_suffix = "all"
        elif isinstance(robot_name, str):
            self.target_robots = [robot_name]
            cache_suffix = robot_name
        else:
            self.target_robots = robot_name
            cache_suffix = "_".join(robot_name)

        # 1. FIND FILES
        self.file_list = self.get_file_list()
        if len(self.file_list) == 0:
            raise FileNotFoundError(f"No H5 files found in {base_dir} with filename {self.h5_filename}")

        # 2. INDEX CHUNKS (With Cache)
        # Unique cache filename based on configuration (now includes load_frames_from_h5 state)
        load_type_suffix = "events"
        self.cache_path = os.path.join(
            base_dir, 
            f"dataset_index_{cache_suffix}_{view_name}_{load_type_suffix}_len{seq_len}_step{frame_step}.pkl"
        )
        print(f"Using cache file: {self.cache_path}")
        
        if os.path.exists(self.cache_path) and not overwrite_cache:
            print(f"Loading cached index from {self.cache_path}...")
            with open(self.cache_path, 'rb') as f:
                self.global_windows = pickle.load(f)
        else:
            print("Cache missing or overwrite requested. Scanning files sequentially...")
            self.global_windows = self.prepare_windows_sequential()
            
            print(f"Saving index cache to {self.cache_path}...")
            with open(self.cache_path, 'wb') as f:
                pickle.dump(self.global_windows, f)
        
        print(f"\n[Dataset Ready] {len(self.global_windows)} sequences from {len(self.file_list)} videos.")
        
        if self.debug_viz:
            self.viz_dir = './tmp_viz_dataset'
            if os.path.exists(self.viz_dir): shutil.rmtree(self.viz_dir)
            os.makedirs(self.viz_dir)

    def get_file_list(self):
        print(f"Scanning directory structure for {self.h5_filename}...")
        experiments = sorted(glob.glob(os.path.join(self.base_dir, '*')))
        valid_files = []
        
        for exp_path in experiments:
            if not os.path.isdir(exp_path): continue
            
            # Check subfolders (robots)
            try:
                robots = [d for d in os.listdir(exp_path) if os.path.isdir(os.path.join(exp_path, d))]
            except OSError: continue

            for rob in robots:
                if self.target_robots and rob not in self.target_robots: continue
                
                # Check for the correct H5 file based on load_frames_from_h5 setting
                h5_path = os.path.join(exp_path, rob, self.view_name, self.h5_filename) # <--- UPDATED
                
                # Basic check
                if os.path.exists(h5_path) and "old_" not in os.path.basename(h5_path):
                    valid_files.append(h5_path)
                                
        print(f"Found {len(valid_files)} valid H5 files.")
        return sorted(valid_files)

    def prepare_windows_sequential(self):
        """ Scans files one by one (No Parallelism) """
        print(f"Indexing {len(self.file_list)} files...")
        windows = []
        
        for file_idx, h5_path in enumerate(tqdm(self.file_list)):
            try:
                with h5py.File(h5_path, 'r') as f:
                    # Fast way to get length (number of keys in root)
                    num_frames = len(f)
                
                if num_frames >= self.window_span:
                    # NOTE: Changed range step to 1 to allow overlapping sequences if desired, 
                    # but kept the original behavior (window_span) for consistency if that was intentional.
                    # Original: for start in range(0, num_frames - self.window_span + 1, self.window_span):
                    for start in range(0, num_frames - self.window_span + 1, self.frame_step):
                         windows.append((file_idx, start))
            except Exception as e:
                print(f"Error reading {h5_path}: {e}")
        
        return windows

    def _get_paths_and_names(self, file_idx):
        h5_path = self.file_list[file_idx]
        view_dir = os.path.dirname(h5_path)
        robot_dir = os.path.dirname(view_dir)
        current_robot_name = os.path.basename(robot_dir)
        data_dir = os.path.join(robot_dir, 'data')
        pkl_1 = os.path.join(data_dir, f'{current_robot_name}_1_data.pkl')
        pkl_2 = os.path.join(data_dir, f'{current_robot_name}_2_data.pkl')
        return h5_path, pkl_1, pkl_2

    def _load_robot_data(self, path):
        """ Loads pickle data. Uses standard pickle. """
        if not os.path.exists(path): return {'2d': None, '3d': None}
        try:
            with open(path, 'rb') as f: data = pickle.load(f, encoding='latin1')
        except Exception:
            # Fallback if user has joblib installed and file requires it
            try:
                import joblib
                data = joblib.load(path)
            except:
                return {'2d': None, '3d': None}

        view_data = data.get(self.view_name, {})
        res = {'2d': None, '3d': None}
        
        if 'pose2D' in view_data: res['2d'] = np.array(view_data['pose2D'], dtype=np.float32)
        elif 'pose2d' in view_data: res['2d'] = np.array(view_data['pose2d'], dtype=np.float32)
        
        if 'pose3D' in view_data: res['3d'] = np.array(view_data['pose3D'], dtype=np.float32)
        elif 'pose3d' in view_data: res['3d'] = np.array(view_data['pose3d'], dtype=np.float32)
        
        return res

    def events_to_frame(self, x, y, p):
        frame = torch.zeros((2, self.H, self.W), dtype=torch.float32)
        if len(x) == 0: return frame
        x = x.long().clamp(0, self.W - 1)
        y = y.long().clamp(0, self.H - 1)
        p = (p == 1).long()
        flat_indices = p * (self.H * self.W) + y * self.W + x
        ones = torch.ones_like(flat_indices, dtype=torch.float32)
        frame.view(-1).index_add_(0, flat_indices, ones)
        return frame

    def __len__(self):
        return len(self.global_windows)

    def __getitem__(self, idx):
        file_idx, start_frame_local = self.global_windows[idx]
        h5_path, pkl_1, pkl_2 = self._get_paths_and_names(file_idx)
        
        pose_data_1 = self._load_robot_data(pkl_1)
        pose_data_2 = self._load_robot_data(pkl_2)


        # NOTE: If loading frames directly, the shape might be (C, H, W) instead of (2, H, W) 
        # for event-based data. Assuming (2, H, W) for consistency unless stated otherwise.
        seq_event_frames = torch.zeros((self.seq_len, 2, self.H, self.W), dtype=torch.float32)
        seq_2d_1 = torch.zeros((self.seq_len, 14, 2), dtype=torch.float32)
        seq_3d_1 = torch.zeros((self.seq_len, 14, 3), dtype=torch.float32)
        seq_2d_2 = torch.zeros((self.seq_len, 14, 2), dtype=torch.float32)
        seq_3d_2 = torch.zeros((self.seq_len, 14, 3), dtype=torch.float32)
        indices_used = torch.zeros(self.seq_len, dtype=torch.long)
        
        with h5py.File(h5_path, 'r') as f:
            for i in range(self.seq_len):
                frame_abs = start_frame_local + (i * self.frame_step)
                indices_used[i] = frame_abs
                
                key = f"frame_{frame_abs}"
                if key not in f: key = f"video_{frame_abs}" # Original fallback
                
                if key in f:
                    grp = f[key]
                    
                    if self.load_frames_from_h5:
                        try:
                            frame_data = grp[:].astype(np.float32)
                            seq_event_frames[i] = torch.from_numpy(frame_data)
                        except AttributeError:
                             # If the group is NOT a dataset itself, we default to checking for 'data' key,
                             # which is common for single-array groups.
                             if 'data' in grp:
                                frame_data = grp['data'][:].astype(np.float32)
                                seq_event_frames[i] = torch.from_numpy(frame_data)
                             else:
                                print(f"Warning: Frame data not found in group {key} of {h5_path}.")
                    else:
                        # --- ORIGINAL LOGIC: Build frame from events (x, y, p) ---
                        if 'x' in grp and grp['x'].shape[0] > 0:
                            x = torch.from_numpy(grp['x'][:].astype(np.int32))
                            y = torch.from_numpy(grp['y'][:].astype(np.int32))
                            p = torch.from_numpy(grp['p'][:].astype(np.int32))
                            seq_event_frames[i] = self.events_to_frame(x, y, p)
                        # --------------------------------------------------------
                
                # Robot 1 Poses
                if pose_data_1['2d'] is not None and frame_abs < len(pose_data_1['2d']):
                    seq_2d_1[i] = torch.from_numpy(pose_data_1['2d'][frame_abs][:, :2])
                if pose_data_1['3d'] is not None and frame_abs < len(pose_data_1['3d']):
                    seq_3d_1[i] = torch.from_numpy(pose_data_1['3d'][frame_abs])

                # Robot 2 Poses
                if pose_data_2['2d'] is not None and frame_abs < len(pose_data_2['2d']):
                    seq_2d_2[i] = torch.from_numpy(pose_data_2['2d'][frame_abs][:, :2])
                if pose_data_2['3d'] is not None and frame_abs < len(pose_data_2['3d']):
                    seq_3d_2[i] = torch.from_numpy(pose_data_2['3d'][frame_abs])

        if self.debug_viz:
            self._save_debug_frames(idx, seq_event_frames, seq_2d_1, seq_2d_2)

        sample = {
            'event_frames': seq_event_frames,
            'pose_2d_1': seq_2d_1,
            'pose_3d_1': seq_3d_1,
            'pose_2d_2': seq_2d_2,
            'pose_3d_2': seq_3d_2,
            'indices': indices_used
        }
        if self.transform: sample = self.transform(sample)
        return sample

    def _save_debug_frames(self, sample_idx, frames_tensor, pose1_2d, pose2_2d):
        seq_len = frames_tensor.shape[0]
        for t in range(seq_len):
            img_vis = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            img_t = frames_tensor[t]
            # Assumes event-based data is (2, H, W) where channels are positive/negative events
            if img_t.shape[0] == 2:
                img_vis[..., 2] = np.clip(img_t[0].numpy() * 255, 0, 255).astype(np.uint8)
                img_vis[..., 1] = np.clip(img_t[1].numpy() * 255, 0, 255).astype(np.uint8)
            # Handle a generic grayscale or single channel image if frames H5 stores it that way
            elif img_t.shape[0] == 1:
                img_vis[..., 0] = img_vis[..., 1] = img_vis[..., 2] = np.clip(img_t[0].numpy() * 255, 0, 255).astype(np.uint8)
            
            p1 = pose1_2d[t].numpy()
            for x, y in p1:
                if x > 1 and y > 1 and x < self.W and y < self.H:
                    cv2.circle(img_vis, (int(x), int(y)), 4, (255, 255, 0), -1)
            p2 = pose2_2d[t].numpy()
            for x, y in p2:
                if x > 1 and y > 1 and x < self.W and y < self.H:
                    cv2.circle(img_vis, (int(x), int(y)), 4, (255, 0, 255), -1)

            fname = os.path.join(self.viz_dir, f'sample_{sample_idx}_step_{t:02d}.png')
            cv2.imwrite(fname, img_vis)

# --- USAGE ---
if __name__ == "__main__":
    BASE_DIR = '/path/to/RobotPose/processed_data'
    
    # CASE 1: Load from EVENTS (Original behavior)
    print("--- Loading from EVENTS (Original) ---")
    dataset_events = RobotPoseMultiDataset(BASE_DIR, robot_name='all', view_name='exoL', 
                                           debug_viz=True, load_frames_from_h5=False)
    
    # CASE 2: Load from PRE-RENDERED FRAMES (New fast loading behavior)
    print("--- Loading from PRE-RENDERED FRAMES ---")
    # This will look for 'exoL_frames.h5' and directly load the 'frame' dataset inside
    dataset_frames = RobotPoseMultiDataset(BASE_DIR, robot_name='all', view_name='exoL', 
                                           debug_viz=False, load_frames_from_h5=True) 
    
    loader = DataLoader(dataset_frames, batch_size=8, shuffle=True, num_workers=8)
    
    for vatch in tqdm(loader):
        event_frames = vatch['event_frames']  # Shape: (B, seq_len, 2, H, W)
        pose_3d_1 = vatch['pose_3d_1']        # Shape: (B, seq_len, 14, 3)
        pose_3d_2 = vatch['pose_3d_2']        # Shape: (B, seq_len, 14, 3)
        # Further processing...
        