import os
import h5py
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

# requirements: torch numpy h5py tqdm matplotlib
# prima di lanciare lo script: export HDF5_PLUGIN_PATH=/andromeda/personal/ecappelli/miniconda3/envs/CMDA/lib/python3.7/site-packages/hdf5plugin/plugins

def plot_events(x, y, p, width, height, output_path=None):
    fig = plt.figure(figsize=(10, 8))
    pos_mask = (p == 1)
    neg_mask = (p == 0)
    plt.scatter(x[neg_mask], y[neg_mask], c='blue', s=1)
    plt.scatter(x[pos_mask], y[pos_mask], c='red', s=1)
    plt.xlim(0, width)
    plt.ylim(0, height)
    plt.gca().invert_yaxis()
    plt.title('Visualizzazione degli Eventi Rettificati')
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close(fig)

def plot_voxel_grayscale(voxel_grid, output_path):
    if isinstance(voxel_grid, torch.Tensor):
        voxel_grid = voxel_grid.cpu().numpy()
    if voxel_grid.ndim > 2 and voxel_grid.shape[0] > 1:
        voxel_grid = np.sum(voxel_grid, axis=0)
    voxel_grid = np.squeeze(voxel_grid)
    fig, ax = plt.subplots(figsize=(10, 8))
    vmax = np.percentile(voxel_grid, 99)
    vmin = np.percentile(voxel_grid, 1)
    ax.imshow(voxel_grid, cmap='gray', vmin=vmin, vmax=vmax)
    ax.axis('off')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0)
    plt.close(fig)

def events_to_voxel_grid_vectorized(time, x, y, pol, width, height, num_bins):
    assert x.shape == y.shape == pol.shape == time.shape and x.ndim == 1
    voxel_grid = torch.zeros((num_bins, height, width), dtype=torch.float)
    if len(time) == 0:
        return voxel_grid
    with torch.no_grad():
        C, H, W = voxel_grid.shape
        time_duration = time[-1] - time[0]
        t_norm = (C - 1) * (time - time[0]) / time_duration if time_duration > 0 else torch.zeros_like(time)
        x0, y0, t0 = x.floor(), y.floor(), t_norm.floor()
        w_x1, w_y1, w_t1 = x - x0, y - y0, t_norm - t0
        w_x0, w_y0, w_t0 = 1 - w_x1, 1 - w_y1, 1 - w_t1
        value = 2 * pol - 1
        for t_idx, w_t in [(t0, w_t0), (t0 + 1, w_t1)]:
            for y_idx, w_y in [(y0, w_y0), (y0 + 1, w_y1)]:
                for x_idx, w_x in [(x0, w_x0), (x0 + 1, w_x1)]:
                    weights = w_t * w_y * w_x * value
                    mask = (x_idx >= 0) & (x_idx < W) & (y_idx >= 0) & (y_idx < H) & (t_idx >= 0) & (t_idx < C)
                    indices = (t_idx[mask].long() * H * W + y_idx[mask].long() * W + x_idx[mask].long())
                    voxel_grid.view(-1).index_add_(0, indices, weights[mask])
    return voxel_grid


def process_segment(segment_path, config):
    print(f"Elaborazione del segmento: {os.path.basename(segment_path)}")
    events_left_path = os.path.join(segment_path, 'events', 'left')
    events_h5_path = os.path.join(events_left_path, 'events.h5')
    rectify_map_path = os.path.join(events_left_path, 'rectify_map.h5')
    timestamps_path = os.path.join(segment_path, 'images', 'timestamps.txt')
    output_dir = os.path.join(segment_path, 'events', 'events_vg_left')
    os.makedirs(output_dir, exist_ok=True)

    if not all(os.path.exists(p) for p in [events_h5_path, rectify_map_path, timestamps_path]):
        print(f"File mancanti nel segmento: {os.path.basename(segment_path)}. Salto.")
        return

    try:
        with h5py.File(events_h5_path, 'r') as f_events:
            events_t = f_events['events']['t'][:]
            events_x = f_events['events']['x'][:]
            events_y = f_events['events']['y'][:]
            events_p = f_events['events']['p'][:]
        
        with h5py.File(rectify_map_path, 'r') as f_rectify:
            rectify_map = f_rectify['rectify_map'][:]
            
        rgb_timestamps_us = np.loadtxt(timestamps_path, dtype=np.int64)
        
        rgb_timestamps = rgb_timestamps_us

        offset = events_t[0] - rgb_timestamps[0]
        rgb_timestamps += offset
        
        print(f"Generazione Voxel Grids per {len(rgb_timestamps) - 1} intervalli di tempo...")
        
        for i in tqdm(range(len(rgb_timestamps) - 1), desc="Elaborazione Intervalli RGB"):
            output_file_path = os.path.join(output_dir, f'{i+1:06d}.npz')
            
            if os.path.exists(output_file_path):
                continue

            t_start, t_end = rgb_timestamps[i], rgb_timestamps[i+1]
            start_idx = np.searchsorted(events_t, t_start, side='left')
            end_idx = np.searchsorted(events_t, t_end, side='left')

            if start_idx >= end_idx:
                continue
            
            chunk_t = events_t[start_idx:end_idx]
            chunk_x = events_x[start_idx:end_idx]
            chunk_y = events_y[start_idx:end_idx]
            chunk_p = events_p[start_idx:end_idx]
            
            xy_rect = rectify_map[chunk_y, chunk_x]
            
            voxel_grid = events_to_voxel_grid_vectorized(
                torch.from_numpy(chunk_t.astype(np.float32)),
                torch.from_numpy(xy_rect[:, 0].astype(np.float32)),
                torch.from_numpy(xy_rect[:, 1].astype(np.float32)),
                torch.from_numpy(chunk_p.astype(np.float32)),
                config['width'], config['height'], config['num_bins']
            )
            
            voxel_grid = voxel_grid.numpy()
            voxel_grid = np.sum(voxel_grid, axis=0)  # (480, 640)
            voxel_grid = voxel_grid.reshape(1, 1, config['height'], config['width']) # (1, 1, 480, 640)
            
            np.savez_compressed(output_file_path, voxel_grid=voxel_grid)
            
            # if i%10 == 0:
            #     plot_voxel_grayscale(voxel_grid, os.path.join(output_dir, f'voxel_grayscale_{i+1:06d}.png'))

        print(f"\nSalvataggio completato in: {output_dir}")
        
    except Exception as e:
        import traceback
        print(f"Errore durante l'elaborazione di {os.path.basename(segment_path)}: {e}")
        traceback.print_exc()


def main(train_dir, config):
    print(f"Avvio elaborazione della cartella: {train_dir}")
    # segment_names = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    segment_names = ['zurich_city_02_d', 'zurich_city_01_e', 'zurich_city_01_a']
    if not segment_names:
        print("Nessun segmento trovato nella cartella specificata.")
        return

    for segment_name in segment_names:
        segment_path = os.path.join(train_dir, segment_name)
        process_segment(segment_path, config)

if __name__ == '__main__':
    TRAIN_DIR = "/path/to/DSEC/train"
    CONFIG = {'width': 640, 'height': 480, 'num_bins': 15}
    
    if not os.path.isdir(TRAIN_DIR):
        print(f"ERRORE: La cartella specificata non esiste: {TRAIN_DIR}")
    else:
        main(TRAIN_DIR, CONFIG)