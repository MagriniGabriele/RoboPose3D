import random
from mmcv import Config
import torch

import numpy as np
import cv2
import os



def get_dataset(name, split="train", modality='rgb', domain='day', config=None):

    # assert domain in ['day', 'night'] unless cityscapes_adverse
    if name != 'cityscapes_adverse':
        assert domain in ['day', 'night'], f"Invalid domain '{domain}' for dataset '{name}'."

    DATASET_REGISTRY = {
        'RoboPose3D': True,
    }

    if name not in DATASET_REGISTRY:
        raise ValueError(f"Dataset '{name}' not found. Available datasets: {list(DATASET_REGISTRY.keys())}")

    ### RoboPose3D Dataset ###
    if name == "RoboPose3D":
        dataset = RoboPose3DDataset(split=split, modality=modality, domain=domain, config=config)

    return dataset





if __name__ == "__main__":
    print("Demonstrating the dataset factory.")

    dataset_name = "darkzurich" #cityscapes,dsec,darkzurich,dsec_night
    split = "val"
    modality = "rgb"  # "rgb", "event", "both"
    dataset = get_dataset(name=dataset_name, split=split, modality=modality)
    print(f"Created {dataset_name} dataset with {len(dataset)} samples for split '{split}'.")

    sample = dataset[random.randint(0, len(dataset)-1)]

    if split == 'train':
        print("Sample keys:", sample.keys())
        print("Image shape:", (sample['img_rgb'].data.shape))
        print("Label shape:", (sample['gt_semantic_seg'].data.shape))
        print("Event shape:", (sample['img_event'].data.shape))

        # plot overlaid image
        import matplotlib.pyplot as plt
        img_rgb = sample['img_rgb'].data.numpy().transpose(1, 2, 0)
        img_event = sample['img_event'].data.numpy().transpose(1, 2, 0)
        ground_truth = sample['gt_semantic_seg'].data.numpy().transpose(1, 2, 0)
    else:
        print("Sample keys:", sample.keys())
        print("Image shape:", (sample['img_rgb'][0].shape))
        print("Label shape:", (sample['gt_semantic_seg'][0].shape))
        print("Event shape:", (sample['img_event'][0].shape))

        # plot overlaid image
        import matplotlib.pyplot as plt
        img_rgb = sample['img_rgb'][0].numpy().transpose(1, 2, 0)
        img_event = sample['img_event'][0].numpy().transpose(1, 2, 0)
        ground_truth = sample['gt_semantic_seg'][0].numpy().transpose(1, 2, 0)

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    mean = np.array(mean) / 255.0   # scale mean to [0, 1]
    std = np.array(std) / 255.0     # scale std to [0, 1]

    img_event = (img_event * std) + mean  # denormalize
    img_event = np.clip(img_event, 0, 1)
    img_event_color = (img_event * 255).astype(np.uint8)

    img_rgb = (img_rgb * std) + mean  # denormalize
    img_rgb = np.clip(img_rgb, 0, 1)
    img_rgb_color = (img_rgb * 255).astype(np.uint8)

    # save images
    os.makedirs("output", exist_ok=True)
    cv2.imwrite("output/sample_rgb.png", img_rgb_color)
    cv2.imwrite("output/sample_event.png", img_event_color)

    # overlay images
    overlaid = cv2.addWeighted(img_rgb_color, 0.5, img_event_color, 0.5, 0)
    overlaid = np.clip(overlaid, 0, 255).astype(np.uint8)
    cv2.imwrite("output/sample_overlaid.png", overlaid)

    # overlay semantic segmentation
    color_map = CityscapesDataset.PALETTE
    seg_color = np.zeros((ground_truth.shape[0], ground_truth.shape[1],3), dtype=np.uint8)
    for class_idx, color in enumerate(color_map):
        seg_color[ground_truth[:,:,0] == class_idx] = color
    blended = cv2.addWeighted(img_rgb_color, 0.5, seg_color, 0.5, 0)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    cv2.imwrite("output/sample_segmentation_overlay.png", blended)




    