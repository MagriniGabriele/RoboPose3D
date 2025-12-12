import torch
import torch.nn.functional as F

def mask_to_patch_mask(pixel_mask, patch_size, stride, padding):
    """
    Convert pixel-level mask (H x W) to patch-level mask (H' x W') using max-pooling.
    """
    mask = pixel_mask.float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    patch_mask = F.max_pool2d(mask, kernel_size=patch_size, stride=stride, padding=padding)
    return patch_mask.squeeze(0).squeeze(0).bool()  # (H', W')


def extract_keep_discard(patch_features_context, pixel_mask):
    """
    Handle multiple levels of patch embeddings.
    
    Args:
        patch_features_context: list of (B, N, D) tensors for each patch level
        pixel_mask: (H, W) pixel-level mask
    
    Returns:
        keep_all: list of keep embeddings per level
        discard_all: list of discard embeddings per level
        mask_all: list of flattened patch masks per level
    """
    patch_params = [
        dict(patch_size=7, stride=4, padding=2),  # patch_embed1
        dict(patch_size=3, stride=2, padding=1),  # patch_embed2
        dict(patch_size=3, stride=2, padding=1),  # patch_embed3
        dict(patch_size=3, stride=2, padding=1),  # patch_embed4
    ]
    
    keep_all, discard_all, mask_all = [], [], []
    
    for i, (patch_embeddings, params) in enumerate(zip(patch_features_context, patch_params)):
        B, N, D = patch_embeddings.shape

        patch_mask = mask_to_patch_mask(
            pixel_mask,
            patch_size=params['patch_size'],
            stride=params['stride'],
            padding=params['padding']
        )
        patch_mask_flat = patch_mask.flatten()  # (N,)

        keep_idx = patch_mask_flat.nonzero(as_tuple=True)[0]
        discard_idx = (~patch_mask_flat).nonzero(as_tuple=True)[0]

        keep_embeddings = patch_embeddings[:, keep_idx, :]
        discard_embeddings = patch_embeddings[:, discard_idx, :]

        keep_all.append(keep_embeddings)
        discard_all.append(discard_embeddings)
        mask_all.append(patch_mask_flat)

    return keep_all, discard_all, mask_all