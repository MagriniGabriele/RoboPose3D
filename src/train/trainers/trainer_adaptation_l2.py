# src/trainer_contrastive.py
import torch
import torch.nn as nn
import os
import time
from tqdm import tqdm
import wandb
import torch.nn.functional as F
from itertools import cycle


from  train.trainers.base_trainer import BaseTrainer 
from  utils.data_visualizer import plot_sample_multimodal
from  utils.patch_selection import extract_keep_discard
from  libs.mmseg.ops import resize
from  models.model_factory import get_model
from  data.dataset_factory import get_dataset
from libs.mmseg.datasets import build_dataloader
from libs.mmseg.datasets import dataset_wrappers
from utils.schedulers import PolyLRScheduler, WarmupCosineAnnealingLR
from  losses.infoNCE_loss import info_nce


class AdaptationL2Trainer(BaseTrainer):
    """
    A simplified Trainer that handles both 'contrastive' and 'adaptive' modes
    with internal logic instead of a strategy pattern.
    """
    def __init__(self, config):
        super().__init__(config)


    def _setup_data(self):
        """Creates datasets and dataloaders."""
        print("💿 Setting up datasets and dataloaders...")
        self.train_dataset_source = get_dataset(self.config.source_dataset_name, split='train', modality=self.config.modality, domain=self.config.source_domain)
        self.train_dataset_target = get_dataset(self.config.target_dataset_name, split='train', modality=self.config.modality, domain=self.config.target_domain)
        self.val_dataset_source = get_dataset(self.config.source_dataset_name, split='val', modality=self.config.modality, domain=self.config.source_domain)
        self.val_dataset_target = get_dataset(self.config.target_dataset_name, split='val', modality=self.config.modality, domain=self.config.target_domain)

        # apply wrapper
        self.train_dataset_source = dataset_wrappers.RepeatDataset(self.train_dataset_source, times=self.config.repeat_times)
        self.val_dataset_source = dataset_wrappers.RepeatDataset(self.val_dataset_source, times=self.config.repeat_times)
        self.train_dataset_target = dataset_wrappers.RepeatDataset(self.train_dataset_target, times=self.config.repeat_times)
        self.val_dataset_target = dataset_wrappers.RepeatDataset(self.val_dataset_target, times=self.config.repeat_times)

        self.train_loader_source = build_dataloader(
            self.train_dataset_source,
            samples_per_gpu=self.config.train_batch_size,
            workers_per_gpu=self.config.num_workers,
            num_gpus=1,
            dist=False,
            shuffle=True
        )
        self.train_loader_target = build_dataloader(
            self.train_dataset_target,
            samples_per_gpu=self.config.train_batch_size,
            workers_per_gpu=self.config.num_workers,
            num_gpus=1,
            dist=False,
            shuffle=True
        )
        self.val_loader_source = build_dataloader(
            self.val_dataset_source,
            samples_per_gpu=self.config.val_batch_size,
            workers_per_gpu=self.config.num_workers,
            dist=False,
            shuffle=False
        )
        self.val_loader_target = build_dataloader(
            self.val_dataset_target,
            samples_per_gpu=self.config.val_batch_size,
            workers_per_gpu=self.config.num_workers,
            dist=False,
            shuffle=False
        )
        print(f"🚚 Training samples Source: {len(self.train_dataset_source)} | Validation samples Source: {len(self.val_dataset_source)}")
        print(f"🚚 Training samples Target: {len(self.train_dataset_target)} | Validation samples Target: {len(self.val_dataset_target)}")



    def _setup_model_and_optimizer(self):
        self.models = {}

        ### Initialize anchor model and freeze its weights
        anchor_model = get_model(self.config.anchor_model_name, self.device, self.config)
        ckpt = torch.load(self.config.pretrained_anchor_path, map_location=self.device)
        anchor_model.load_state_dict(ckpt['model_state_dict'], strict=True)
        if not self.config.move_anchor_weights:
            self.models['anchor_backbone'] = anchor_model.backbone.eval()
            for param in self.models['anchor_backbone'].parameters(): param.requires_grad = False
            print(f"✅ Loaded and froze Anchor Backbone from {self.config.pretrained_anchor_path}")
        else:
            self.models['anchor_backbone'] = anchor_model.backbone
            print(f"✅ Loaded Anchor Backbone from {self.config.pretrained_anchor_path} (WEIGHTS MOVING)")
        ### Initialize scratch model 
        self.scratch_model = get_model(self.config.scratch_model_name, self.device, self.config)
        if self.config.pretrained_segformer_path is not None:
            ckpt = torch.load(f"{self.config.pretrained_segformer_path}/{self.config.scratch_backbone_type}.pth", map_location=self.device)
            # remove head weights
            ckpt = {k: v for k, v in ckpt.items() if 'head' not in k}
            self.scratch_model.backbone.load_state_dict(ckpt)
            print(f"✅ Loaded pretrained weights from {self.config.pretrained_segformer_path}/{self.config.scratch_backbone_type}.pth")
        self.models['scratch_model'] = self.scratch_model

        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler(self.optimizer)
        self.criterion_seg = nn.CrossEntropyLoss(ignore_index=255)


    def _feature_loss(self, feat1, feat2):
        """Helper to compute InfoNCE or Cosine similarity loss."""
        feat1_pooled = self._pool(feat1, normalize=True)
        feat2_pooled = self._pool(feat2, normalize=True)
        return info_nce(feat1_pooled, feat2_pooled, temperature=0.5)
    

    def _pool(self, features, normalize=False):
        """Helper for adaptive average pooling and optional normalization."""
        # Transform the matrix into tensors of shape (B, C)
        pooled = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        if normalize:
            return F.normalize(pooled, p=2, dim=1)
        return pooled


    # --- Training and Validation Loops ---
    def train(self):
        """Main training loop."""
        patience_counter = 0
        start_time = time.time()
        for epoch in range(self.start_epoch, self.config.num_epochs):
            avg_val_loss = self._validate_epoch(epoch)
            avg_train_loss = self._train_epoch(epoch)
            
            
            tqdm.write(f"Epoch {epoch + 1} Summary | Avg Train Loss: {avg_train_loss:.4f} | Avg Val Loss: {avg_val_loss:.4f}")
            if self.config.use_wandb:
                wandb.log({
                    "train/loss": avg_train_loss, "val/loss": avg_val_loss, "epoch": epoch + 1,
                    "train/learning_rate": self.optimizer.param_groups[0]['lr']
                }, step=self.global_step)

            # --- Checkpointing and Early Stopping ---
            self._save_checkpoint(os.path.join(self.checkpoint_dir, "latest_model.pth"), avg_train_loss, epoch)
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                patience_counter = 0
                tqdm.write(f"🎉 New best validation loss: {self.best_val_loss:.4f}. Saving best model...")
                self._save_checkpoint(os.path.join(self.checkpoint_dir, "best_model.pth"), self.best_val_loss, epoch)
            else:
                patience_counter += 1
                tqdm.write(f"Validation loss did not improve. Patience: {patience_counter}/{self.config.patience}")
            
            if patience_counter >= self.config.patience:
                tqdm.write(f"Early stopping triggered after {self.config.patience} epochs.")
                break

        end_time = time.time()
        tqdm.write(f"🏁 Training finished in {(end_time - start_time) / 60:.2f} minutes.")
        if self.config.use_wandb:
            wandb.finish()



    def _train_epoch(self, epoch):
        """Train for one epoch using source (labeled) and target (unlabeled) datasets of possibly different lengths."""
        self.models['scratch_model'].train()
        self.models['anchor_backbone'].eval()

        total_loss = 0.0

        # Determine which loader is shorter
        len_src = len(self.train_loader_source)
        len_tgt = len(self.train_loader_target)

        # Cycle the shorter loader
        if len_src >= len_tgt:
            src_iter = iter(self.train_loader_source)
            tgt_iter = cycle(self.train_loader_target)
            num_steps = len_src
        else:
            src_iter = cycle(self.train_loader_source)
            tgt_iter = iter(self.train_loader_target)
            num_steps = len_tgt

        pbar = tqdm(range(num_steps), desc=f"Training Epoch {epoch+1}")

        for _ in pbar:
            batch_source = next(src_iter)
            batch_target = next(tgt_iter)

            loss_src = self._train_step(batch_source, labeled=True)
            loss_tgt = self._train_step(batch_target, labeled=False)

            # Scheduler step is moved here since easier for double dataset training
            self.scheduler.step()

            step_loss = (loss_src + loss_tgt) / 2
            total_loss += step_loss
            pbar.set_postfix({'src_loss': f"{loss_src:.3f}", 'tgt_loss': f"{loss_tgt:.3f}", 'total': f"{step_loss:.3f}"})

        return total_loss / num_steps



    def _train_step(self, batch, labeled=True):
        scratch_model = self.models['scratch_model']
        anchor_backbone = self.models['anchor_backbone']

        if self.config.use_mask:
            mask =  batch['mask_active'].data[0].to(self.device)  
        else:
            # mask of all ones
            mask = torch.ones_like(batch['mask_active'].data[0].to(self.device))
        
        if not self.config.move_anchor_weights:
            with torch.no_grad():
                anchor_features = anchor_backbone(batch['img_event'].data[0].to(self.device))
        else:
            anchor_features = anchor_backbone(batch['img_event'].data[0].to(self.device))


        scratch_output, scratch_features = scratch_model(batch['img_rgb'].data[0].to(self.device), with_features=True)


        # --- Feature Loss (always used) ---
        feat_loss = torch.stack([self._feature_loss(r, e) for r, e in zip(scratch_features, anchor_features)]).mean()

        total_loss = feat_loss*0.1

        # --- Segmentation Loss (only labeled) ---
        if labeled:
            logits_context = resize(input=scratch_output, size=batch['gt_semantic_seg'].data[0].shape[-2:], mode='bilinear', align_corners=False)
            seg_loss = self.criterion_seg(logits_context, (batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device)).long())
            total_loss += seg_loss
        else:
            seg_loss = torch.tensor(0.0, device=self.device)

        # --- Backprop ---
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        self.global_step += 1

        return total_loss.item()



    def _validate_epoch(self, epoch):
        scratch_model = self.models['scratch_model']

        """Logic for a single validation epoch."""
        scratch_model.eval()
        total_loss = 0.0
        pbar = tqdm(self.val_loader_source, desc=f"Validation Epoch {epoch + 1}")
        
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                input_tensor = batch['img_rgb'].data[0]
                labels = batch['gt_semantic_seg'].data[0]


                logits, _ = scratch_model(input_tensor.to(self.device, non_blocking=True), with_features=True)
                logits = resize(input=logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
                
                loss = self.criterion_seg(logits, labels.to(self.device, non_blocking=True).squeeze(1))
                total_loss += loss.item()
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

                # if i == 0: # Visualize the first batch of every validation epoch
                #     self._visualize_batch(batch, logits, "val", epoch)
        
        return total_loss / len(self.val_loader_source)
    


    def _get_optimizer(self):
        head_params = []
        no_decay_params = []
        other_params = []
        no_decay = ['pos_block', 'norm'] 
        for name, param in self.models['scratch_model'].named_parameters():
            if not param.requires_grad:
                continue # Skip parameters that don't require gradients

            if 'head' in name:
                head_params.append(param)
            elif any(nd in name for nd in no_decay):
                no_decay_params.append(param)
            else:
                other_params.append(param)

        optimizer_grouped_parameters = [
            {'params': head_params, 'lr': self.config.learning_rate * 10},
            {'params': no_decay_params, 'weight_decay': 0.0},
            {'params': other_params} 
        ]
        
        if self.config.optimizer == 'adamw':
            return torch.optim.AdamW(
                optimizer_grouped_parameters, 
                lr=self.config.learning_rate, 
                weight_decay=self.config.weight_decay,
                betas=self.config.betas
            )
        elif self.config.optimizer == 'sgd':
            return torch.optim.SGD(
                optimizer_grouped_parameters, 
                lr=self.config.learning_rate, 
                momentum=0.9, 
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer type: {self.config.optimizer}")
        


    def _visualize_batch(self, batch, logits, stage, epoch, modality):
        if logits is None: return
        pred = torch.argmax(logits, dim=1)
        destination = os.path.join(self.vis_dir, f'{stage}_epoch_{epoch+1}_step_{self.global_step}.png')
        print(f"🖼️ Saving visualization to {destination}")
        # select first sample in batch
        batch = {k: (v.data[0][0].cpu() if isinstance(v, torch.Tensor) else v.data[0][0]) for k, v in batch.items()}
        batch['pred'] = pred[0].cpu()
        plot_sample_multimodal(batch, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375), filename=str(destination), modality=modality)

    def _save_checkpoint(self, name, loss, epoch):
        # Subclasses can override this if they have different saving needs
        path =  name
        torch.save({
            'epoch': epoch + 1, 'global_step': self.global_step,
            'model_state_dict': self.scratch_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss
        }, path)
        tqdm.write(f"💾 Checkpoint saved to {path}")



    def _split_keep_discard(self, context_patch_features, target_patch_features, mask, downscale=0.25):
        """
        Split patch features into keep and discard based on a single mask.

        Args:
            context_patch_features: [B, F, D] tensor from context network
            target_patch_features: [B, F, D] tensor from target network
            mask: [1, 1, H, W] single mask (will be repeated for batch)
            downscale: optional factor to downsample mask before flattening

        Returns:
            keep_context_feats: [total_kept_patches, D] tensor
            discard_target_feats: [total_discarded_patches, D] tensor
        """
        B, FS, D = context_patch_features.shape
        device = context_patch_features.device
        # --- Step 0: downsample mask ---
        mask_down = F.interpolate(mask.float().to(device), scale_factor=downscale, mode='bilinear')  # [1,1,H',W']


        # --- Step 2: flatten mask to match patch dimension ---
        mask_flat = mask_down.flatten(2)[:, 0, :]  # [B, N_mask]


        # --- Step 4: boolean masks ---
        keep_idx = mask_flat > 0.0       # [B, F]
        discard_idx = ~keep_idx           # [B, F]


        # --- Step 5: flatten batch + patch dimension ---
        context_flat = context_patch_features.reshape(B*FS, D)   # [B*F, D]
        target_flat = target_patch_features.reshape(B*FS, D)     # [B*F, D]
        keep_mask_flat = keep_idx.reshape(-1)                   # [B*F]
        discard_mask_flat = discard_idx.reshape(-1)             # [B*F]

        # --- Step 6: select features ---
        keep_context_feats = context_flat[keep_mask_flat]        # [total_kept, D]
        discard_target_feats = target_flat[discard_mask_flat]    # [total_discarded, D]

        return keep_context_feats, discard_target_feats

        
    def _get_scheduler(self, optimizer):
        if self.config.scheduler == 'warmup_cosine':
            return WarmupCosineAnnealingLR(
                optimizer,
                total_steps=self.config.num_epochs * len(self.train_loader_source) * self.config.repeat_times,
                warmup_steps=self.config.warmup_iters if hasattr(self.config, 'warmup_iters') else 0,
                min_lr_ratio=self.config.min_lr if hasattr(self.config, 'min_lr') else 0.01
            )
        elif self.config.scheduler == 'poly':
            return PolyLRScheduler(
                optimizer,
                max_iters=self.config.num_epochs * len(self.train_loader_source) * self.config.repeat_times,
                power=1.0,
                min_lr=self.config.min_lr if hasattr(self.config, 'min_lr') else 0.0,
                warmup_iters=self.config.warmup_iters if hasattr(self.config, 'warmup_iters') else 0,
                warmup_ratio=self.config.warmup_ratio if hasattr(self.config, 'warmup_ratio') else 1e-6
            )