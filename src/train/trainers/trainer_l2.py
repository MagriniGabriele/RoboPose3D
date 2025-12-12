# src/trainer_contrastive.py
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
from tqdm import tqdm
import wandb
import torch.nn.functional as F

from  train.trainers.base_trainer import BaseTrainer
from  models.unimodal_model import SegFormer
from  utils.schedulers import WarmupCosineAnnealingLR
from  utils.data_visualizer import plot_sample_multimodal
from  libs.mmseg.ops import resize
from  losses.infoNCE_loss import info_nce
from  torch.utils.data import DataLoader
from  models.model_factory import get_model

class L2Trainer(BaseTrainer):
    """
    A simplified Trainer that handles both 'contrastive' and 'adaptive' modes
    with internal logic instead of a strategy pattern.
    """
    def __init__(self, config):
        super().__init__(config)


    def _setup_model_and_optimizer(self):
        self.models = {}

        ### Initialize anchor model and freeze its weights
        self.anchor_model = get_model(self.config.anchor_model_name, self.device, self.config)
        ckpt = torch.load(self.config.pretrained_anchor_path, map_location=self.device)
        self.anchor_model.load_state_dict(ckpt['model_state_dict'], strict=True)
        if not self.config.jointly:
            self.models['anchor_backbone'] = self.anchor_model.backbone.eval()
            for param in self.models['anchor_backbone'].parameters(): param.requires_grad = False
            print(f"✅ Loaded and froze Anchor Backbone from {self.config.pretrained_anchor_path}")
        else:
            print(f"✅ Loaded Anchor Backbone from {self.config.pretrained_anchor_path} (JOINT TRAINING)")
        ### Initialize scratch model 
        self.scratch_model = get_model(self.config.scratch_model_name, self.device, self.config)
        if self.config.pretrained_segformer_path is not None:
            ckpt = torch.load(self.config.pretrained_segformer_path, map_location=self.device)
            self.scratch_model.load_state_dict(ckpt['state_dict'], strict=False)
            print(f"✅ Loaded pretrained weights from {self.config.pretrained_segformer_path}")

        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler(self.optimizer)
        self.criterion_seg = nn.CrossEntropyLoss(ignore_index=255)

    
    def _compute_loss_and_logits(self, batch):
        """
        Computes losses and logits based on the configured training mode.
        This method replaces the strategy objects.
        """      
        scratch_model = self.scratch_model
        anchor_model = self.anchor_model
        
        # TODO implement mask here
        if self.config.use_mask:
            mask =  batch['mask_active'].data[0].to(self.device)  
        else:
            # mask of all ones
            mask = torch.ones_like(batch['mask_active'].data[0].to(self.device))
        
        if not self.config.jointly:
            with torch.no_grad():
                logits_anchor, features_anchor = self.anchor_model((batch['img_event'].data[0]).to(self.device), with_features=True)
        else:
            logits_anchor, features_anchor = self.anchor_model((batch['img_event'].data[0]).to(self.device), with_features=True)

        scratch_output, scratch_features = scratch_model(batch['img_rgb'].data[0].to(self.device), with_features=True)

        logits = resize(input=scratch_output, size=batch['gt_semantic_seg'].data[0].shape[-2:], mode='bilinear', align_corners=False)
        scratch_seg_loss = self.criterion_seg(logits, batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device))

        if self.config.jointly:
                logits_anchor = resize(input=logits_anchor, size=batch['gt_semantic_seg'].data[0].shape[-2:], mode='bilinear', align_corners=False)
                anchor_loss_segmentation = self.criterion_seg(logits_anchor, (batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device)).long())
                total_loss_segmentation = scratch_seg_loss + anchor_loss_segmentation
        else:
            total_loss_segmentation = scratch_seg_loss

        # prevent gradients from flowing into the anchor model
        if self.config.detached:
            print("Detaching anchor features")
            features_anchor = [feat.detach() for feat in features_anchor]
        feat_loss = torch.stack([self._feature_loss(r, e) for r, e in zip(scratch_features, features_anchor)]).mean()
        
        total_loss = total_loss_segmentation + feat_loss
        loss_dict = {'total': total_loss, 'seg': total_loss_segmentation, 'feat': feat_loss, 'distill': 0.0}
        return total_loss, loss_dict, logits



    def _feature_loss(self, feat1, feat2):
        """Helper to compute InfoNCE or Cosine similarity loss."""
        feat1_pooled = self._pool(feat1, normalize=True)
        feat2_pooled = self._pool(feat2, normalize=True)
        return nn.MSELoss()(feat1_pooled, feat2_pooled)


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
            avg_train_loss = self._train_epoch(epoch)
            avg_val_loss = self._validate_epoch(epoch)
            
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
        """Logic for a single training epoch."""
        self.scratch_model.train()
        global_loss = 0.0 
        loader = self.train_loader
        phase = "Training"

        for name, model in self.models.items():
            model.train('frozen' not in name and 'backbone' not in name)
        
        epoch_losses = {'total': 0, 'seg': 0, 'feat': 0, 'distill': 0}
        pbar = tqdm(loader, desc=f"{phase} Epoch {epoch+1}")
        
        for batch in pbar:
            with torch.set_grad_enabled(True):
                total_loss, loss_dict, logits = self._compute_loss_and_logits(batch)

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1
            
            global_loss += total_loss.item()
            for k in epoch_losses: epoch_losses[k] += loss_dict[k].item() if torch.is_tensor(loss_dict[k]) else loss_dict[k]
            pbar.set_postfix({'loss': f"{total_loss.item():.4f}"})
            
            if self.global_step % self.config.vis_freq == 0:    
                self._visualize_batch(batch, logits, "train", epoch, self.config.modality)

        return global_loss / len(self.train_loader)


    def _validate_epoch(self, epoch):
        """Logic for a single validation epoch."""
        self.scratch_model.eval()
        total_loss = 0.0
        pbar = tqdm(self.val_loader, desc=f"Validation Epoch {epoch + 1}")
        
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                input_tensor = batch['img_rgb'].data[0]
                labels = batch['gt_semantic_seg'].data[0]


                logits = self.scratch_model(input_tensor.to(self.device, non_blocking=True))
                logits = resize(input=logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
                
                loss = self.criterion_seg(logits, labels.to(self.device, non_blocking=True).squeeze(1))
                total_loss += loss.item()
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

                if i == 0: # Visualize the first batch of every validation epoch
                    self._visualize_batch(batch, logits, "val", epoch, self.config.modality)
        
        return total_loss / len(self.val_loader)
    


    def _get_optimizer(self):
        head_params = []
        no_decay_params = []
        other_params = []
        no_decay = ['pos_block', 'norm'] 
        for name, param in self.scratch_model.named_parameters():
            if not param.requires_grad:
                continue # Skip parameters that don't require gradients

            if 'head' in name:
                head_params.append(param)
            elif any(nd in name for nd in no_decay):
                no_decay_params.append(param)
            else:
                other_params.append(param)

        if self.config.jointly:
            for name, param in self.anchor_model.named_parameters():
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