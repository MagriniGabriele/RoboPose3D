# src/trainer_contrastive.py
import torch
import torch.nn as nn
import os
import time
from tqdm import tqdm
import wandb
import torch.nn.functional as F

from libs.mmseg.datasets import dataset_wrappers
from  train.trainers.base_trainer import BaseTrainer 
from  utils.data_visualizer import plot_sample_multimodal
from  utils.patch_selection import extract_keep_discard
from  libs.mmseg.ops import resize
from  models.model_factory import get_model

from torch.utils.data import DataLoader
from  data.dataset_factory import get_dataset
from  utils.data_visualizer import plot_sample, plot_sample_multimodal
from libs.mmseg.datasets import build_dataloader

class JEPATrainer(BaseTrainer):
    """
    A simplified Trainer that handles both 'contrastive' and 'adaptive' modes
    with internal logic instead of a strategy pattern.
    """
    def __init__(self, config):
        super().__init__(config)


    def _setup_model_and_optimizer(self):
        ### Initialize target model and freeze its weights if not jointly training
        self.target_model = get_model(self.config.target_model_name, self.device, self.config)

        self.params_optimizer = []
        self.params_optimizer.append({'params': self.target_model.parameters()})       

        if not self.config.jointly: 
            ckpt = torch.load(self.config.pretrained_target_path, map_location=self.device)
            # TODO check this strict
            if self.config.swapping_jepa:
                self.target_model.load_state_dict(ckpt['state_dict'], strict=False)
            else:
                self.target_model.load_state_dict(ckpt['model_state_dict'], strict=False)
            for param in self.target_model.parameters(): param.requires_grad = False
            print(f"✅ Loaded and froze Target Backbone from {self.config.pretrained_target_path}") 
        else:
            if self.config.pretrained_segformer_path is not None:
                ckpt = torch.load(self.config.pretrained_segformer_path, map_location=self.device)
                self.target_model.load_state_dict(ckpt['state_dict'], strict=False)
            # freeze only decoder head
            print(f"✅ Loaded Target Backbone from {self.config.pretrained_segformer_path} with unfrozen weights for joint training")  

        ### Initialize context model 
        self.context_model = get_model(self.config.context_model_name, self.device, self.config)
        self.params_optimizer.append({'params': self.context_model.parameters()})
        if self.config.pretrained_segformer_path is not None:
            ckpt = torch.load(self.config.pretrained_segformer_path, map_location=self.device)
            self.context_model.load_state_dict(ckpt['state_dict'], strict=False)
            print(f"✅ Loaded pretrained weights from {self.config.pretrained_segformer_path}")
        

        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler(self.optimizer)
        self.criterion_seg = nn.CrossEntropyLoss(ignore_index=255)



    def _feature_loss(self, feat1, feat2):
        normalized_feat1 = F.normalize(feat1, p=2, dim=1)
        normalized_feat2 = F.normalize(feat2, p=2, dim=1)
        # Simple L2 loss between feature maps
        return F.mse_loss(normalized_feat1, normalized_feat2)
    

    def _setup_data(self):
        """Creates datasets and dataloaders."""
        print("💿 Setting up datasets and dataloaders...")
        self.train_dataset = get_dataset(self.config.dataset_name, split='train', modality=self.config.modality, domain=self.config.domain, config = self.config)
        self.val_dataset = get_dataset(self.config.dataset_name, split='val', modality=self.config.modality, domain=self.config.domain, config = self.config)

        # apply wrapper
        self.train_dataset = dataset_wrappers.RepeatDataset(self.train_dataset, times=self.config.repeat_times)
        
        self.train_loader = build_dataloader(
            self.train_dataset,
            samples_per_gpu=self.config.train_batch_size,
            workers_per_gpu=self.config.num_workers,
            num_gpus=1,
            dist=False,
            shuffle=True
        )
        self.val_loader = build_dataloader(
            self.val_dataset,
            samples_per_gpu=self.config.val_batch_size,
            workers_per_gpu=self.config.num_workers,
            dist=False,
            shuffle=False
        )
        print(f"🚚 Training samples: {len(self.train_dataset)} | Validation samples: {len(self.val_dataset)}")


    # --- Training and Validation Loops ---
    def train(self):
        """Main training loop."""
        patience_counter = 0
        start_time = time.time()
        for epoch in range(self.start_epoch, self.config.num_epochs):
            # print loader info about workers
            print(f"   Workers per loader: Train {self.train_loader.num_workers} | Val {self.val_loader.num_workers}")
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

            # save epoch checkpoint
            self._save_checkpoint(os.path.join(self.checkpoint_dir, f"epoch_{epoch+1}_model.pth"), avg_val_loss, epoch)
            
            if patience_counter >= self.config.patience:
                tqdm.write(f"Early stopping triggered after {self.config.patience} epochs.")
                break

        end_time = time.time()
        tqdm.write(f"🏁 Training finished in {(end_time - start_time) / 60:.2f} minutes.")
        if self.config.use_wandb:
            wandb.finish()


    def _train_epoch(self, epoch):
        """Logic for a single training epoch."""
        self.context_model.train()
        global_loss = 0.0 
        loader = self.train_loader
        phase = "Training"

        self.context_model.train()
        self.target_model.eval()
        
        epoch_losses = {'total': 0, 'seg': 0, 'feat': 0, 'distill': 0}
        pbar = tqdm(loader, desc=f"{phase} Epoch {epoch+1}")
        
        for batch in pbar:
            mask = batch['mask_active'].data # [B, 128, 128] 
            mask_blocks = batch['mask_active_blocks'].data # [M, B, 128, 128]
            mask_512 = resize(mask.unsqueeze(1).float(), 
                      size=batch['img_rgb'].data[0].shape[-2:],
                      mode='nearest').squeeze(1) # [B, 128, 128] -> [B, 512, 512]
            
            target = batch['img_event'].data[0] if self.config.modality == 'rgb' else batch['img_rgb'].data[0]
            context = batch['img_rgb'].data[0] if self.config.modality == 'rgb' else  batch['img_event'].data[0] 
            
            # --- Get both target output logits and first layer patch features (WITHOUT any masking) ---
            if not self.config.jointly:
                with torch.no_grad():
                    logits_target, features_target, patch_features_target = self.target_model((target).to(self.device))
            else:
                logits_target, features_target, patch_features_target = self.target_model((target).to(self.device))


            # --- Get only the features corresponding to the masked patches ---
            B, M, W, H = mask_blocks.shape
            _, N, dim_embed = patch_features_target.shape  # [B, N, dim_embed]

            # Flatten mask: [B, M, N]
            mask_flat = mask_blocks.view(B, M, -1)

            # Get indices of True elements along N
            idx_masked_target_values = mask_flat.nonzero(as_tuple=True)  # [B, M, Num_True]


            # Use advanced indexing to select embeddings
            features_blocks_target = patch_features_target[idx_masked_target_values[0], idx_masked_target_values[2]]  # [total_true, dim_embed]

            # Reshape back to [B, M, num_true_elements, dim_embed]
            num_true_elements = mask_flat[0,0].sum().item()  # assuming same for all
            features_blocks_target = features_blocks_target.view(B, M, num_true_elements, dim_embed) # [B, M, num_true, dim_embed]


            logits_context, features_context, patch_features_context, predicted_features, features_blocks_target = self.context_model((context).to(self.device),
                                                                                                              features_blocks_target, 
                                                                                                              idx_masked_target_values, 
                                                                                                              predict_features=True)
            logits_context = resize(input=logits_context, size=batch['gt_semantic_seg'].data[0].shape[-2:], mode='bilinear', align_corners=False)

            # --- Segmentation Loss ---
            context_loss_segmentation = self.criterion_seg(logits_context,  (batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device).to(self.device)).long())
            # context_loss_segmentation = self.criterion_seg(logits_context,  (batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device)* (1-mask_512).to(self.device)).long())

            if self.config.jointly:
                logits_target = resize(input=logits_target, size=batch['gt_semantic_seg'].data[0].shape[-2:], mode='bilinear', align_corners=False)
                target_loss_segmentation = self.criterion_seg(logits_target, (batch['gt_semantic_seg'].data[0].squeeze(1).to(self.device)).long())
                total_loss_segmentation = context_loss_segmentation + target_loss_segmentation
            else:
                total_loss_segmentation = context_loss_segmentation

            # --- Feature Loss ---
            # TODO weight loss based on number of events in patch masked
            if self.config.detached:
                features_blocks_target = features_blocks_target.detach()
            feat_loss = nn.MSELoss()(predicted_features, features_blocks_target)

            total_loss = feat_loss * self.config.feat_loss_weight + total_loss_segmentation * self.config.seg_loss_weight

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            loss_dict = {
                'total': total_loss,
                'seg': total_loss_segmentation,
                'feat': feat_loss
            }

            global_loss += total_loss.item()
            # for k in epoch_losses: epoch_losses[k] += loss_dict[k].item() if torch.is_tensor(loss_dict[k]) else loss_dict[k]
            pbar.set_postfix({'loss': f"{total_loss.item():.4f}", 'seg': f"{total_loss_segmentation.item():.4f}", 'feat': f"{feat_loss.item():.4f}"})

            if self.global_step % self.config.vis_freq == 0:
                self._visualize_batch(batch, logits_context, "train", epoch, mask_512, self.config.modality)

        return global_loss / len(self.train_loader)


    def _validate_epoch(self, epoch):
        """Logic for a single validation epoch."""
        self.context_model.eval()
        total_loss = 0.0
        pbar = tqdm(self.val_loader, desc=f"Validation Epoch {epoch + 1}")
        
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                input_tensor = batch['img_rgb'].data[0]
                labels = batch['gt_semantic_seg'].data[0]


                logits, _, _ = self.context_model(input_tensor.to(self.device, non_blocking=True))
                logits = resize(input=logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
                
                loss = self.criterion_seg(logits, labels.to(self.device, non_blocking=True).squeeze(1))
                total_loss += loss.item()
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

                # if i == 0: # Visualize the first batch of every validation epoch
                #     self._visualize_batch(batch, logits, "val", epoch)
        
        return total_loss / len(self.val_loader)
    


    def _get_optimizer(self):
        head_params = []
        no_decay_params = []
        other_params = []
        no_decay = ['pos_block', 'norm'] 
        for name, param in self.context_model.named_parameters():
            if not param.requires_grad:
                continue 

            if 'head' in name:
                head_params.append(param)
            elif any(nd in name for nd in no_decay):
                no_decay_params.append(param)
            else:
                other_params.append(param)

        
        for name, param in self.target_model.named_parameters():
            if not param.requires_grad:
                continue 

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
        


    def _visualize_batch(self, batch, logits, stage, epoch, mask_512, modality):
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
            'model_state_dict': self.context_model.state_dict(),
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


        
