# src/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
from tqdm import tqdm
import wandb

from data.dataset_factory import get_dataset
from models.model_factory import get_model
from utils.data_visualizer import plot_sample
from libs.mmseg.ops import resize
from train.trainers.base_trainer import BaseTrainer




class Trainer(BaseTrainer):
    """Encapsulates the entire training and validation pipeline."""
    def __init__(self, config):
        super().__init__(config)


    def _setup_model_and_optimizer(self):
        """Creates model, optimizer, scheduler, and loss criterion."""
        print("🤖 Initializing model, optimizer, and scheduler...")
        self.model = get_model(self.config.model_name, self.device, self.config)
        # load pretrained weights if specified
        if self.config.pretrained_segformer_path is not None and self.config.resume_from_checkpoint == '':
            ckpt = torch.load(f"{self.config.pretrained_segformer_path}/{self.config.backbone_type}.pth", map_location=self.device)
            # remove head weights
            ckpt = {k: v for k, v in ckpt.items() if 'head' not in k}
            self.model.backbone.load_state_dict(ckpt)
            print(f"✅ Loaded pretrained weights from {self.config.pretrained_segformer_path}/{self.config.backbone_type}.pth")
        elif self.config.resume_from_checkpoint:
            ckpt = torch.load(self.config.resume_from_checkpoint, map_location=self.device)
            print("Resuming from checkpoint:", ckpt.keys())
            self.model.load_state_dict(ckpt['state_dict'])
            print(f"✅ Resumed model weights from {self.config.resume_from_checkpoint}")
        
        print("✅ Model initialized.")

        self.optimizer = self._get_optimizer()
        self.scheduler = self._get_scheduler(self.optimizer)
        self.criterion_seg = nn.CrossEntropyLoss(ignore_index=255)


    def train(self):
        """Main training loop."""
        print("\n" + "="*50 + "\n🔥 Starting Training 🔥\n" + "="*50 + "\n")
        start_time = time.time()
        patience_counter = 0

        for epoch in range(self.start_epoch, self.config.num_epochs):
            avg_train_loss = self._train_epoch(epoch)
            avg_val_loss = self._validate_epoch(epoch)
            # self.scheduler.step(epoch + 1)
            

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
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Training Epoch {epoch + 1}/{self.config.num_epochs}")
        
        for batch in pbar:
            input_tensor = batch['img_rgb'].data[0] if self.config.modality == 'rgb' else batch['img_event'].data[0] if self.config.modality == 'event' else None

            labels = batch['gt_semantic_seg'].data[0]

            self.optimizer.zero_grad()
            
            # Forward pass
            logits = self.model(input_tensor.to(self.device))
            logits = resize(input=logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
            
            # Loss calculation and backward pass
            loss = self.criterion_seg(logits, labels.long().to(self.device).squeeze(1))
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            
            total_loss += loss.item()
            self.global_step += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f"{self.optimizer.param_groups[0]['lr']:.2e}"})

            # log on wandb
            if self.config.use_wandb:
                wandb.log({
                    "train/batch_loss": loss.item(),
                    "train/learning_rate": self.optimizer.param_groups[0]['lr']
                }, step=self.global_step)
            
            if self.global_step % self.config.vis_freq == 0:
                self._visualize_batch(batch, logits, "train", epoch, self.config.modality)

        return total_loss / len(self.train_loader)




    def _validate_epoch(self, epoch):
        """Logic for a single validation epoch."""
        self.model.eval()
        total_loss = 0.0
        pbar = tqdm(self.val_loader, desc=f"Validation Epoch {epoch + 1}")
        
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                input_tensor = batch['img_rgb'].data[0] if self.config.modality == 'rgb' else batch['img_event'].data[0]
                labels = batch['gt_semantic_seg'].data[0]


                logits = self.model(input_tensor.to(self.device, non_blocking=True))
                logits = resize(input=logits, size=labels.shape[-2:], mode='bilinear', align_corners=False)
                
                loss = self.criterion_seg(logits, labels.to(self.device, non_blocking=True).squeeze(1))
                total_loss += loss.item()
                pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})

                if i == 0: # Visualize the first batch of every validation epoch
                    self._visualize_batch(batch, logits, "val", epoch, self.config.modality)
        
        return total_loss / len(self.val_loader)
    
