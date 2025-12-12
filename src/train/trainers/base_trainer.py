# src/trainers/base_trainer.py
from pathlib import Path
import torch
import os
from tqdm import tqdm
import wandb
from abc import ABC, abstractmethod
from torch.utils.data import DataLoader
from  data.dataset_factory import get_dataset
from  utils.data_visualizer import plot_sample, plot_sample_multimodal
from libs.mmseg.datasets import build_dataloader
from libs.mmseg.datasets import dataset_wrappers
from utils.schedulers import PolyLRScheduler, WarmupCosineAnnealingLR

class BaseTrainer(ABC):
    """An abstract base class for trainers."""

    def __init__(self, config): 
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")

        # State variables
        self.start_epoch, self.global_step, self.best_val_loss = 0, 0, float('inf')
        self.model = None
        self.optimizer = None
        self.scheduler = None

        # Setup common components
        self._setup_dirs()
        self._setup_logging()
        self._setup_data()
        self._setup_model_and_optimizer()

        # if self.config.resume_from_checkpoint:
        #     self._load_checkpoint(self.config.resume_from_checkpoint)

    @abstractmethod
    def _setup_model_and_optimizer(self):
        """Subclasses must implement this to define their models and optimizer."""
        raise NotImplementedError


    
    def _process_batch(self, batch, is_train):
        """Subclasses must implement the logic for a single forward/backward pass."""
        raise NotImplementedError


    def _load_checkpoint(self, path):
        """Loads a checkpoint to resume training."""
        if not os.path.exists(path):
            print(f"⚠️ Checkpoint not found at {path}. Starting from scratch.")
            return
        
        print(f"Resuming training from checkpoint: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.start_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('loss', float('inf'))
        print(f"Resumed from Epoch {self.start_epoch} | Global Step {self.global_step} | Best Loss {self.best_val_loss:.4f}")


    
    @abstractmethod
    def train(self):
        """The main training loop, shared by all trainers."""
        patience_counter = 0
        for epoch in range(self.start_epoch, self.cfg_trainer.num_epochs):
            self._run_epoch(epoch, is_train=True)
            val_losses = self._run_epoch(epoch, is_train=False)

            if self.cfg_trainer.use_wandb:
                wandb.log({f"val/{k}_loss": v for k, v in val_losses.items()}, step=self.global_step)

            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                patience_counter = 0
                self._save_checkpoint("best_model.pth", self.best_val_loss, epoch)
            else:
                patience_counter += 1

            if patience_counter >= self.cfg_trainer.patience:
                print("Early stopping triggered.")
                break
        if self.cfg_trainer.use_wandb: wandb.finish()


    
    def _run_epoch(self, epoch, is_train):
        loader = self.train_loader if is_train else self.val_loader
        phase = "Training" if is_train else "Validation"

        self.model.train(is_train)

        epoch_losses = {}
        pbar = tqdm(loader, desc=f"{phase} Epoch {epoch+1}")

        for batch in pbar:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            
            total_loss, loss_dict = self._process_batch(batch, is_train)

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()

            pbar.set_postfix({'loss': f"{total_loss.item():.4f}"})

        avg_losses = {k: v / len(loader) for k, v in epoch_losses.items()}
        tqdm.write(f"Epoch {epoch+1} {phase} Summary | Total Loss: {avg_losses['total']:.4f}")
        
        if is_train and self.cfg_trainer.use_wandb:
             wandb.log({f"train/{k}_loss": v for k, v in avg_losses.items()}, step=self.global_step)
        
        return avg_losses




    def _setup_dirs(self):
        """Creates directories for checkpoints and visualizations."""
        self.run_name = self.config.train_full_run_name
        # check if already exists, if so, append timestamp and date
        # if os.path.exists(os.path.join(self.config.checkpoint_dir, run_name)):
        #     run_name += f"_{int(time.time())}"
        #     run_name += f"_{time.strftime('%Y%m%d')}"
        self.checkpoint_dir = os.path.join(self.config.checkpoint_dir, self.run_name)
        self.vis_dir = os.path.join(self.config.save_path, self.run_name, "train/output_visualizations")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.vis_dir, exist_ok=True)

        
    def _setup_logging(self):
        """Initializes Weights & Biases for training."""
        if self.config.use_wandb:
            import wandb

            self.run = wandb.init(
                name=self.config.train_full_run_name,
                config={k: v for k, v in self.config.__dict__.items() if not k.startswith('__')},
                dir=self.config.wandb_path,
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
            )

            print(f"[Trainer] Weights & Biases run initialized: {self.run.name}")


    

    def _setup_data(self):
        """Creates datasets and dataloaders."""
        print("💿 Setting up datasets and dataloaders...")
        self.train_dataset = get_dataset(self.config.dataset_name, split='train', modality=self.config.modality, domain=self.config.domain)
        self.val_dataset = get_dataset(self.config.dataset_name, split='val', modality=self.config.modality, domain=self.config.domain)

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


    
    def _save_checkpoint(self, name, loss, epoch):
        # Subclasses can override this if they have different saving needs
        path =  name
        torch.save({
            'epoch': epoch + 1, 'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss
        }, path)
        tqdm.write(f"💾 Checkpoint saved to {path}")


    def _visualize_batch(self, batch, logits, stage, epoch, modality):
        if logits is None: return
        pred = torch.argmax(logits, dim=1)
        destination = os.path.join(self.vis_dir, f'{stage}_epoch_{epoch+1}_step_{self.global_step}.png')
        print(f"🖼️ Saving visualization to {destination}")
        # select first sample in batch
        batch = {k: (v.data[0][0].cpu() if isinstance(v, torch.Tensor) else v.data[0][0]) for k, v in batch.items()}
        batch['pred'] = pred[0].cpu()
        plot_sample_multimodal(batch, mean=(123.675, 116.28, 103.53), std=(58.395, 57.12, 57.375), filename=str(destination), modality=modality)
        # save on wandb
        if self.config.use_wandb:
            wandb.log({f"{stage}/visualization_epoch_{epoch+1}": wandb.Image(destination)}, step=self.global_step)


    def _get_optimizer(self):
        head_params = []
        no_decay_params = []
        other_params = []
        no_decay = ['pos_block', 'norm'] 
        for name, param in self.model.named_parameters():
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
        

    def _get_scheduler(self, optimizer):
        if self.config.scheduler == 'warmup_cosine':
            return WarmupCosineAnnealingLR(
                optimizer,
                total_steps=self.config.num_epochs * len(self.train_loader) * self.config.repeat_times,
                warmup_steps=self.config.warmup_iters if hasattr(self.config, 'warmup_iters') else 0,
                min_lr_ratio=self.config.min_lr if hasattr(self.config, 'min_lr') else 0.01
            )
        elif self.config.scheduler == 'poly':
            return PolyLRScheduler(
                optimizer,
                max_iters=self.config.num_epochs * len(self.train_loader)* self.config.repeat_times,  
                power=1.0,
                min_lr=self.config.min_lr if hasattr(self.config, 'min_lr') else 0.0,
                warmup_iters=self.config.warmup_iters if hasattr(self.config, 'warmup_iters') else 0,
                warmup_ratio=self.config.warmup_ratio if hasattr(self.config, 'warmup_ratio') else 1e-6
            )