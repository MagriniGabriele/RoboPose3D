import math
import torch

class WarmupCosineAnnealingLR:
    def __init__(self, optimizer, total_steps, warmup_steps=1000, min_lr_ratio=0.01):
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.step_count = 0
        
    def step(self):
        self.step_count += 1
        
        if self.step_count <= self.warmup_steps:
            # Linear warm-up
            lr_multiplier = self.step_count / self.warmup_steps
        else:
            # Cosine annealing
            progress = (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_multiplier = self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = base_lr * lr_multiplier
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]



class PolyLRScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, max_iters, power=1.0, min_lr=0.0,
                 warmup_iters=0, warmup_ratio=1e-6, last_epoch=-1):
        self.max_iters = max_iters
        self.power = power
        self.min_lr = min_lr
        self.warmup_iters = warmup_iters
        self.warmup_ratio = warmup_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_iters:
            # Linear warmup
            warmup_factor = self.warmup_ratio + \
                            (1.0 - self.warmup_ratio) * (self.last_epoch / self.warmup_iters)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]

        # Poly schedule
        poly_factor = (1 - (self.last_epoch - self.warmup_iters) / 
                       max(1, self.max_iters - self.warmup_iters)) ** self.power
        return [max(base_lr * poly_factor, self.min_lr) for base_lr in self.base_lrs]