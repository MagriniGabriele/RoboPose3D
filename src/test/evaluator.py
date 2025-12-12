import cv2
import torch
from tqdm import tqdm
from libs.mmseg.ops import resize
from utils.data_visualizer import plot_sample
from libs.mmseg.core.evaluation.metrics import mean_iou
import os
import numpy as np
from datetime import datetime

from train.trainers.base_trainer import BaseTrainer
from models.model_factory import get_model
from data.dataset_factory import get_dataset
from libs.mmseg.datasets import build_dataloader
import wandb



class Evaluator:
    """Handles evaluation and metric reporting."""
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._setup_dirs()
        self._setup_model()
        self._setup_data()
        self._setup_logging()
        

    def _setup_data(self):
        print("💿 Setting up evaluation dataset and dataloader...")
        self.val_dataset = get_dataset(self.config.test_dataset_name, split='test', modality=self.config.test_modality, domain=self.config.test_domain, config=self.config)
        
        self.val_loader = build_dataloader(
            self.val_dataset,
            samples_per_gpu=self.config.test_batch_size,
            workers_per_gpu=self.config.num_workers,
            dist=False,
            shuffle=False
        )
        print(f"Val loader: {len(self.val_loader)} batches")


    def _setup_dirs(self):
        self.run_name = self.config.train_full_run_name
        self.vis_dir = os.path.join(self.config.save_path, self.run_name, "vis/output_visualizations")
        os.makedirs(self.vis_dir, exist_ok=True)

    def _setup_model(self):
        print("🧪 Initializing evaluation model...")
        if self.config.train_type == 'contrastive' or self.config.train_type == 'adaptation_l2':
            self.model = get_model(self.config.scratch_model_name, self.device, self.config)
        elif 'jepa' in self.config.train_type:
            self.model = get_model(self.config.context_model_name, self.device, self.config)
        else:
            self.model = get_model(self.config.model_name, self.device, self.config)
        if 'cityscapes_adverse' in self.config.train_full_run_name:
            # load cityscapes base model
            model_name  = self.config.train_full_run_name.replace('cityscapes_adverse', 'cityscapes')
        else:
            model_name = self.config.train_full_run_name
        # 

        
        print(f"🔄 Loading model checkpoint from {os.path.join(self.config.checkpoint_dir, model_name, 'best_model.pth')}")
        # checkpoint = torch.load(os.path.join(self.config.checkpoint_dir, model_name, "best_model.pth"), map_location=self.device)
        # self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)

        checkpoint = torch.load(os.path.join("../pretrained", "segformer.b0.1024x1024.city.160k.pth"), map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)

        self.model.eval()


    def evaluate(self):
        """Runs full evaluation loop."""
        results, gt_seg_maps = [], []
        print("\n" + "="*50 + "\n🔍 Starting Evaluation 🔍\n" + "="*50 + "\n")
        self.model.eval()
        with torch.no_grad():
            for i, batch in enumerate(tqdm(self.val_loader, desc="Evaluating")):
                
                x = batch['img_rgb'][0].to(self.device, non_blocking=True) if self.config.modality == 'rgb' else batch['img_event'][0].to(self.device, non_blocking=True) if self.config.modality == 'event' else None                    
                labels = batch['gt_semantic_seg'][0].to(self.device, non_blocking=True)

                # # plot overlapped sample and gt segmentation map
                # if i == 78:
                #     img_rgb = batch['img_rgb'][0][0].cpu().numpy().transpose(1,2,0) 
                #     img_event = batch['img_event'][0][0].cpu().numpy().transpose(1,2,0) 
                #     segmentation_map = labels[0].cpu().numpy()
                #     mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
                #     std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
                #     mean = np.array(mean) / 255.0   # scale mean to [0, 1]
                #     std = np.array(std) / 255.0     # scale std to [0, 1]
                #     if img_rgb is not None:
                #         img_rgb = (img_rgb * std) + mean  # denormalize
                #         img_rgb = np.clip(img_rgb, 0, 1)
                #         # cut last 40 rows to match segmentation map size
                #     if img_event is not None:
                #         img_event = (img_event * std) + mean  # denormalize
                #         img_event = np.clip(img_event, 0, 1)
                #     print(segmentation_map.shape) # (440, 640)
                #     # color palette is from cityscapes
                #     color_palette =  [[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
                #                 [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
                #                 [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
                #                 [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
                #                 [0, 80, 100], [0, 0, 230], [119, 11, 32]]
                #     seg_color = np.zeros((segmentation_map.shape[0], segmentation_map.shape[1],3), dtype=np.uint8)
                #     for class_idx, color in enumerate(color_palette):
                #         seg_color[segmentation_map == class_idx] = color

                #     overlapped_img = cv2.addWeighted((img_event * 255).astype(np.uint8), 0.3, (img_rgb * 255).astype(np.uint8), 0.7, 0)
                #     # overlapped_img = (img_event * 255).astype(np.uint8)
                #     cv2.imwrite(os.path.join(self.vis_dir, f"test_{self.config.modality}_{self.config.domain}/Overlapped_Input_GT_{i}.png"), overlapped_img)
                #     print(f"Saved overlapped input and GT segmentation map to {os.path.join(self.vis_dir, f'test_{self.config.modality}_{self.config.domain}/Overlapped_Input_GT_{i}.png')}")
                #     laknclkanclkal
                result = self.model.slide_inference(x)
                result = resize(result, size=x.shape[2:], mode='bilinear', align_corners=False)
                result = torch.argmax(result, dim=1)

                # save cv2 of both event, rgb, prediction, gt segmentation map 
                pred_img = result[0].cpu().numpy()
                gt = labels
                gt_img = gt[0].cpu().numpy()
                # color palette is from cityscapes
                color_palette =  [[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
                            [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
                            [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
                            [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
                            [0, 80, 100], [0, 0, 230], [119, 11, 32]]
                

                label_tensor = batch['gt_semantic_seg'][0].cpu().squeeze()
                seg_color = np.zeros((gt_img.shape[1], gt_img.shape[2], 3), dtype=np.uint8)
                for class_idx, color in enumerate(color_palette):
                    seg_color[label_tensor == class_idx] = color

                import cv2
                # now bgr to rgb
                seg_color = cv2.cvtColor(seg_color, cv2.COLOR_BGR2RGB)

                pred_img_color = np.zeros((pred_img.shape[0], pred_img.shape[1], 3), dtype=np.uint8)
                for class_idx, color in enumerate(color_palette):
                    pred_img_color[pred_img == class_idx] = color

                pred_img_color = cv2.cvtColor(pred_img_color, cv2.COLOR_BGR2RGB)

                # get also the rgb image
                rgb_img = batch['img_rgb'][0][0].cpu().numpy().transpose(1,2,0) 
                event_img = batch['img_event'][0][0].cpu().numpy().transpose(1,2,0) 
                mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
                std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
                mean = np.array(mean) / 255.0   # scale mean to [0, 1]
                std = np.array(std) / 255.0     # scale std to [0, 1]
                rgb_img = (rgb_img * std) + mean  # denormalize
                rgb_img = np.clip(rgb_img, 0, 1)
                rgb_img_color = (rgb_img * 255).astype(np.uint8)
                event_img = (event_img * std) + mean  # denormalize
                event_img = np.clip(event_img, 0, 1)
                event_img_color = (event_img * 255).astype(np.uint8)
                
                # save all of them separately
                self.new_vis_dir = os.path.join("Visualizations", self.run_name)
                os.makedirs(f"../{self.new_vis_dir}/test/", exist_ok=True)
                os.makedirs(os.path.join("../",self.new_vis_dir, f"test_{self.config.modality}_{self.config.test_domain}"), exist_ok=True)
                cv2.imwrite(os.path.join("../",self.new_vis_dir, f"test_{self.config.modality}_{self.config.test_domain}/Test_RGB_{i}.png"), cv2.cvtColor(rgb_img_color, cv2.COLOR_BGR2RGB))
                # cv2.imwrite(os.path.join("../",self.new_vis_dir, f"test_{self.config.modality}_{self.config.test_domain}/Test_Event_{i}.png"), cv2.cvtColor(event_img_color, cv2.COLOR_BGR2RGB))
                cv2.imwrite(os.path.join("../",self.new_vis_dir, f"test_{self.config.modality}_{self.config.test_domain}/Test_Prediction_{i}.png"), pred_img_color)
                cv2.imwrite(os.path.join("../",self.new_vis_dir, f"test_{self.config.modality}_{self.config.test_domain}/Test_GroundTruth_{i}.png"), seg_color)
                print(f"Saved prediction and ground truth segmentation map {i} in ../{self.new_vis_dir}/test/")
                
                if i  == 100:
                    slnbskfbnskfbksjfdbk
                    self._visualize_validation(result, batch, i)

                results.extend(list(result.cpu().numpy()))

        metrics = self.val_dataset.evaluate(results, metric='mIoU')
        print(f"Metrics: {metrics}")
        print("\n📊 Evaluation complete.")
        self._log_results(metrics)


    def _log_results(self, metrics):
        """Handles saving and printing evaluation metrics."""
        mean_iou = np.mean(metrics['mIoU']) * 100
        # Optionally save to file/W&B like your original script 
        if self.config.use_wandb:
            wandb.log({"eval/mIoU": mean_iou, "eval/aAcc": metrics['aAcc']*100}, step=0)
            # also log per-class IoU
            for idx, class_iou in enumerate(metrics.keys()):
                if class_iou.startswith('IoU'):
                    wandb.log({f"eval/{class_iou}": metrics[class_iou]*100}, step=0)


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



    def _visualize_validation(self, result, batch, idx):
        # save prediction image in aa folder
                pred_img = result[0].cpu().numpy()
                # color palette is from cityscapes
                color_palette =  [[128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
                            [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
                            [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
                            [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
                            [0, 80, 100], [0, 0, 230], [119, 11, 32]]
                pred_img_color = np.zeros((pred_img.shape[0], pred_img.shape[1], 3), dtype=np.uint8)
                for class_idx, color in enumerate(color_palette):
                    pred_img_color[pred_img == class_idx] = color
                os.makedirs(f"../{self.vis_dir}/test/", exist_ok=True)
            
                # # save also gt segmentation map
                # gt_img = gt[0][0].cpu().numpy()
                # seg_color = np.zeros((gt_img.shape[0], gt_img.shape[1],3), dtype=np.uint8)
                # gt_img_2d = gt_img
                # for class_idx, color in enumerate(color_palette):
                #     seg_color[gt_img_2d == class_idx] = color

                # get also the rgb image
                rgb_img = batch['img_rgb'][0][0].cpu().numpy().transpose(1,2,0) if self.config.modality == 'rgb' else batch['img_event'][0][0].cpu().numpy().transpose(1,2,0) if self.config.modality == 'event' else None
                mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
                std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
                mean = np.array(mean) / 255.0   # scale mean to [0, 1]
                std = np.array(std) / 255.0     # scale std to [0, 1]
                rgb_img = (rgb_img * std) + mean  # denormalize
                rgb_img = np.clip(rgb_img, 0, 1)
                rgb_img_color = (rgb_img * 255).astype(np.uint8)

                # print(rgb_img_color.shape, pred_img_color.shape, seg_color.shape)
                # save images in a single image
                combined_img = cv2.hconcat([rgb_img_color, pred_img_color])
                # to rgb instead of bgr
                combined_img = cv2.cvtColor(combined_img, cv2.COLOR_BGR2RGB)
                destination = os.path.join(self.vis_dir, f"test_{self.config.modality}_{self.config.domain}/Test_Visualization_{idx}.png")
                os.makedirs(os.path.dirname(destination), exist_ok=True)    
                cv2.imwrite(destination, combined_img)
                print(f"Saved prediction and ground truth segmentation map {destination}")

                # save also ground thruth segmentation
                # segm = batch['gt_semantic_seg'][0][0].cpu().numpy()
                # destination = os.path.join(self.vis_dir, f"test_{self.config.modality}_{self.config.domain}/Test_Visualization_segment_{idx}.png")
                # cv2.imwrite(destination, segm)

                # log on wandb
                if self.config.use_wandb:
                    wandb.log({"eval/visualization": wandb.Image(destination)}, step=0)
