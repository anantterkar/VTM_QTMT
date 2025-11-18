"""
Training Script for MSE-CNN Multi-Stage Model

This script provides a comprehensive training pipeline for all stages of the MSE-CNN model.
It supports:
- Training individual stages or full multi-stage training
- Transfer learning from previous stages
- Configurable hyperparameters via command line or config file
- TensorBoard logging and visualization
- Model checkpointing with best/last model saving
- Multiple loss functions and optimizers
- Learning rate scheduling
- Comprehensive metrics (accuracy, F1, precision, recall, ROC, confusion matrices)
- Multi-threshold evaluation

Usage:
    python train.py --config config.yaml
    python train.py --stage 6 --epochs 100 --batch_size 32 --lr 0.001
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import classification_report
import argparse
import yaml
import time
import datetime
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import custom modules
try:
    import custom_dataset
    import train_model_utils
    import msecnn
    import utils
except ImportError as e:
    raise ImportError(
        f"Failed to import required modules: {e}\n"
        "Please ensure all custom modules (custom_dataset, train_model_utils, "
        "msecnn, utils) are available in the current directory or PYTHONPATH."
    )


class MSECNNTrainer:
    """Main trainer class for MSE-CNN model"""
    
    def __init__(self, config):
        """
        Initialize trainer with configuration
        
        Args:
            config (dict): Configuration dictionary with training parameters
        """
        self.config = config
        self.stage = config['stage']
        self.device = self._setup_device()
        self.writer = self._setup_tensorboard()
        self.models = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.train_loader = None
        self.val_loader = None
        self.best_metric = -1
        self.epoch = 0
        
        # Counters for TensorBoard
        self.cnt_train = 0
        self.cnt_val_train = 0
        self.cnt_val_test = 0
        
        # Create output directories
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"Initialized trainer for Stage {self.stage}")
        print(f"Using device: {self.device}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def _setup_device(self):
        """Setup compute device"""
        if self.config.get('device') == 'cpu':
            return torch.device('cpu')
        elif torch.cuda.is_available():
            device_id = self.config.get('device_id', 0)
            return torch.device(f'cuda:{device_id}')
        else:
            print("CUDA not available, using CPU")
            return torch.device('cpu')
    
    def _setup_tensorboard(self):
        """Setup TensorBoard writer"""
        log_dir = Path(self.config.get('log_dir', 'runs'))
        experiment_name = self.config.get('experiment_name', f'msecnn_stg{self.stage}')
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        full_log_dir = log_dir / f"{experiment_name}_{timestamp}"
        return SummaryWriter(str(full_log_dir))
    
    def setup_model(self):
        """Initialize model architecture"""
        qp = self.config.get('qp', 32)
        
        # Initialize all stages
        stg1_2 = msecnn.MseCnnStg1(device=self.device, QP=qp).to(self.device)
        stg3 = msecnn.MseCnnStgX(device=self.device, QP=qp).to(self.device)
        stg4 = msecnn.MseCnnStgX(device=self.device, QP=qp).to(self.device)
        stg5 = msecnn.MseCnnStgX(device=self.device, QP=qp).to(self.device)
        stg6 = msecnn.MseCnnStgX(device=self.device, QP=qp).to(self.device)
        
        self.models = [stg1_2, stg3, stg4, stg5, stg6]
        
        # Load pretrained weights if specified
        if self.config.get('load_pretrained', False):
            self._load_pretrained_weights()
        
        print(f"Model initialized with {self._count_parameters()} parameters")
    
    def _count_parameters(self):
        """Count total trainable parameters"""
        if self.models is None:
            return 0
        total = sum(p.numel() for model in self.models for p in model.parameters() if p.requires_grad)
        return total
    
    def _load_pretrained_weights(self):
        """Load pretrained weights for transfer learning"""
        pretrained_path = self.config.get('pretrained_path')
        if not pretrained_path:
            print("Warning: load_pretrained=True but no pretrained_path specified")
            return
        
        pretrained_path = Path(pretrained_path)
        if not pretrained_path.exists():
            print(f"Warning: Pretrained path {pretrained_path} does not exist")
            return
        
        # Determine which stages to load
        load_mode = self.config.get('load_mode', 'all')  # 'all', 'previous', 'stage'
        
        try:
            if load_mode == 'all':
                # Load all stages
                self.models = train_model_utils.load_model_parameters_eval(
                    self.models, str(pretrained_path), self.device
                )
                print(f"Loaded all stages from {pretrained_path}")
            elif load_mode == 'previous':
                # Load stages up to current stage - 1
                self.models = train_model_utils.load_model_stg_5_stg_6(
                    self.models, str(pretrained_path), self.device
                )
                print(f"Loaded previous stages from {pretrained_path}")
            else:
                print(f"Unknown load_mode: {load_mode}")
        except Exception as e:
            print(f"Error loading pretrained weights: {e}")
    
    def setup_data(self):
        """Setup dataloaders"""
        batch_size = self.config.get('batch_size', 32)
        num_workers = self.config.get('num_workers', 4)
        
        # Get dataset paths
        train_path = self.config.get('train_data_path')
        val_path = self.config.get('val_data_path')
        
        if not train_path or not val_path:
            raise ValueError("train_data_path and val_data_path must be specified in config")
        
        # Select appropriate dataset class based on stage
        dataset_class = self._get_dataset_class()
        sampler_class = self._get_sampler_class()
        
        # Create datasets
        train_data = dataset_class(files_path=train_path)
        val_data = dataset_class(files_path=val_path)
        
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        # Create samplers if available
        if sampler_class is not None:
            batch_sampler_train = sampler_class(train_data, batch_size)
            batch_sampler_val = sampler_class(val_data, batch_size)
            self.train_loader = DataLoader(
                train_data, num_workers=num_workers, batch_sampler=batch_sampler_train
            )
            self.val_loader = DataLoader(
                val_data, num_workers=num_workers, batch_sampler=batch_sampler_val
            )
        else:
            # Use standard DataLoader
            self.train_loader = DataLoader(
                train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers
            )
            self.val_loader = DataLoader(
                val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
    
    def _get_dataset_class(self):
        """Get appropriate dataset class for the stage"""
        stage_to_dataset = {
            2: custom_dataset.CUDatasetStg2Compl,
            3: custom_dataset.CUDatasetStg3Compl,
            4: custom_dataset.CUDatasetStg4Compl,
            5: custom_dataset.CUDatasetStg5Compl,
            6: custom_dataset.CUDatasetStg6Compl,
        }
        return stage_to_dataset.get(self.stage, custom_dataset.CUDatasetStg6Compl)
    
    def _get_sampler_class(self):
        """Get appropriate sampler class for the stage"""
        if self.stage in [4, 5, 6]:
            stage_to_sampler = {
                4: custom_dataset.SamplerStg4,
                5: custom_dataset.SamplerStg5,
                6: custom_dataset.SamplerStg6,
            }
            return stage_to_sampler.get(self.stage)
        return None
    
    def setup_optimizer(self):
        """Setup optimizer and learning rate scheduler"""
        lr = self.config.get('learning_rate', 0.001)
        optimizer_type = self.config.get('optimizer', 'adam').lower()
        
        # Only optimize the target stage
        target_stage_idx = min(self.stage - 2, 4)  # stage 2 -> idx 0, stage 6 -> idx 4
        trainable_params = self.models[target_stage_idx].parameters()
        
        # Create optimizer
        if optimizer_type == 'adam':
            self.optimizer = torch.optim.Adam(trainable_params, lr=lr)
        elif optimizer_type == 'sgd':
            momentum = self.config.get('momentum', 0.9)
            self.optimizer = torch.optim.SGD(trainable_params, lr=lr, momentum=momentum)
        elif optimizer_type == 'adamw':
            weight_decay = self.config.get('weight_decay', 0.01)
            self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        
        # Setup learning rate scheduler
        scheduler_type = self.config.get('scheduler', 'exponential').lower()
        if scheduler_type == 'exponential':
            decay = self.config.get('lr_decay', 0.01)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        elif scheduler_type == 'step':
            step_size = self.config.get('lr_step_size', 30)
            gamma = self.config.get('lr_gamma', 0.1)
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size, gamma)
        elif scheduler_type == 'cosine':
            T_max = self.config.get('epochs', 100)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max)
        else:
            self.scheduler = None
        
        print(f"Optimizer: {optimizer_type}, LR: {lr}")
        if self.scheduler:
            print(f"Scheduler: {scheduler_type}")
    
    def setup_loss(self):
        """Setup loss function"""
        loss_type = self.config.get('loss_type', 'mse').lower()
        beta = self.config.get('beta', 1.0)
        
        if loss_type == 'mse':
            self.loss_fn = msecnn.LossFunctionMSE(beta=beta)
        elif loss_type == 'mse_ratios':
            # Would need class ratios from data
            self.loss_fn = msecnn.LossFunctionMSE_Ratios(beta=beta)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        print(f"Loss function: {loss_type}, beta: {beta}")
    
    def train_epoch(self):
        """Train for one epoch"""
        # Set model modes
        target_stage_idx = min(self.stage - 2, 4)
        for i, model in enumerate(self.models):
            if i == target_stage_idx:
                model.train()
            else:
                model.eval()
        
        epoch_losses = {'total': [], 'ce': [], 'rd': []}
        epoch_start = time.time()
        
        for batch_idx, sample_batch in enumerate(self.train_loader):
            # Parse batch data
            data = self._parse_batch(sample_batch)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass through all stages
            predictions = self._forward_pass(data)
            
            # Get final prediction from target stage
            final_pred = predictions[target_stage_idx]
            
            # Compute loss
            loss, loss_ce, loss_rd = self.loss_fn(final_pred, data['target'], data['rds'])
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Record losses
            epoch_losses['total'].append(loss.item())
            epoch_losses['ce'].append(loss_ce.item())
            epoch_losses['rd'].append(loss_rd.item())
            self.cnt_train += 1
            
            # Print progress
            if (batch_idx + 1) % self.config.get('print_freq', 10) == 0:
                progress = (batch_idx + 1) / len(self.train_loader) * 100
                avg_loss = np.mean(epoch_losses['total'][-10:])
                print(f"  [{progress:5.1f}%] Loss: {avg_loss:.4f}")
        
        # Compute epoch statistics
        mean_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        epoch_time = time.time() - epoch_start
        
        # Log to TensorBoard
        self.writer.add_scalars(
            'Losses/train',
            {
                'total': mean_losses['total'],
                'ce': mean_losses['ce'],
                'rd': mean_losses['rd']
            },
            self.epoch
        )
        
        print(f"  Train Loss: {mean_losses['total']:.4f} (CE: {mean_losses['ce']:.4f}, "
              f"RD: {mean_losses['rd']:.4f}) - Time: {epoch_time:.1f}s")
        
        return mean_losses
    
    def validate(self, loader, split_name='val'):
        """Validate on given dataloader"""
        # Set all models to eval mode
        for model in self.models:
            model.eval()
        
        target_stage_idx = min(self.stage - 2, 4)
        
        epoch_losses = {'total': [], 'ce': [], 'rd': []}
        all_predictions = []
        all_targets = []
        all_pred_probs = []
        all_target_onehot = []
        
        with torch.no_grad():
            for batch_idx, sample_batch in enumerate(loader):
                # Parse batch data
                data = self._parse_batch(sample_batch)
                
                # Forward pass
                predictions = self._forward_pass(data)
                final_pred = predictions[target_stage_idx]
                
                # Compute loss
                loss, loss_ce, loss_rd = self.loss_fn(final_pred, data['target'], data['rds'])
                
                epoch_losses['total'].append(loss.item())
                epoch_losses['ce'].append(loss_ce.item())
                epoch_losses['rd'].append(loss_rd.item())
                
                # Store predictions and targets
                pred_classes = train_model_utils.obtain_mode(final_pred)
                target_classes = train_model_utils.obtain_mode(data['target'])
                
                all_predictions.extend(pred_classes.cpu().tolist())
                all_targets.extend(target_classes.cpu().tolist())
                all_pred_probs.extend(final_pred.cpu().tolist())
                all_target_onehot.extend(data['target'].cpu().tolist())
        
        # Compute metrics
        mean_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        metrics = self._compute_metrics(all_predictions, all_targets, all_pred_probs, all_target_onehot)
        
        # Log to TensorBoard
        self.writer.add_scalars(
            f'Losses/{split_name}',
            {
                'total': mean_losses['total'],
                'ce': mean_losses['ce'],
                'rd': mean_losses['rd']
            },
            self.epoch
        )
        
        self.writer.add_scalars(
            f'Metrics/{split_name}',
            {
                'accuracy': metrics['accuracy'],
                'f1': metrics['f1'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'top2_acc': metrics['top2_acc'],
                'top3_acc': metrics['top3_acc']
            },
            self.epoch
        )
        
        # Confusion matrix
        conf_mat = train_model_utils.compute_conf_matrix(all_predictions, all_targets)
        self.writer.add_figure(f'ConfusionMatrix/{split_name}', conf_mat, self.epoch)
        plt.close()
        
        # ROC curve
        roc_fig = train_model_utils.compute_ROC_curve(
            all_pred_probs, all_target_onehot, all_predictions
        )
        self.writer.add_figure(f'ROC/{split_name}', roc_fig, self.epoch)
        plt.close()
        
        print(f"  {split_name.capitalize()} Loss: {mean_losses['total']:.4f} "
              f"(CE: {mean_losses['ce']:.4f}, RD: {mean_losses['rd']:.4f})")
        print(f"  Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}, "
              f"Top-2: {metrics['top2_acc']:.4f}")
        
        return metrics, mean_losses
    
    def _parse_batch(self, sample_batch):
        """Parse batch data into dictionary"""
        # This parsing depends on the dataset structure
        # Adjust indices based on your dataset
        data = {}
        
        # CTU and geometric info
        data['ctu'] = torch.reshape(sample_batch[0], (-1, 1, 128, 128)).to(self.device)
        
        # Stage-specific positions and sizes
        data['pos_stg2'] = torch.reshape(sample_batch[1], (-1, 2)).to(self.device)
        data['pos_stg3'] = torch.reshape(sample_batch[2], (-1, 2)).to(self.device)
        data['pos_stg4'] = torch.reshape(sample_batch[3], (-1, 2)).to(self.device)
        data['pos_stg5'] = torch.reshape(sample_batch[4], (-1, 2)).to(self.device)
        data['pos_stg6'] = torch.reshape(sample_batch[5], (-1, 2)).to(self.device)
        
        data['size_stg2'] = torch.reshape(sample_batch[6], (-1, 2)).to(self.device)
        data['size_stg3'] = torch.reshape(sample_batch[7], (-1, 2)).to(self.device)
        data['size_stg4'] = torch.reshape(sample_batch[8], (-1, 2)).to(self.device)
        data['size_stg5'] = torch.reshape(sample_batch[9], (-1, 2)).to(self.device)
        data['size_stg6'] = torch.reshape(sample_batch[10], (-1, 2)).to(self.device)
        
        # Split decisions
        data['split_stg2'] = torch.reshape(sample_batch[11], (-1, 1)).to(self.device)
        data['split_stg3'] = torch.reshape(sample_batch[12], (-1, 1)).to(self.device)
        data['split_stg4'] = torch.reshape(sample_batch[13], (-1, 1)).to(self.device)
        data['split_stg5'] = torch.reshape(sample_batch[14], (-1, 1)).to(self.device)
        data['split_stg6'] = torch.reshape(sample_batch[15], (-1, 1)).to(self.device)
        
        # RD costs
        data['rds'] = torch.reshape(sample_batch[16], (-1, 6)).to(torch.float64).to(self.device)
        
        # Target (one-hot encoded)
        target_raw = data['split_stg6']  # Use appropriate stage split
        data['target'] = train_model_utils.one_hot_enc(target_raw).to(self.device)
        
        return data
    
    def _forward_pass(self, data):
        """Forward pass through all stages"""
        predictions = []
        
        # Stage 1 and 2
        pred_stg2, features, ap = self.models[0](
            data['ctu'], data['size_stg2'], data['pos_stg2']
        )
        predictions.append(pred_stg2)
        
        # Stage 3
        pred_stg3, features, ap = self.models[1](
            features, ap, data['split_stg2'], data['size_stg3'], data['pos_stg3']
        )
        predictions.append(pred_stg3)
        
        # Stage 4
        pred_stg4, features, ap = self.models[2](
            features, ap, data['split_stg3'], data['size_stg4'], data['pos_stg4']
        )
        predictions.append(pred_stg4)
        
        # Stage 5
        pred_stg5, features, ap = self.models[3](
            features, ap, data['split_stg4'], data['size_stg5'], data['pos_stg5']
        )
        predictions.append(pred_stg5)
        
        # Stage 6
        pred_stg6, features, ap = self.models[4](
            features, ap, data['split_stg5'], data['size_stg6'], data['pos_stg6']
        )
        predictions.append(pred_stg6)
        
        return predictions
    
    def _compute_metrics(self, predictions, targets, pred_probs, target_onehot):
        """Compute evaluation metrics"""
        metrics = {}
        
        # Basic metrics
        f1, recall, precision, accuracy = train_model_utils.model_simple_metrics(
            predictions, targets
        )
        metrics['f1'] = f1
        metrics['recall'] = recall
        metrics['precision'] = precision
        metrics['accuracy'] = accuracy
        
        # Top-k accuracies
        pred_tensor = torch.tensor(pred_probs)
        target_tensor = torch.tensor(targets)
        metrics['top2_acc'] = train_model_utils.compute_top_k_accuracy(pred_tensor, target_tensor, 2)
        metrics['top3_acc'] = train_model_utils.compute_top_k_accuracy(pred_tensor, target_tensor, 3)
        
        # Multi-threshold performance
        pred_thresh_03 = utils.multi_thresholding(0.3, pred_tensor)
        metrics['multi_thresh_03'] = train_model_utils.compute_multi_thres_performance(
            pred_thresh_03, targets
        )
        pred_thresh_05 = utils.multi_thresholding(0.5, pred_tensor)
        metrics['multi_thresh_05'] = train_model_utils.compute_multi_thres_performance(
            pred_thresh_05, targets
        )
        
        return metrics
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        # Construct filename
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        exp_name = self.config.get('experiment_name', f'stg{self.stage}')
        
        if is_best:
            filename = f"best_{exp_name}_epoch{self.epoch}.pth"
        else:
            filename = f"last_{exp_name}_epoch{self.epoch}.pth"
        
        checkpoint_path = self.checkpoint_dir / filename
        
        # Save each stage
        for idx, model in enumerate(self.models):
            stage_path = checkpoint_path.parent / f"{checkpoint_path.stem}_stg{idx}{checkpoint_path.suffix}"
            train_model_utils.save_model_parameters(
                str(self.checkpoint_dir), stage_path.name, model
            )
        
        # Save training state
        state = {
            'epoch': self.epoch,
            'config': self.config,
            'best_metric': self.best_metric,
            'optimizer_state': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state': self.scheduler.state_dict() if self.scheduler else None,
        }
        state_path = checkpoint_path.parent / f"{checkpoint_path.stem}_state.pth"
        torch.save(state, state_path)
        
        print(f"  Saved checkpoint: {checkpoint_path.name}")
    
    def train(self):
        """Main training loop"""
        epochs = self.config.get('epochs', 100)
        early_stop_patience = self.config.get('early_stop_patience', 0)
        decay_every = self.config.get('decay_every', 30)
        
        print(f"\n{'='*60}")
        print(f"Starting training for {epochs} epochs")
        print(f"{'='*60}\n")
        
        patience_counter = 0
        
        for epoch in range(epochs):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_losses = self.train_epoch()
            
            # Validate on train set
            print("Validating on train set:")
            train_metrics, _ = self.validate(self.train_loader, 'train')
            
            # Validate on val set
            print("Validating on validation set:")
            val_metrics, val_losses = self.validate(self.val_loader, 'val')
            
            # Print classification report
            if (epoch + 1) % self.config.get('report_freq', 10) == 0:
                print("\nDetailed Classification Report:")
                # Would need to store predictions for this
            
            # Check for improvement
            current_metric = val_metrics[self.config.get('monitor_metric', 'f1')]
            if current_metric > self.best_metric:
                self.best_metric = current_metric
                self.save_checkpoint(is_best=True)
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Save last checkpoint
            if (epoch + 1) % self.config.get('save_freq', 5) == 0:
                self.save_checkpoint(is_best=False)
            
            # Learning rate decay
            if self.scheduler and (epoch + 1) % decay_every == 0:
                old_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step()
                new_lr = self.optimizer.param_groups[0]['lr']
                print(f"\nLearning rate: {old_lr:.6f} -> {new_lr:.6f}")
            
            # Early stopping
            if early_stop_patience > 0 and patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered after {patience_counter} epochs without improvement")
                break
        
        print(f"\n{'='*60}")
        print(f"Training completed!")
        print(f"Best {self.config.get('monitor_metric', 'f1')}: {self.best_metric:.4f}")
        print(f"{'='*60}\n")
        
        # Close TensorBoard writer
        self.writer.flush()
        self.writer.close()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_default_config():
    """Create default configuration"""
    return {
        # Model configuration
        'stage': 6,
        'qp': 32,
        
        # Training configuration
        'epochs': 100,
        'batch_size': 32,
        'learning_rate': 0.001,
        'optimizer': 'adam',
        'scheduler': 'exponential',
        'lr_decay': 0.01,
        'decay_every': 30,
        'beta': 1.0,
        'loss_type': 'mse',
        
        # Data configuration
        'train_data_path': None,
        'val_data_path': None,
        'num_workers': 4,
        
        # Device configuration
        'device': 'cuda',
        'device_id': 0,
        
        # Checkpoint configuration
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'runs',
        'experiment_name': None,
        'save_freq': 5,
        'monitor_metric': 'f1',
        
        # Pretrained weights
        'load_pretrained': False,
        'pretrained_path': None,
        'load_mode': 'all',  # 'all', 'previous', 'stage'
        
        # Logging
        'print_freq': 10,
        'report_freq': 10,
        
        # Early stopping
        'early_stop_patience': 0,  # 0 = disabled
    }


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Train MSE-CNN Model')
    
    # Configuration
    parser.add_argument('--config', type=str, help='Path to config YAML file')
    
    # Model
    parser.add_argument('--stage', type=int, choices=[2, 3, 4, 5, 6], help='Stage to train')
    parser.add_argument('--qp', type=int, default=32, help='Quantization parameter')
    
    # Training
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--beta', type=float, help='Loss beta parameter')
    parser.add_argument('--optimizer', type=str, choices=['adam', 'sgd', 'adamw'], help='Optimizer')
    
    # Data
    parser.add_argument('--train_data', type=str, help='Path to training data')
    parser.add_argument('--val_data', type=str, help='Path to validation data')
    parser.add_argument('--num_workers', type=int, help='Number of data loading workers')
    
    # Device
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], help='Device to use')
    parser.add_argument('--device_id', type=int, help='CUDA device ID')
    
    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, help='Checkpoint directory')
    parser.add_argument('--experiment_name', type=str, help='Experiment name')
    parser.add_argument('--load_pretrained', action='store_true', help='Load pretrained weights')
    parser.add_argument('--pretrained_path', type=str, help='Path to pretrained weights')
    
    args = parser.parse_args()
    
    # Load or create configuration
    if args.config:
        print(f"Loading configuration from {args.config}")
        config = load_config(args.config)
    else:
        config = create_default_config()
    
    # Override config with command line arguments
    for key, value in vars(args).items():
        if value is not None and key != 'config':
            if key == 'lr':
                config['learning_rate'] = value
            elif key == 'train_data':
                config['train_data_path'] = value
            elif key == 'val_data':
                config['val_data_path'] = value
            else:
                config[key] = value
    
    # Validate configuration
    if not config.get('train_data_path') or not config.get('val_data_path'):
        parser.error("train_data_path and val_data_path must be specified (via config or command line)")
    
    if not config.get('stage'):
        parser.error("stage must be specified (via config or command line)")
    
    # Set experiment name if not provided
    if not config.get('experiment_name'):
        config['experiment_name'] = f"msecnn_stg{config['stage']}_qp{config['qp']}"
    
    # Print configuration
    print("\n" + "="*60)
    print("Configuration:")
    print("="*60)
    for key, value in sorted(config.items()):
        print(f"  {key}: {value}")
    print("="*60 + "\n")
    
    # Save configuration
    config_save_path = Path(config['checkpoint_dir']) / f"{config['experiment_name']}_config.json"
    config_save_path.parent.mkdir(exist_ok=True, parents=True)
    with open(config_save_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Configuration saved to {config_save_path}\n")
    
    # Create trainer and run
    trainer = MSECNNTrainer(config)
    trainer.setup_model()
    trainer.setup_data()
    trainer.setup_optimizer()
    trainer.setup_loss()
    trainer.train()


if __name__ == "__main__":
    main()
