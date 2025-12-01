"""
训练脚本 (使用模块化代码)

使用方法:
    python train_modular.py
"""

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

# 导入自定义模块
from models import SimAMConvGRU, hybrid_loss, save_checkpoint
from evaluation import calculate_metrics


# 配置
CONFIG = {
    'input_channels': 3,
    'hidden_channels': [64, 32],
    'forecast_steps': 3,
    'dropout_rate': 0.3,
    'attention_type': 'simam',  # 'simam', 'cbam', 'eca', 'none'
    
    'batch_size': 4,
    'num_epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    
    'early_stopping_patience': 15,
    
    'nll_weight': 0.1,
    'mse_weight': 0.6,
    'mae_weight': 0.3,
    
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'save_dir': 'results/models'
}


class OceanDataset(Dataset):
    """海洋数据集"""
    
    def __init__(self, data_path=None, split='train'):
        if data_path and Path(data_path).exists():
            # TODO: 加载实际数据
            pass
        else:
            # 使用测试数据
            print(f"⚠️  使用测试数据 - {split} set")
            n_samples = 100 if split == 'train' else 20
            self.inputs = torch.randn(n_samples, 6, 3, 32, 32)
            self.targets = torch.randn(n_samples, 3, 1, 32, 32)
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def train_epoch(model, dataloader, optimizer, config):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    total_nll = 0
    total_mse = 0
    total_mae = 0
    
    for inputs, targets in dataloader:
        inputs = inputs.to(config['device'])
        targets = targets.to(config['device'])
        
        optimizer.zero_grad()
        
        # Forward
        pred_mean, pred_var = model(inputs)
        
        # Loss
        loss, loss_dict = hybrid_loss(
            pred_mean, pred_var, targets,
            nll_weight=config['nll_weight'],
            mse_weight=config['mse_weight'],
            mae_weight=config['mae_weight']
        )
        
        # Backward
        loss.backward()
        optimizer.step()
        
        total_loss += loss_dict['total']
        total_nll += loss_dict['nll']
        total_mse += loss_dict['mse']
        total_mae += loss_dict['mae']
    
    n_batches = len(dataloader)
    return {
        'total': total_loss / n_batches,
        'nll': total_nll / n_batches,
        'mse': total_mse / n_batches,
        'mae': total_mae / n_batches
    }


def validate(model, dataloader, config):
    """验证"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(config['device'])
            targets = targets.to(config['device'])
            
            pred_mean, pred_var = model(inputs)
            
            loss, _ = hybrid_loss(
                pred_mean, pred_var, targets,
                nll_weight=config['nll_weight'],
                mse_weight=config['mse_weight'],
                mae_weight=config['mae_weight']
            )
            
            total_loss += loss.item()
            all_preds.append(pred_mean.cpu())
            all_targets.append(targets.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    metrics = calculate_metrics(all_preds, all_targets)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics


def main():
    print("="*70)
    print("SimAM-ConvGRU 训练脚本")
    print("="*70)
    print(f"\n配置:")
    print(f"  注意力类型: {CONFIG['attention_type']}")
    print(f"  设备: {CONFIG['device']}")
    print(f"  批次大小: {CONFIG['batch_size']}")
    print(f"  学习率: {CONFIG['learning_rate']}")
    
    # 创建目录
    Path(CONFIG['save_dir']).mkdir(parents=True, exist_ok=True)
    
    # 数据
    train_dataset = OceanDataset(split='train')
    val_dataset = OceanDataset(split='val')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size']
    )
    
    # 模型
    model = SimAMConvGRU(
        input_channels=CONFIG['input_channels'],
        hidden_channels=CONFIG['hidden_channels'],
        forecast_steps=CONFIG['forecast_steps'],
        dropout_rate=CONFIG['dropout_rate'],
        attention_type=CONFIG['attention_type']
    ).to(CONFIG['device'])
    
    print(f"\n模型参数量: {model.count_parameters():,}")
    
    # 优化器
    optimizer = optim.Adam(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # 训练
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("\n开始训练...")
    print("-"*70)
    
    for epoch in range(CONFIG['num_epochs']):
        # 训练
        train_metrics = train_epoch(model, train_loader, optimizer, CONFIG)
        
        # 验证
        val_metrics = validate(model, val_loader, CONFIG)
        
        print(f"Epoch {epoch+1:3d}/{CONFIG['num_epochs']} | "
              f"Train Loss: {train_metrics['total']:.6f} | "
              f"Val Loss: {val_metrics['loss']:.6f} | "
              f"Val R²: {val_metrics['r2']:.4f}")
        
        # Early stopping
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            
            # 保存最佳模型
            save_path = f"{CONFIG['save_dir']}/best_{CONFIG['attention_type']}_model.pth"
            save_checkpoint(model, optimizer, epoch, best_val_loss, save_path)
            print(f"   ✅ 保存最佳模型: {save_path}")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['early_stopping_patience']:
                print(f"\n   ⏹️  Early stopping at epoch {epoch+1}")
                break
    
    print("\n" + "="*70)
    print("✅ 训练完成!")
    print(f"最佳验证损失: {best_val_loss:.6f}")
    print("="*70)


if __name__ == "__main__":
    main()
