"""
Models Module
包含所有模型架构和注意力机制

包括：
- 3种注意力机制：SimAM, CBAM, ECA
- ConvGRU单元
- 完整的预测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# =====================================================================
# Part 1: Attention Mechanisms (3种注意力机制)
# =====================================================================

class SimAM(nn.Module):
    """
    Simple Attention Module - 无参数空间注意力
    
    Paper: SimAM: A Simple, Parameter-Free Attention Module for CNNs
    """
    
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        
        x_mean = x.mean(dim=[2, 3], keepdim=True)
        x_minus_mu_square = (x - x_mean).pow(2)
        variance = x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n
        x_norm = x_minus_mu_square / (4 * (variance + self.e_lambda)) + 0.5
        
        return x * self.activaton(x_norm)


class ChannelAttention(nn.Module):
    """通道注意力 (CBAM的一部分)"""
    
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = self.sigmoid(avg_out + max_out)
        return x * out


class SpatialAttention(nn.Module):
    """空间注意力 (CBAM的一部分)"""
    
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(x_cat))
        return x * out


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module - 通道+空间注意力
    
    Paper: CBAM: Convolutional Block Attention Module
    """
    
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ECA(nn.Module):
    """
    Efficient Channel Attention - 高效通道注意力
    
    Paper: ECA-Net: Efficient Channel Attention for Deep CNNs
    """
    
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Feature descriptor
        y = self.avg_pool(x)
        
        # Channel attention
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        
        # Multi-scale information fusion
        y = self.sigmoid(y)
        
        return x * y.expand_as(x)


# =====================================================================
# Part 2: ConvGRU Cell with Flexible Attention
# =====================================================================

class ConvGRUCell(nn.Module):
    """
    ConvGRU单元，支持多种注意力机制
    
    Args:
        input_channels: 输入通道数
        hidden_channels: 隐藏层通道数
        kernel_size: 卷积核大小
        attention_type: 注意力类型 ('simam', 'cbam', 'eca', 'none')
        attention_lambda: SimAM的lambda参数
    """
    
    def __init__(self, input_channels, hidden_channels, kernel_size=3, 
                 attention_type='simam', attention_lambda=1e-4):
        super().__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.padding = kernel_size // 2
        
        # Gates
        self.conv_gates = nn.Conv2d(
            input_channels + hidden_channels,
            2 * hidden_channels,
            kernel_size, padding=self.padding
        )
        
        # Candidate
        self.conv_candidate = nn.Conv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size, padding=self.padding
        )
        
        # Attention mechanism
        self.attention_type = attention_type.lower()
        if self.attention_type == 'simam':
            self.attention = SimAM(e_lambda=attention_lambda)
        elif self.attention_type == 'cbam':
            self.attention = CBAM(hidden_channels)
        elif self.attention_type == 'eca':
            self.attention = ECA(hidden_channels)
        elif self.attention_type == 'none':
            self.attention = None
        else:
            raise ValueError(f"Unknown attention type: {attention_type}")

    def forward(self, x, h_prev):
        # Apply attention
        h_attended = self.attention(h_prev) if self.attention else h_prev
        
        # Gates
        combined = torch.cat([x, h_attended], dim=1)
        gates = self.conv_gates(combined)
        reset_gate, update_gate = gates.chunk(2, dim=1)
        reset_gate = torch.sigmoid(reset_gate)
        update_gate = torch.sigmoid(update_gate)
        
        # Candidate
        combined_candidate = torch.cat([x, reset_gate * h_attended], dim=1)
        candidate = torch.tanh(self.conv_candidate(combined_candidate))
        
        # New hidden
        h_new = (1 - update_gate) * h_prev + update_gate * candidate
        return h_new

    def init_hidden(self, batch_size, height, width, device='cuda'):
        return torch.zeros(batch_size, self.hidden_channels, height, width, device=device)


# =====================================================================
# Part 3: Complete Forecast Model
# =====================================================================

class SimAMConvGRU(nn.Module):
    """
    完整的海洋叶绿素预测模型
    
    特性：
    - 支持多种注意力机制
    - 双输出：均值和方差
    - 自回归预测
    
    Args:
        input_channels: 输入通道数 (3: chl, sst, sss)
        hidden_channels: 隐藏层通道数列表
        forecast_steps: 预测步数
        dropout_rate: Dropout率
        attention_type: 注意力类型
    """
    
    def __init__(self, input_channels=3, hidden_channels=[64, 32], 
                 forecast_steps=3, dropout_rate=0.3, attention_type='simam'):
        super().__init__()
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.num_layers = len(hidden_channels)
        self.forecast_steps = forecast_steps
        self.attention_type = attention_type
        
        # Build ConvGRU cells
        self.cells = nn.ModuleList()
        for i in range(self.num_layers):
            in_ch = input_channels if i == 0 else hidden_channels[i-1]
            cell = ConvGRUCell(in_ch, hidden_channels[i], 
                              kernel_size=3, attention_type=attention_type)
            self.cells.append(cell)
        
        # Dropout
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else None
        
        # Decoders
        final_hidden = hidden_channels[-1]
        self.decoder_mean = nn.Sequential(
            nn.Conv2d(final_hidden, final_hidden // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(final_hidden // 2, 1, 1)
        )
        
        self.decoder_var = nn.Sequential(
            nn.Conv2d(final_hidden, final_hidden // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(final_hidden // 2, 1, 1)
        )

    def forward(self, x, hidden_states=None):
        """
        Args:
            x: 输入 (B, T_in, C, H, W)
            hidden_states: 初始隐藏状态 (可选)
        
        Returns:
            pred_mean: 预测均值 (B, T_out, 1, H, W)
            pred_var: 预测方差 (B, T_out, 1, H, W)
        """
        batch_size, seq_len, _, height, width = x.size()
        device = x.device
        
        # Initialize hidden states
        if hidden_states is None:
            hidden_states = [
                cell.init_hidden(batch_size, height, width, device)
                for cell in self.cells
            ]
        
        # Encode
        for t in range(seq_len):
            x_t = x[:, t]
            for layer_idx, cell in enumerate(self.cells):
                hidden_states[layer_idx] = cell(x_t, hidden_states[layer_idx])
                if self.dropout and layer_idx < self.num_layers - 1:
                    x_t = self.dropout(hidden_states[layer_idx])
                else:
                    x_t = hidden_states[layer_idx]
        
        # Decode
        pred_means, pred_vars = [], []
        h_final = hidden_states[-1]
        
        for t in range(self.forecast_steps):
            mean_t = self.decoder_mean(h_final)
            log_var_t = self.decoder_var(h_final)
            var_t = torch.exp(log_var_t).clamp(min=0.05, max=0.3)
            
            pred_means.append(mean_t)
            pred_vars.append(var_t)
            
            # Autoregressive
            x_next = mean_t.repeat(1, self.input_channels, 1, 1)
            for layer_idx, cell in enumerate(self.cells):
                hidden_states[layer_idx] = cell(x_next, hidden_states[layer_idx])
                x_next = hidden_states[layer_idx]
            h_final = hidden_states[-1]
        
        pred_mean = torch.stack(pred_means, dim=1)
        pred_var = torch.stack(pred_vars, dim=1)
        
        return pred_mean, pred_var
    
    def count_parameters(self):
        """计算模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =====================================================================
# Loss Functions
# =====================================================================

def hybrid_loss(pred_mean, pred_var, target, 
                nll_weight=0.1, mse_weight=0.6, mae_weight=0.3):
    """
    混合损失函数
    
    Args:
        pred_mean: 预测均值
        pred_var: 预测方差
        target: 真实值
        nll_weight: NLL权重
        mse_weight: MSE权重
        mae_weight: MAE权重
    
    Returns:
        total_loss: 总损失
        loss_dict: 各项损失的字典
    """
    valid_mask = ~torch.isnan(target)
    
    # NLL (Negative Log Likelihood)
    var_clamped = torch.clamp(pred_var, min=0.05, max=0.3)
    squared_error = (target - pred_mean) ** 2
    nll = 0.5 * (torch.log(var_clamped) + squared_error / var_clamped)
    nll = nll[valid_mask].mean()
    
    # MSE
    mse = F.mse_loss(pred_mean[valid_mask], target[valid_mask])
    
    # MAE
    mae = F.l1_loss(pred_mean[valid_mask], target[valid_mask])
    
    total_loss = nll_weight * nll + mse_weight * mse + mae_weight * mae
    
    loss_dict = {
        'nll': nll.item(),
        'mse': mse.item(),
        'mae': mae.item(),
        'total': total_loss.item()
    }
    
    return total_loss, loss_dict


# =====================================================================
# Utility Functions
# =====================================================================

def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """保存模型检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, filepath)


def load_checkpoint(filepath, model, optimizer=None):
    """加载模型检查点"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def extract_attention_weights(model, input_data):
    """
    提取注意力权重用于可视化
    
    Args:
        model: 模型
        input_data: 输入数据 (B, T, C, H, W)
    
    Returns:
        attention_weights: 注意力权重字典 {layer_name: tensor}
    """
    attention_weights = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            if hasattr(module, 'attention') and module.attention is not None:
                # 对于SimAM，直接使用输出作为权重
                attention_weights[name] = output.detach()
        return hook
    
    # 注册钩子
    hooks = []
    for i, cell in enumerate(model.cells):
        hook = cell.register_forward_hook(hook_fn(f'layer_{i}'))
        hooks.append(hook)
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        _ = model(input_data)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    return attention_weights


# =====================================================================
# Testing
# =====================================================================

if __name__ == "__main__":
    print("="*70)
    print("模型模块测试")
    print("="*70)
    
    # 1. 测试注意力机制
    print("\n1. 测试注意力机制...")
    x = torch.randn(2, 64, 32, 32)
    
    simam = SimAM()
    cbam = CBAM(64)
    eca = ECA(64)
    
    out_simam = simam(x)
    out_cbam = cbam(x)
    out_eca = eca(x)
    
    print(f"   ✅ SimAM: {out_simam.shape}")
    print(f"   ✅ CBAM: {out_cbam.shape}")
    print(f"   ✅ ECA: {out_eca.shape}")
    
    # 2. 测试ConvGRU Cell
    print("\n2. 测试ConvGRU Cell...")
    cell = ConvGRUCell(3, 64, attention_type='simam')
    x = torch.randn(2, 3, 32, 32)
    h = cell.init_hidden(2, 32, 32, device='cpu')
    h_new = cell(x, h)
    print(f"   ✅ ConvGRUCell: {h_new.shape}")
    
    # 3. 测试完整模型
    print("\n3. 测试完整模型...")
    for attn in ['none', 'simam', 'cbam', 'eca']:
        model = SimAMConvGRU(attention_type=attn)
        x_test = torch.randn(1, 6, 3, 32, 32)
        mean, var = model(x_test)
        params = model.count_parameters()
        print(f"   ✅ {attn.upper()}: 参数量={params:,}, 输出={mean.shape}")
    
    # 4. 测试损失函数
    print("\n4. 测试损失函数...")
    pred_mean = torch.randn(2, 3, 1, 32, 32)
    pred_var = torch.rand(2, 3, 1, 32, 32) * 0.2 + 0.05
    target = torch.randn(2, 3, 1, 32, 32)
    loss, loss_dict = hybrid_loss(pred_mean, pred_var, target)
    print(f"   ✅ Hybrid Loss: {loss.item():.6f}")
    print(f"      - NLL: {loss_dict['nll']:.6f}")
    print(f"      - MSE: {loss_dict['mse']:.6f}")
    print(f"      - MAE: {loss_dict['mae']:.6f}")
    
    # 5. 测试注意力权重提取
    print("\n5. 测试注意力权重提取...")
    model = SimAMConvGRU(attention_type='simam')
    x_test = torch.randn(1, 6, 3, 32, 32)
    weights = extract_attention_weights(model, x_test)
    print(f"   ✅ 提取到 {len(weights)} 层的注意力权重")
    
    print("\n" + "="*70)
    print("✅ 模型模块测试通过!")
    print("="*70)
