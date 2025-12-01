"""
Evaluation Module
包含所有评估指标和分析工具

包括：
- 基础评估指标 (RMSE, MAE, R², NSE, Correlation)
- 不确定性评估 (CRPS, 预测区间覆盖率)
- SHAP特征重要性分析
- 可视化工具 (泰勒图)
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt


# =====================================================================
# Part 1: Basic Evaluation Metrics
# =====================================================================

def calculate_metrics(pred, target):
    """
    计算基础评估指标
    
    Args:
        pred: 预测值 (tensor)
        target: 真实值 (tensor)
    
    Returns:
        dict: 包含各项指标的字典
    """
    # Mask valid values
    valid_mask = ~torch.isnan(target)
    pred_valid = pred[valid_mask].cpu().numpy()
    target_valid = target[valid_mask].cpu().numpy()
    
    # RMSE
    rmse = np.sqrt(np.mean((pred_valid - target_valid) ** 2))
    
    # MAE
    mae = np.mean(np.abs(pred_valid - target_valid))
    
    # R²
    ss_res = np.sum((target_valid - pred_valid) ** 2)
    ss_tot = np.sum((target_valid - np.mean(target_valid)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Pearson Correlation
    correlation = np.corrcoef(pred_valid, target_valid)[0, 1]
    
    # NSE (Nash-Sutcliffe Efficiency)
    nse = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # MAPE
    non_zero_mask = target_valid != 0
    if np.any(non_zero_mask):
        mape = np.mean(np.abs((target_valid[non_zero_mask] - pred_valid[non_zero_mask]) / 
                              target_valid[non_zero_mask])) * 100
    else:
        mape = np.nan
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'correlation': float(correlation),
        'nse': float(nse),
        'mape': float(mape)
    }


def calculate_metrics_by_timestep(pred, target, forecast_steps=3):
    """按预测步长分别计算指标"""
    results = {}
    
    for step in range(forecast_steps):
        pred_step = pred[:, step]
        target_step = target[:, step]
        metrics = calculate_metrics(pred_step, target_step)
        results[f'D+{step+1}'] = metrics
    
    return results


# =====================================================================
# Part 2: Uncertainty Quantification
# =====================================================================

def calculate_crps_gaussian(mean, std, observation):
    """计算CRPS (Continuous Ranked Probability Score)"""
    try:
        from scipy.stats import norm
    except ImportError:
        print("⚠️  需要安装scipy: pip install scipy")
        return np.nan
    
    # 去除NaN
    valid_mask = ~np.isnan(observation)
    mean = mean[valid_mask]
    std = std[valid_mask]
    observation = observation[valid_mask]
    
    # 避免除以0
    std = np.maximum(std, 1e-6)
    
    # 计算z值
    z = (observation - mean) / std
    
    # 计算CRPS
    crps = std * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    
    return float(np.mean(crps))


def calculate_prediction_interval_coverage(mean, std, observation, confidence=0.95):
    """计算预测区间覆盖率"""
    try:
        from scipy.stats import norm
    except ImportError:
        print("⚠️  需要安装scipy: pip install scipy")
        return np.nan
    
    # 去除NaN
    valid_mask = ~np.isnan(observation)
    mean = mean[valid_mask]
    std = std[valid_mask]
    observation = observation[valid_mask]
    
    # 计算置信区间
    z_score = norm.ppf((1 + confidence) / 2)
    lower = mean - z_score * std
    upper = mean + z_score * std
    
    # 检查覆盖
    covered = (observation >= lower) & (observation <= upper)
    coverage = np.mean(covered)
    
    return float(coverage)


def calculate_sharpness(std):
    """计算预测的锐度(Sharpness)"""
    valid_mask = ~np.isnan(std)
    return float(np.mean(std[valid_mask]))


def evaluate_uncertainty(pred_mean, pred_std, target, confidence_levels=[0.90, 0.95]):
    """完整的不确定性评估"""
    # 转换为numpy
    if torch.is_tensor(pred_mean):
        pred_mean = pred_mean.cpu().numpy()
    if torch.is_tensor(pred_std):
        pred_std = pred_std.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()
    
    # 展平
    pred_mean = pred_mean.flatten()
    pred_std = pred_std.flatten()
    target = target.flatten()
    
    results = {}
    
    # CRPS
    results['crps'] = calculate_crps_gaussian(pred_mean, pred_std, target)
    
    # 预测区间覆盖率
    for conf in confidence_levels:
        coverage = calculate_prediction_interval_coverage(
            pred_mean, pred_std, target, confidence=conf
        )
        results[f'coverage_{int(conf*100)}'] = coverage
    
    # 锐度
    results['sharpness'] = calculate_sharpness(pred_std)
    
    # 归一化锐度
    mae = np.mean(np.abs(target[~np.isnan(target)] - pred_mean[~np.isnan(target)]))
    results['normalized_sharpness'] = results['sharpness'] / mae if mae > 0 else np.nan
    
    return results


# =====================================================================
# Part 3: SHAP Analysis
# =====================================================================

def perform_shap_analysis(model, background_data, test_sample, feature_names=None):
    """使用SHAP进行特征重要性分析"""
    try:
        import shap
    except ImportError:
        print("⚠️  SHAP未安装: pip install shap")
        return None
    
    model.eval()
    device = next(model.parameters()).device
    
    # 定义预测函数
    def predict_fn(x):
        x_tensor = torch.FloatTensor(x).to(device)
        with torch.no_grad():
            mean, _ = model(x_tensor)
        return mean.cpu().numpy()
    
    # 准备数据
    if torch.is_tensor(background_data):
        background_data = background_data.cpu().numpy()
    if torch.is_tensor(test_sample):
        test_sample = test_sample.cpu().numpy()
    
    # 创建explainer
    print("创建SHAP explainer...")
    explainer = shap.KernelExplainer(predict_fn, background_data)
    
    # 计算SHAP值
    print("计算SHAP值...")
    shap_values = explainer.shap_values(test_sample)
    
    # 计算特征重要性
    feature_importance = {}
    
    if feature_names is None:
        feature_names = [f'Feature_{i}' for i in range(shap_values.shape[2])]
    
    for i, name in enumerate(feature_names):
        importance = np.mean(np.abs(shap_values[0, :, i, :, :]))
        feature_importance[name] = float(importance)
    
    return {
        'shap_values': shap_values,
        'feature_importance': feature_importance,
        'feature_names': feature_names
    }


def analyze_shap_by_variable(shap_values, variable_names=['Chlorophyll-a', 'SST', 'SSS']):
    """按变量分析SHAP值"""
    results = {}
    
    for i, var_name in enumerate(variable_names):
        var_shap = shap_values[:, :, i, :, :]
        
        results[var_name] = {
            'mean_abs_shap': float(np.mean(np.abs(var_shap))),
            'std_shap': float(np.std(var_shap)),
            'max_shap': float(np.max(np.abs(var_shap))),
            'min_shap': float(np.min(np.abs(var_shap)))
        }
    
    return results


# =====================================================================
# Part 4: Visualization Tools
# =====================================================================

def generate_taylor_diagram(observations, predictions, model_names, 
                            fig_size=(10, 8), save_path=None):
    """生成泰勒图 (Taylor Diagram)"""
    import matplotlib.pyplot as plt
    
    # 展平数据
    observations = observations.flatten()
    observations = observations[~np.isnan(observations)]
    
    # 计算参考标准差
    std_obs = np.std(observations)
    
    fig = plt.figure(figsize=fig_size)
    ax = fig.add_subplot(111, projection='polar')
    
    for pred, name in zip(predictions, model_names):
        pred = pred.flatten()
        valid_mask = ~np.isnan(pred) & ~np.isnan(observations)
        pred_valid = pred[valid_mask]
        obs_valid = observations[valid_mask]
        
        # 计算统计量
        std_pred = np.std(pred_valid)
        correlation = np.corrcoef(obs_valid, pred_valid)[0, 1]
        
        # 极坐标
        theta = np.arccos(correlation)
        r = std_pred / std_obs
        
        ax.plot(theta, r, 'o', markersize=10, label=name)
    
    # 添加参考圆
    ax.plot(0, 1, 'k*', markersize=15, label='Observation')
    
    ax.set_title('Taylor Diagram', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def compare_models(observations, predictions_dict, metrics_to_compute=None):
    """对比多个模型的性能"""
    try:
        import pandas as pd
    except ImportError:
        print("⚠️  需要安装pandas: pip install pandas")
        return None
    
    if metrics_to_compute is None:
        metrics_to_compute = ['rmse', 'mae', 'r2', 'correlation', 'nse']
    
    results = []
    
    for model_name, predictions in predictions_dict.items():
        # 转换为tensor
        if not torch.is_tensor(observations):
            obs_tensor = torch.FloatTensor(observations)
        else:
            obs_tensor = observations
            
        if not torch.is_tensor(predictions):
            pred_tensor = torch.FloatTensor(predictions)
        else:
            pred_tensor = predictions
        
        # 计算指标
        metrics = calculate_metrics(pred_tensor, obs_tensor)
        
        # 提取需要的指标
        result = {'Model': model_name}
        for metric in metrics_to_compute:
            if metric in metrics:
                result[metric.upper()] = metrics[metric]
        
        results.append(result)
    
    df = pd.DataFrame(results)
    return df


# =====================================================================
# Testing
# =====================================================================

if __name__ == "__main__":
    print("="*70)
    print("评估模块测试")
    print("="*70)
    
    # 1. 测试基础指标
    print("\n1. 测试基础指标...")
    pred = torch.randn(100, 3, 1, 32, 32)
    target = torch.randn(100, 3, 1, 32, 32)
    metrics = calculate_metrics(pred, target)
    print(f"   ✅ 基础指标:")
    for k, v in metrics.items():
        print(f"      {k}: {v:.6f}")
    
    # 2. 测试CRPS
    print("\n2. 测试CRPS...")
    mean = np.random.randn(1000)
    std = np.abs(np.random.randn(1000) * 0.5 + 0.5)
    obs = np.random.randn(1000)
    crps = calculate_crps_gaussian(mean, std, obs)
    print(f"   ✅ CRPS: {crps:.6f}")
    
    # 3. 测试覆盖率
    print("\n3. 测试预测区间覆盖率...")
    coverage_95 = calculate_prediction_interval_coverage(mean, std, obs, 0.95)
    print(f"   ✅ Coverage (95%): {coverage_95*100:.2f}%")
    
    print("\n" + "="*70)
    print("✅ 评估模块测试通过!")
    print("="*70)
