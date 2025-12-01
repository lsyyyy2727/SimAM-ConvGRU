# SimAM-ConvGRU
Spatiotemporal Chlorophyll-a Prediction with Uncertainty Quantification
# 📦 模块化代码结构

## 🎯 设计理念

将代码分为3个独立模块：
1. **models.py** - 模型架构和损失函数
2. **evaluation.py** - 评估指标和分析工具  
3. **train_modular.py** / **run_experiments.py** - 使用模块的脚本

---

## 📂 文件结构

```
SimAM-ConvGRU/
│
├── models.py                    # ← 模型模块 (~500行)
├── evaluation.py                # ← 评估模块 (~400行)
├── train_modular.py             # ← 训练脚本 (~200行)
├── run_experiments.py           # ← 实验脚本 (~400行)
├── requirements.txt
├── README.md

```

---

## 📄 文件详情

### 1. models.py (~500行)

**包含内容：**
- ✅ 3种注意力机制：`SimAM`, `CBAM`, `ECA`
- ✅ `ConvGRUCell` - 支持所有注意力类型
- ✅ `SimAMConvGRU` - 完整预测模型
- ✅ `hybrid_loss()` - 混合损失函数
- ✅ `save_checkpoint()`, `load_checkpoint()` - 模型保存/加载
- ✅ `extract_attention_weights()` - 注意力权重提取

**使用示例：**
```python
from models import SimAMConvGRU, hybrid_loss

# 创建模型
model = SimAMConvGRU(
    input_channels=3,
    hidden_channels=[64, 32],
    attention_type='simam'  # 或 'cbam', 'eca', 'none'
)

# 前向传播
pred_mean, pred_var = model(input_data)

# 计算损失
loss, loss_dict = hybrid_loss(pred_mean, pred_var, target)
```

**独立测试：**
```bash
python models.py
```

---

### 2. evaluation.py (~400行)

**包含内容：**
- ✅ `calculate_metrics()` - RMSE, MAE, R², NSE, Correlation, MAPE
- ✅ `calculate_metrics_by_timestep()` - 按预测步长计算
- ✅ `calculate_crps_gaussian()` - CRPS评分
- ✅ `calculate_prediction_interval_coverage()` - 预测区间覆盖率
- ✅ `evaluate_uncertainty()` - 完整不确定性评估
- ✅ `perform_shap_analysis()` - SHAP特征重要性
- ✅ `analyze_shap_by_variable()` - 按变量分析SHAP
- ✅ `generate_taylor_diagram()` - 泰勒图
- ✅ `compare_models()` - 模型对比表格

**使用示例：**
```python
from evaluation import (
    calculate_metrics,
    evaluate_uncertainty,
    perform_shap_analysis
)

# 基础评估
metrics = calculate_metrics(predictions, targets)
print(f"RMSE: {metrics['rmse']:.4f}")
print(f"R²: {metrics['r2']:.4f}")

# 不确定性评估
uncertainty = evaluate_uncertainty(pred_mean, pred_std, targets)
print(f"CRPS: {uncertainty['crps']:.6f}")
print(f"Coverage (95%): {uncertainty['coverage_95']*100:.2f}%")

# SHAP分析
shap_results = perform_shap_analysis(model, background_data, test_sample)
print("Feature importance:", shap_results['feature_importance'])
```

**独立测试：**
```bash
python evaluation.py
```

---

### 3. train_modular.py (~200行)

**功能：**
- 简单快速的训练脚本
- 使用`models.py`和`evaluation.py`
- 支持early stopping
- 自动保存最佳模型

**使用方法：**
```bash
python train_modular.py
```

**修改配置：**
```python
CONFIG = {
    'attention_type': 'simam',  # 修改这里
    'batch_size': 4,
    'num_epochs': 100,
    'learning_rate': 0.001,
    # ...
}
```

---

### 4. run_experiments.py (~400行)

**功能：**
- 论文所有实验的自动化
- 5个实验：对比、消融、SHAP、不确定性、可视化
- 使用`models.py`和`evaluation.py`

**使用方法：**
```bash
# 运行所有实验
python run_experiments.py --experiment all

# 单独运行
python run_experiments.py --experiment attention_comparison
python run_experiments.py --experiment shap
python run_experiments.py --experiment uncertainty
```

---

## 🔄 模块依赖关系

```
train_modular.py ──┐
                   ├──> models.py
run_experiments.py ┤   
                   └──> evaluation.py
```

- `models.py` 和 `evaluation.py` 互相独立
- 脚本导入并使用这两个模块
- 每个模块都可以独立测试

---

## 🚀 使用流程

### 1. 基础训练
```bash
python train_modular.py
```

### 2. 修改注意力机制
```python
# 在train_modular.py中修改
CONFIG['attention_type'] = 'cbam'  # 或 'eca', 'none'
```

### 3. 在自己的代码中使用
```python
from models import SimAMConvGRU, hybrid_loss
from evaluation import calculate_metrics, evaluate_uncertainty

# 创建模型
model = SimAMConvGRU(attention_type='simam')

# 训练...

# 评估
metrics = calculate_metrics(predictions, targets)
uncertainty = evaluate_uncertainty(pred_mean, pred_std, targets)
```

### 4. 运行完整实验
```bash
python run_experiments.py --experiment all
```

---

## 📊 实验映射

| 论文实验 | 代码位置 | 命令 |
|---------|---------|------|
| 表4: 变量组合 | run_experiments.py | --experiment ablation |
| 表5: 注意力对比 | run_experiments.py | --experiment attention_comparison |
| 表6: 不确定性 | run_experiments.py | --experiment uncertainty |
| 图3-4: SHAP | run_experiments.py | --experiment shap |
| 图5: 泰勒图 | evaluation.py | generate_taylor_diagram() |
| 图8: 注意力可视化 | models.py | extract_attention_weights() |
