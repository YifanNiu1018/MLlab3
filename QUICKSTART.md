# 快速开始指南

## 1. 环境配置

### 安装依赖

```bash
pip install -r requirements.txt
```

### 下载 NLTK 数据（用于 BLEU 计算）

```bash
python setup_nltk.py
```

## 2. 数据准备

### 方式一：使用示例数据（用于测试）

项目已包含示例数据文件：`data/example.jsonl`

### 方式二：下载完整数据集

1. 访问 https://zenodo.org/records/6900648
2. 下载数据集
3. 解压到 `data/` 目录
4. 确保数据文件命名为 `train.jsonl`, `valid.jsonl`, `test.jsonl`（或根据实际文件名调整 `data_loader.py`）

## 3. 运行实验

### 快速测试（使用示例数据）

```bash
# 运行所有任务（仅评估，不训练）
python run_all_tasks.py --data_dir data/ --tasks task1 task3 task4
```

### 完整实验（需要完整数据集）

```bash
# 只评估（使用预训练模型）
python run_all_tasks.py --data_dir data/

# 训练+评估（需要较长时间）
python run_all_tasks.py --data_dir data/ --do_train
```

## 4. 查看结果

实验结果保存在 `results/` 目录下：
- `results/task1/results.json` - 任务一结果
- `results/task3/results.json` - 任务三结果
- `results/task4/results.json` - 任务四结果

## 5. 注意事项

1. **模型下载**: 首次运行时会自动从 HuggingFace 下载模型，需要网络连接
2. **GPU 推荐**: 如果有 GPU，建议使用 GPU 加速训练和推理
3. **内存要求**: 模型较大，建议至少 8GB 内存
4. **数据格式**: 如果数据格式与预期不同，需要调整 `data_loader.py` 中的数据加载逻辑

## 6. 常见问题

### Q: 模型下载失败
A: 可以手动下载模型到本地，或使用镜像站点

### Q: 数据格式不匹配
A: 检查数据文件格式，调整 `data_loader.py` 中的字段映射

### Q: 内存不足
A: 减小 batch size（在代码中修改 `per_device_train_batch_size` 和 `per_device_eval_batch_size`）

### Q: CodeReviewer 模型不可用
A: 代码已包含 fallback 机制，会自动使用 CodeBERT 或 CodeT5 作为替代

