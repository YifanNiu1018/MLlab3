# 代码评审自动化实验

本实验基于论文 "Automating Code Review Activities by Large-Scale Pre-training" 实现代码评审自动化任务。

- **Level 1**: 使用论文提供的 CodeReviewer 模型复现三个任务
- **Level 2**: 使用提示工程方法（智谱AI API）完成四个任务
- **Level 3**: 使用 AI Agent 架构完成四个任务（扩展层）

## 项目结构

```
lab3/
├── README.md                 # 项目说明
├── requirements.txt          # 依赖包
├── data/                     # 数据目录
│   └── README.md            # 数据说明
├── src/                      # 源代码
│   ├── task1_quality_assessment.py    # 任务一：代码质量评估
│   ├── task3_review_generation.py     # 任务三：评审意见生成
│   ├── task4_code_fix.py              # 任务四：修复代码生成
│   ├── data_loader.py                 # 数据加载器
│   └── utils.py                       # 工具函数
├── models/                   # 模型文件（checkpoint）
├── results/                  # 实验结果
└── report/                   # 实验报告
    └── report.md
```

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载 NLTK 数据（用于 BLEU 计算）

```bash
python setup_nltk.py
```

这会将 NLTK 数据下载到项目目录下的 `nltk_data/` 文件夹。

### 3. 下载数据集

数据集来自论文，下载链接：https://zenodo.org/records/6900648

将下载的数据解压到 `data/` 目录下。

### 3. 使用论文提供的模型

本项目使用了论文提供的 CodeReviewer 预训练模型（checkpoint）：

- **HuggingFace 模型**: `microsoft/codereviewer`
  - 链接: https://huggingface.co/microsoft/codereviewer
  - 这是论文提供的官方预训练模型

**模型会自动下载**：
- 首次运行任务时，HuggingFace 会自动下载模型
- 模型保存在 `~/.cache/huggingface/` 目录
- 无需手动下载

**论文的 GitHub 源代码**：
- 链接: https://github.com/microsoft/CodeBERT/tree/master/CodeReviewer
- 本项目使用 HuggingFace Transformers 加载模型，未直接使用 GitHub 代码
- 详细说明请参见：`docs/PAPER_CODE_USAGE.md`

## 运行实验

### 方式一：运行所有任务（推荐）

```bash
# 只评估（使用预训练模型）
python run_all_tasks.py --data_dir data/

# 训练+评估
python run_all_tasks.py --data_dir data/ --do_train

# 运行指定任务
python run_all_tasks.py --data_dir data/ --tasks task1 task3
```

### 方式二：单独运行每个任务

#### 任务一：代码质量评估

```bash
# 只评估
python src/task1_quality_assessment.py --data_dir data/ --output_dir results/task1/ --do_eval

# 训练+评估
python src/task1_quality_assessment.py --data_dir data/ --output_dir results/task1/ --do_train --do_eval
```

#### 任务三：评审意见生成

```bash
# 只评估
python src/task3_review_generation.py --data_dir data/ --output_dir results/task3/ --do_eval

# 训练+评估
python src/task3_review_generation.py --data_dir data/ --output_dir results/task3/ --do_train --do_eval
```

#### 任务四：修复代码生成

```bash
# 只评估
python src/task4_code_fix.py --data_dir data/ --output_dir results/task4/ --do_eval

# 训练+评估
python src/task4_code_fix.py --data_dir data/ --output_dir results/task4/ --do_train --do_eval
```

## 实验结果

实验结果将保存在 `results/` 目录下，包括：
- 预测结果
- 评估指标
- 可视化图表

## 实验报告

- **Level 1 报告**: `report/report_level1.md`
- **Level 2 报告**: `report/report_level2.md`
- **主报告（导航）**: `report/report.md`

## Level 2 快速开始

Level 2 使用智谱AI API，需要先配置 API 密钥：

```bash
# 1. 设置 API 密钥
export ZHIPUAI_API_KEY="your_api_key"

# 2. 运行任务
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/
```

详细配置说明请参见：
- `QUICKSTART_LEVEL2.md` - Level 2 快速开始
- `docs/ZHIPUAI_API_SETUP.md` - 智谱AI API 配置指南

## Level 3 快速开始

Level 3 使用 AI Agent 架构，同样需要配置智谱AI API：

```bash
# 1. 设置 API 密钥
export ZHIPUAI_API_KEY="your_api_key"

# 2. 运行任务（AI Agent方法）
python src/task1_ai_agent.py --data_dir data/ --output_dir results/task1_agent/
python src/task2_ai_agent.py --data_dir data/ --output_dir results/task2_agent/
python src/task3_ai_agent.py --data_dir data/ --output_dir results/task3_agent/
python src/task4_ai_agent.py --data_dir data/ --output_dir results/task4_agent/
```

详细说明请参见：
- `report/report_level3.md` - Level 3 实验报告（包含架构设计和实现细节）

## 参考文献

[1] Li Z, Lu S, Guo D, et al. Automating code review activities by large-scale pretraining[C]//Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering. 2022: 1035-1047.

