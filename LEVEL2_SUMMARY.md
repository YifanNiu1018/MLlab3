# Level 2 实现总结

## 已完成的工作

### ✅ 任务二：问题代码行定位

**文件**: `src/task2_line_localization.py`

**实现内容**:
- 使用 CodeBERT 进行序列标注
- 从代码 diff 和评论中提取问题行索引
- 实现行级别的 Precision、Recall、F1 评估

**运行方式**:
```bash
python src/task2_line_localization.py --data_dir data/ --output_dir results/task2/ --do_eval
```

### ✅ 任务一：代码质量评估（提示工程）

**文件**: `src/task1_prompt_engineering.py`

**实现内容**:
- 设计提示词模板
- 实现 LLM 调用接口（当前为模拟实现）
- 实现响应解析和评估

**运行方式**:
```bash
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/
```

### ✅ 任务三：评审意见生成（提示工程）

**文件**: `src/task3_prompt_engineering.py`

**实现内容**:
- 设计生成式提示词
- 实现 LLM 调用和响应提取
- 计算 BLEU、ROUGE、BERTScore 指标

**运行方式**:
```bash
python src/task3_prompt_engineering.py --data_dir data/ --output_dir results/task3_prompt/
```

### ✅ 任务四：修复代码生成（提示工程）

**文件**: `src/task4_prompt_engineering.py`

**实现内容**:
- 设计代码修复提示词
- 实现代码提取逻辑
- 计算 Exact Match 和 CodeBLEU 指标

**运行方式**:
```bash
python src/task4_prompt_engineering.py --data_dir data/ --output_dir results/task4_prompt/
```

### ✅ 实验报告

**文件**: `report/report.md`

**更新内容**:
- 添加 Level 2 完整章节
- 包含四个任务的方法与实现说明
- 添加结果分析和对比

## 提示工程方法说明

### LLM 调用接口

当前实现使用模拟的 `call_llm()` 函数。要使用真实的 LLM，可以替换为：

#### 方式一：OpenAI API
```python
import openai

def call_llm(prompt: str, model_name: str = "gpt-3.5-turbo") -> str:
    response = openai.ChatCompletion.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content
```

#### 方式二：本地模型（使用 transformers）
```python
from transformers import pipeline

generator = pipeline("text-generation", model="microsoft/CodeGPT-small-py")

def call_llm(prompt: str, model_name: str = "local") -> str:
    result = generator(prompt, max_length=512, num_return_sequences=1)
    return result[0]['generated_text']
```

#### 方式三：HuggingFace Inference API
```python
import requests

def call_llm(prompt: str, model_name: str = "microsoft/CodeGPT-small-py") -> str:
    API_URL = f"https://api-inference.huggingface.co/models/{model_name}"
    headers = {"Authorization": f"Bearer {YOUR_TOKEN}"}
    response = requests.post(API_URL, headers=headers, json={"inputs": prompt})
    return response.json()[0]['generated_text']
```

## 项目结构更新

```
lab3/
├── src/
│   ├── task1_quality_assessment.py      # Level 1: 任务一
│   ├── task1_prompt_engineering.py     # Level 2: 任务一（提示工程）
│   ├── task2_line_localization.py      # Level 2: 任务二
│   ├── task3_review_generation.py      # Level 1: 任务三
│   ├── task3_prompt_engineering.py     # Level 2: 任务三（提示工程）
│   ├── task4_code_fix.py              # Level 1: 任务四
│   ├── task4_prompt_engineering.py     # Level 2: 任务四（提示工程）
│   ├── data_loader.py
│   └── utils.py
├── report/
│   └── report.md                       # 包含 Level 1 和 Level 2
└── results/
    ├── task1/                          # Level 1 结果
    ├── task1_prompt/                   # Level 2 结果
    ├── task2/                          # Level 2 结果
    ├── task3/                          # Level 1 结果
    ├── task3_prompt/                   # Level 2 结果
    ├── task4/                          # Level 1 结果
    └── task4_prompt/                   # Level 2 结果
```

## 下一步

1. **运行实验**: 执行各个任务的代码，获取实验结果
2. **填写报告**: 将实验结果填入 `report/report.md`
3. **优化提示**: 根据结果调整提示词设计
4. **集成真实 LLM**: 替换模拟实现为真实的 LLM API

## 注意事项

1. **LLM 调用**: 当前使用模拟实现，需要替换为真实的 LLM 才能获得实际效果
2. **API 密钥**: 如果使用 OpenAI 等 API，需要设置环境变量或配置文件
3. **成本控制**: 使用 API 时注意控制调用次数和成本
4. **结果验证**: 提示工程方法的结果可能不稳定，需要多次运行取平均


