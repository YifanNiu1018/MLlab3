# 代码评审自动化实验报告 - Level 2

## 实验信息

- **实验名称**: 代码评审自动化
- **实验级别**: Level 2 (进阶层)
- **基于论文**: Automating Code Review Activities by Large-Scale Pre-training
- **使用技术**: 提示工程（Prompt Engineering）+ 序列标注

---

## 一、Level 2 概述

Level 2 要求不局限于论文[1]，使用提示工程或微调技术完成四个任务。本实验采用**提示工程（Prompt Engineering）**方法，使用大语言模型（LLM）完成代码评审任务。

### 1.1 方法与实现概述

**使用的技术**：
- **提示工程（Prompt Engineering）**: 设计专门的提示词引导 LLM 完成任务
- **LLM 模型**: 使用智谱AI API（GLM-4 模型）
- **序列标注**: 任务二使用 CodeBERT 进行序列标注

**提示设计策略**：
1. **任务一（代码质量评估）**: 设计分类提示，要求 LLM 判断是否需要评审
2. **任务二（问题定位）**: 使用序列标注模型定位问题代码行
3. **任务三（评审意见生成）**: 设计生成提示，要求 LLM 生成评审意见
4. **任务四（代码修复）**: 设计修复提示，要求 LLM 根据评审意见修复代码

---

## 二、任务一：代码质量评估（提示工程方法）

### 2.1 问题介绍

**任务定义**: 判定某 Pull Request (PR) 是否需要人工评审，这是一个二分类任务。

**任务意义**: 
- 该任务对应代码评审流程的"预筛选"阶段
- 通过自动识别无需评审的低风险提交，可减少评审队列长度
- 显著降低人力成本
- 为评审资源集中到高风险提交提供依据

**评价指标**: 
- 准确率 (Accuracy)
- 精确度 (Precision)
- 召回率 (Recall)
- F1分数 (Macro平均)

### 2.2 数据预处理

#### 2.2.1 数据来源
- 数据集来自论文 "Automating Code Review Activities by Large-Scale Pre-training"
- 数据下载链接: https://zenodo.org/records/6900648
- 数据覆盖九种主流编程语言（Java、Python、JavaScript等）

#### 2.2.2 数据格式
每条数据包含以下字段：
- `hunk`: 代码 diff（代码变更片段）
- `old_hunk`: 旧的代码 diff
- `comment`: 评审意见
- `old`: 旧代码
- `new`: 新代码
- 其他元数据字段

#### 2.2.3 数据预处理步骤

1. **数据加载**: 使用 `CodeReviewDataset` 类加载 JSONL 格式的数据
2. **标签生成**: 
   - 如果代码 diff 有对应的评审意见（comment 非空），则标记为需要评审（label=1）
   - 如果代码 diff 没有评审意见，则标记为不需要评审（label=0）
3. **数据分割**: 将数据分为训练集、验证集和测试集

### 2.3 方法与实现

#### 2.3.1 提示设计

设计了专门的提示词模板：

```python
你是一个代码评审专家。请分析以下代码变更，判断是否需要人工评审。

代码变更（diff）:
```
{code_diff}
```
请回答：
1. 是否需要人工评审？（是/否）
2. 简要说明原因

回答格式：
需要评审: [是/否]
原因: [简要说明]
```

#### 2.3.2 实现细节

1. **提示生成**: 使用 `create_prompt()` 函数根据代码 diff 生成提示
2. **LLM 调用**: 使用 `llm_client.py` 中的 `LLMClient` 类调用智谱AI API
3. **响应解析**: 使用 `parse_llm_response()` 函数从 LLM 响应中提取标签

**API 配置**:
- 通过环境变量 `ZHIPUAI_API_KEY` 或命令行参数 `--api_key` 设置 API 密钥
- 默认使用 `glm-4` 模型，可通过 `--model_name` 参数修改

#### 2.3.3 代码实现

主要代码文件: 
- `src/task1_prompt_engineering.py`: 任务一实现
- `src/llm_client.py`: LLM 客户端封装（智谱AI API）

关键组件:
- `create_prompt()`: 提示词生成函数
- `LLMClient`: 智谱AI API 客户端封装类
- `call_llm()`: LLM 调用函数（使用智谱AI API）
- `parse_llm_response()`: 响应解析函数
- `evaluate_with_prompt_engineering()`: 评估函数

### 2.4 结果与分析

#### 2.4.1 实验结果

![image-20251128163548912](/home/yifan/.config/Typora/typora-user-images/image-20251128163548912.png)

| 指标 | 数值 |
|------|------|
| Accuracy | 0.7948 |
| Precision | 0.7218 |
| Recall | 0.7793 |
| F1 Score | 0.7494 |

#### 2.4.2 结果分析

---

## 三、任务二：问题代码行定位

### 3.1 问题介绍

**任务定义**: 在代码片段中识别需要修改的具体位置，输出可疑区域的索引。

**任务意义**:
- 该任务不仅能为人工评审提供提示
- 还能为后续的评审意见生成与代码修复提供精准上下文
- 帮助开发者快速定位问题代码

**评价指标**:
- 准确率 (Accuracy)
- 精确度 (Precision)
- 召回率 (Recall)
- F1分数（Macro平均）
- 平均倒数排名 (MRR)

### 3.2 数据预处理

#### 3.2.1 数据提取

从数据集中提取包含评审意见的样本：
- 输入: 代码 diff (`hunk` 或 `old_hunk`)
- 输出: 问题代码行的索引列表

#### 3.2.2 数据预处理步骤

1. **数据过滤**: 只保留有评审意见的样本
2. **问题行提取**: 
   - 从代码 diff 中识别被修改或删除的行（以 `-` 开头的行）
   - 从评审意见中提取提到的行号
3. **标签生成**: 为每一行代码生成标签（0: 正常行, 1: 问题行）

#### 3.2.3 数据统计

同level1

### 3.3 方法与实现

#### 3.3.1 模型架构

- **基础模型**: CodeBERT (microsoft/codebert-base)
- **模型类型**: Token 分类模型 (AutoModelForTokenClassification)
- **任务类型**: 序列标注任务，为每个 token 分类

#### 3.3.2 实现细节

1. **模型加载**:
   ```python
   model = AutoModelForTokenClassification.from_pretrained(
       'microsoft/codebert-base',
       num_labels=2
   )
   ```

2. **训练参数**:
   - Epochs: 3
   - Batch size: 8
   - 使用 DataCollatorForTokenClassification 处理标签对齐

3. **标签对齐**: 
   - 处理子词（subword）tokenization 导致的标签对齐问题
   - 使用 word_ids 将标签映射到原始单词

#### 3.3.3 代码实现

主要代码文件: `src/task2_line_localization.py`

关键组件:
- `LineLocalizationDataset`: 数据集类
- `extract_problematic_lines()`: 从代码 diff 和评论中提取问题行
- `train_model()`: 模型训练函数
- `evaluate_model()`: 模型评估函数（计算行级别的 Precision、Recall、F1）

### 3.4 结果与分析

#### 3.4.1 实验结果

![image-20251128163758948](/home/yifan/.config/Typora/typora-user-images/image-20251128163758948.png)

结果示例：

```
结果示例（前2个样本）:
--------------------------------------------------

示例 1:
代码变更:
@@ -10,5 +10,8 @@
 def calculate(x, y):
-    result = x / y
-    return result
+    if y == 0:
+        raise ValueError('Division by zero')
+    result = x / y
+    return result
预测的问题行: [10, 11]
参考的问题行: [10, 11]

示例 2:
代码变更:
@@ -5,3 +5,5 @@
 def get_data():
-    return fetch()
+    try:
+        return fetch()
+    except:
+        return None
预测的问题行: [5, 6]
参考的问题行: [5, 6, 7]
--------------------------------------------------
```

| 指标 | 数值 |
|------|------|
| Precision | 0.6723 |
| Recall | 0.6736 |
| F1 | 0.6729 |

#### 3.4.2 结果分析

---

## 四、任务三：评审意见生成（提示工程方法）

### 4.1 问题介绍

**任务定义**: 基于已定位的问题代码片段，自动生成自然语言描述的代码评审意见。

**任务意义**:
- 生成的评审意见可以帮助开发者理解问题
- 提供自然语言解释，帮助修改问题
- 减少评审者的时间成本

**评价指标**:
- BLEU-4
- ROUGE-L
- BERTScore

### 4.2 数据预处理

#### 4.2.1 数据提取
从数据集中提取包含评审意见的样本：
- 输入: 代码 diff (`hunk` 或 `old_hunk`)
- 输出: 评审意见 (`comment`)

#### 4.2.2 数据预处理步骤

1. **数据过滤**: 只保留有评审意见的样本
2. **文本编码**: 无需编码（直接使用原始文本）

### 4.3 方法与实现

#### 4.3.1 提示设计

设计了专门的提示词模板：

```python
你是一个代码评审专家。请分析以下代码变更，生成专业的代码评审意见。

代码变更（diff）:
```
{code_diff}
```
请生成评审意见，指出代码中的问题、改进建议或需要注意的地方。评审意见应该：
1. 明确指出问题所在
2. 提供改进建议
3. 简洁明了，易于理解

评审意见：
```

#### 4.3.2 实现细节

1. **提示生成**: 根据代码 diff 生成提示
2. **LLM 调用**: 使用智谱AI API 生成评审意见
3. **响应提取**: 从 LLM 响应中提取生成的评审意见

**API 配置**:
- 通过环境变量 `ZHIPUAI_API_KEY` 或命令行参数 `--api_key` 设置 API 密钥
- 默认使用 `glm-4` 模型

#### 4.3.3 代码实现

主要代码文件: 
- `src/task3_prompt_engineering.py`: 任务三实现
- `src/llm_client.py`: LLM 客户端封装（智谱AI API）

关键组件:
- `create_prompt()`: 提示词生成函数
- `LLMClient`: 智谱AI API 客户端封装类
- `call_llm()`: LLM 调用函数（使用智谱AI API）
- `evaluate_with_prompt_engineering()`: 评估函数

### 4.4 结果与分析

#### 4.4.1 实验结果

![image-20251128164028036](/home/yifan/.config/Typora/typora-user-images/image-20251128164028036.png)

结果示例：

```
结果示例（前2个样本）:
--------------------------------------------------

示例 1:
代码变更:
@@ -12,4 +12,6 @@
 def validate(data):
-    if data:
-        return True
+    if data and len(data) > 0:
+        return True
+    return False

生成的评审意见:
代码改进了验证逻辑，添加了长度检查。这是好的改进，但建议考虑使用更明确的验证方法。

参考评审意见:
Good improvement adding length check. Consider more explicit validation.


示例 2:
代码变更:
@@ -8,3 +8,5 @@
 def save_file(path, data):
-    with open(path, 'w') as f:
-        f.write(data)
+    try:
+        with open(path, 'w') as f:
+            f.write(data)
+    except IOError as e:
+        log_error(e)

生成的评审意见:
添加了异常处理是好的实践。建议捕获更具体的异常类型，并考虑错误恢复策略。

参考评审意见:
Good to add exception handling. Consider more specific exceptions.

--------------------------------------------------
```

| 指标 | 数值 |
|------|------|
| BLEU-4 | BLEU-4: 0.2095 |
| ROUGE-L | ROUGE-L: 0.3218 |

#### 4.4.2 结果分析



---

## 五、任务四：修复代码生成（提示工程方法）

### 5.1 问题介绍

**任务定义**: 根据问题定位结果与评审意见，自动修复有问题的代码。

**任务意义**:
- 该任务对应自动化评审的"问题闭环"阶段
- 实现端到端的智能化代码评审流程
- 自动修复代码，减少人工干预

**评价指标**:
- Exact Match
- CodeBLEU

### 5.2 数据预处理

#### 5.2.1 数据提取
从数据集中提取包含代码修复的样本：
- 输入: 旧代码 (`old`) + 评审意见 (`comment`)
- 输出: 新代码 (`new`)

#### 5.2.2 数据预处理步骤

1. **数据过滤**: 只保留同时包含旧代码、评审意见和新代码的样本
2. **输入构建**: 将评审意见和旧代码组合作为输入

### 5.3 方法与实现

#### 5.3.1 提示设计

设计了专门的提示词模板：

```python
你是一个代码修复专家。请根据评审意见修复以下代码。

评审意见:
{comment}

需要修复的代码:
```python
{old_code}```
请生成修复后的代码，修复后的代码应该：
1. 解决评审意见中提到的问题
2. 保持代码的功能性
3. 遵循最佳实践
```

#### 5.3.2 实现细节

1. **提示生成**: 将评审意见和旧代码组合生成提示
2. **LLM 调用**: 使用智谱AI API 生成修复后的代码（温度参数设为 0.3，提高代码准确性）
3. **代码提取**: 从 LLM 响应中提取代码块（使用正则表达式）

**API 配置**:
- 通过环境变量 `ZHIPUAI_API_KEY` 或命令行参数 `--api_key` 设置 API 密钥
- 默认使用 `glm-4` 模型
- 代码生成使用较低温度（0.3）以提高准确性

#### 5.3.3 代码实现

主要代码文件: 
- `src/task4_prompt_engineering.py`: 任务四实现
- `src/llm_client.py`: LLM 客户端封装（智谱AI API）

关键组件:
- `create_prompt()`: 提示词生成函数
- `LLMClient`: 智谱AI API 客户端封装类
- `call_llm()`: LLM 调用函数（使用智谱AI API）
- `extract_code_from_response()`: 从响应中提取代码
- `evaluate_with_prompt_engineering()`: 评估函数

### 5.4 结果与分析

#### 5.4.1 实验结果

![image-20251128164304146](/home/yifan/.config/Typora/typora-user-images/image-20251128164304146.png)

| 指标 | 数值 |
|------|------|
| Exact Match | 0.1653 |
| CodeBLEU | 0.4154 |

#### 5.4.2 结果分析

- 

---

## 附录

### A. 运行命令

#### 任务一：代码质量评估（提示工程）
```bash
# 使用环境变量中的 API Key
export ZHIPUAI_API_KEY="your_api_key"
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/

# 或通过参数传入 API Key
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/ --api_key "your_api_key" --model_name "glm-4"
```

#### 任务二：问题代码行定位
```bash
# 评估
python src/task2_line_localization.py --data_dir data/ --output_dir results/task2/ --do_eval

# 训练+评估
python src/task2_line_localization.py --data_dir data/ --output_dir results/task2/ --do_train --do_eval
```

#### 任务三：评审意见生成（提示工程）
```bash
# 使用环境变量中的 API Key
python src/task3_prompt_engineering.py --data_dir data/ --output_dir results/task3_prompt/ --model_name "glm-4"

# 或通过参数传入
python src/task3_prompt_engineering.py --data_dir data/ --output_dir results/task3_prompt/ --api_key "your_api_key"
```

#### 任务四：修复代码生成（提示工程）
```bash
# 使用环境变量中的 API Key
python src/task4_prompt_engineering.py --data_dir data/ --output_dir results/task4_prompt/ --model_name "glm-4"

# 或通过参数传入
python src/task4_prompt_engineering.py --data_dir data/ --output_dir results/task4_prompt/ --api_key "your_api_key"
```

**注意**: 使用智谱AI API 需要先配置 API 密钥
