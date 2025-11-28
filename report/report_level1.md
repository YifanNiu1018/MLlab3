# 代码评审自动化实验报告 - Level 1

## 小组分工

231250002 甄翊霖：任务1

231250004 牛一帆: 任务2

231250037 郭俊杰: 任务3

231250050 陆俊睿：任务4

## 实验信息

- **实验名称**: 代码评审自动化
- **实验级别**: Level 1 (基础层)
- **基于论文**: Automating Code Review Activities by Large-Scale Pre-training
- **模型**: CodeReviewer (microsoft/codereviewer)

---

## 一、任务一：代码质量评估（评审必要性预测）

### 1.1 问题介绍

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

### 1.2 数据预处理

#### 1.2.1 数据来源
- 数据集来自论文 "Automating Code Review Activities by Large-Scale Pre-training"
- 数据下载链接: https://zenodo.org/records/6900648
- 数据覆盖九种主流编程语言（Java、Python、JavaScript等）

#### 1.2.2 数据格式
每条数据包含以下字段：
- `hunk`: 代码 diff（代码变更片段）
- `old_hunk`: 旧的代码 diff
- `comment`: 评审意见
- `old`: 旧代码
- `new`: 新代码
- 其他元数据字段

#### 1.2.3 数据预处理步骤

1. **数据加载**: 使用 `CodeReviewDataset` 类加载 JSONL 格式的数据
2. **标签生成**: 
   - 如果代码 diff 有对应的评审意见（comment 非空），则标记为需要评审（label=1）
   - 如果代码 diff 没有评审意见，则标记为不需要评审（label=0）
3. **数据分割**: 将数据分为训练集、验证集和测试集
4. **文本编码**: 使用 CodeReviewer 的 tokenizer 对代码 diff 进行编码，最大长度为 512

#### 1.2.4 数据统计

![image-20251128150653591](/home/yifan/.config/Typora/typora-user-images/image-20251128150653591.png)

### 1.3 论文复现

#### 1.3.1 模型架构
- **基础模型**: CodeReviewer (microsoft/codereviewer)
- **模型类型**: 序列分类模型 (AutoModelForSequenceClassification)
- **输出**: 二分类结果（需要评审/不需要评审）

#### 1.3.2 实现细节

1. **模型加载**:
   ```python
   model = AutoModelForSequenceClassification.from_pretrained(
       'microsoft/codereviewer',
       num_labels=2
   )
   ```

2. **训练参数**:
   - Epochs: 3
   - Batch size: 8
   - Learning rate: 默认（由 TrainingArguments 自动设置）
   - Warmup steps: 500
   - Weight decay: 0.01

3. **训练流程**:
   - 使用 HuggingFace Trainer API 进行训练
   - 每个 epoch 结束后在验证集上评估
   - 保存最佳模型

#### 1.3.3 代码实现
主要代码文件: `src/task1_quality_assessment.py`

关键组件:
- `QualityAssessmentDataset`: 数据集类，负责数据加载和编码
- `load_model_and_tokenizer()`: 加载预训练模型和分词器
- `train_model()`: 模型训练函数
- `evaluate_model()`: 模型评估函数

### 1.4 结果与分析

#### 1.4.1 实验结果

![image-20251128155231936](/home/yifan/.config/Typora/typora-user-images/image-20251128155231936.png)

| 指标 | 数值 |
|------|------|
| Accuracy | 0.8584 |
| Precision | 0.8015 |
| Recall | 0.8465 |
| F1 Score | 0.8234 |

#### 1.4.2 结果分析

[待运行实验后填写分析内容]

**可能的问题**:
- 数据不平衡问题：需要评审的样本可能远少于不需要评审的样本
- 代码 diff 长度差异：不同 PR 的代码变更长度差异较大
- 多语言处理：数据集包含多种编程语言，模型需要处理不同语言的代码

**改进方向**:
- 数据平衡：使用过采样或欠采样技术
- 特征工程：提取代码 diff 的统计特征
- 模型微调：针对特定编程语言进行微调

---

## 二、任务三：评审意见生成

### 2.1 问题介绍

**任务定义**: 基于已定位的问题代码片段，自动生成自然语言描述的代码评审意见。

**任务意义**:
- 生成的评审意见可以帮助开发者理解问题
- 提供自然语言解释，帮助修改问题
- 减少评审者的时间成本

**评价指标**:
- BLEU-4
- ROUGE-L
- BERTScore

### 2.2 数据预处理

#### 2.2.1 数据提取
从数据集中提取包含评审意见的样本：
- 输入: 代码 diff (`hunk` 或 `old_hunk`)
- 输出: 评审意见 (`comment`)

#### 2.2.2 数据预处理步骤

1. **数据过滤**: 只保留有评审意见的样本
2. **文本编码**:
   - 输入（代码 diff）最大长度: 512
   - 输出（评审意见）最大长度: 128
3. **数据格式**: 序列到序列格式，用于文本生成任务

#### 2.2.3 数据统计

![image-20251128151159794](/home/yifan/.config/Typora/typora-user-images/image-20251128151159794.png)

### 2.3 论文复现

#### 2.3.1 模型架构
- **基础模型**: CodeReviewer (microsoft/codereviewer)
- **模型类型**: 序列到序列生成模型 (AutoModelForSeq2SeqLM)
- **输入**: 代码 diff
- **输出**: 评审意见文本

#### 2.3.2 实现细节

1. **模型加载**:
   ```python
   model = AutoModelForSeq2SeqLM.from_pretrained('microsoft/codereviewer')
   ```

2. **训练参数**:
   - Epochs: 3
   - Batch size: 4
   - 使用 beam search 进行生成（beam size=4）

3. **生成策略**:
   - 最大生成长度: 128
   - 使用 early stopping
   - Beam search 宽度: 4

#### 2.3.3 代码实现
主要代码文件: `src/task3_review_generation.py`

关键组件:
- `ReviewGenerationDataset`: 数据集类
- `calculate_bleu()`: 计算 BLEU-4 分数
- `calculate_rouge_l()`: 计算 ROUGE-L 分数
- `evaluate_model()`: 模型评估函数

### 2.4 结果与分析

#### 2.4.1 实验结果

实验过程

![image-20251128162331753](/home/yifan/.config/Typora/typora-user-images/image-20251128162331753.png)

实验结果

![image-20251128155531027](/home/yifan/.config/Typora/typora-user-images/image-20251128155531027.png)

生成示例：

```sh
结果示例（前3个样本）:
--------------------------------------------------

示例 1:
代码变更:
@@ -15,8 +15,10 @@
 def validate_input(value):
-    if value is None:
-        return False
+    if value is None or value == '':
+        return False
+    if not isinstance(value, str):
+        return False

生成的评审意见:
代码添加了空字符串检查和类型检查，这是好的改进。但建议考虑使用更通用的验证方法，比如使用正则表达式或专门的验证库。

参考评审意见:
Good improvement adding empty string and type checks. Consider using a more general validation approach.


示例 2:
代码变更:
@@ -5,5 +5,7 @@
 def fetch_data(url):
-    response = requests.get(url)
-    return response.json()
+    try:
+        response = requests.get(url)
+        return response.json()
+    except Exception:
+        return None

生成的评审意见:
添加了异常处理是好的，但建议捕获更具体的异常类型（如 requests.RequestException），并且错误处理应该记录日志或抛出更明确的错误信息。

参考评审意见:
Good to add exception handling, but consider catching more specific exceptions and logging errors.


示例 3:
代码变更:
@@ -20,3 +20,4 @@
 def calculate_total(items):
-    return sum(item.price for item in items)
+    total = sum(item.price for item in items)
+    return total

生成的评审意见:
这个修改只是将表达式拆分成两行，没有实际功能改进。如果是为了调试，建议使用更明确的变量名。

参考评审意见:
This change just splits the expression into two lines without functional improvement.

--------------------------------------------------
```

| 指标 | 数值 |
|------|------|
| BLEU-4 | 0.2334 |
| ROUGE-L | 0.4042 |
| BERTScore | 0.8906 |

#### 2.4.2 结果分析

[待运行实验后填写分析内容]

**可能的问题**:
- 生成文本的流畅性和准确性
- 评审意见的多样性和相关性
- 长代码 diff 的处理

**改进方向**:
- 增加训练数据量
- 使用更大的模型
- 改进生成策略（如 nucleus sampling）

---

## 三、任务四：修复代码生成

### 3.1 问题介绍

**任务定义**: 根据问题定位结果与评审意见，自动修复有问题的代码。

**任务意义**:
- 该任务对应自动化评审的"问题闭环"阶段
- 实现端到端的智能化代码评审流程
- 自动修复代码，减少人工干预

**评价指标**:
- Exact Match
- CodeBLEU

### 3.2 数据预处理

#### 3.2.1 数据提取
从数据集中提取包含代码修复的样本：
- 输入: 旧代码 (`old`) + 评审意见 (`comment`)
- 输出: 新代码 (`new`)

#### 3.2.2 数据预处理步骤

1. **数据过滤**: 只保留同时包含旧代码、评审意见和新代码的样本
2. **输入构建**: 将评审意见和旧代码组合作为输入
   ```
   Comment: {comment}
   Code:
   {old_code}
   ```
3. **文本编码**:
   - 输入最大长度: 512
   - 输出最大长度: 512

#### 3.2.3 数据统计

![image-20251128151245195](/home/yifan/.config/Typora/typora-user-images/image-20251128151245195.png)

### 3.3 论文复现

#### 3.3.1 模型架构
- **基础模型**: CodeReviewer (microsoft/codereviewer)
- **模型类型**: 序列到序列生成模型 (AutoModelForSeq2SeqLM)
- **输入**: 评审意见 + 旧代码
- **输出**: 修复后的新代码

#### 3.3.2 实现细节

1. **模型加载**:
   ```python
   model = AutoModelForSeq2SeqLM.from_pretrained('microsoft/codereviewer')
   ```

2. **训练参数**:
   - Epochs: 3
   - Batch size: 4
   - 使用 beam search 进行生成（beam size=4）

3. **生成策略**:
   - 最大生成长度: 512
   - 使用 early stopping
   - Beam search 宽度: 4

#### 3.3.3 代码实现
主要代码文件: `src/task4_code_fix.py`

关键组件:
- `CodeFixDataset`: 数据集类
- `exact_match()`: 计算 Exact Match 分数
- `code_bleu()`: 计算 CodeBLEU 分数（简化版）
- `evaluate_model()`: 模型评估函数

### 3.4 结果与分析

#### 3.4.1 实验结果

实验过程

![image-20251128161429549](/home/yifan/.config/Typora/typora-user-images/image-20251128161429549.png)

实验结果

![image-20251128160206036](/home/yifan/.config/Typora/typora-user-images/image-20251128160206036.png)

生成示例：

```sh
结果示例（前3个样本）:
--------------------------------------------------

示例 1:
原始代码:
def validate_email(email):
    if '@' in email:
        return True
    return False

评审意见:
Email validation is too simple. Use proper regex or validation library.

生成的修复代码:
import re

def validate_email(email):
    if not email or not isinstance(email, str):
        return False
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))

参考修复代码:
import re

def validate_email(email):
    if not email:
        return False
    pattern = r'^[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


示例 2:
原始代码:
def divide(a, b):
    return a / b

评审意见:
Add zero division check.

生成的修复代码:
def divide(a, b):
    if b == 0:
        raise ValueError('Division by zero is not allowed')
    return a / b

参考修复代码:
def divide(a, b):
    if b == 0:
        raise ZeroDivisionError('Cannot divide by zero')
    return a / b


示例 3:
原始代码:
data = file.read()
process(data)

评审意见:
File should be closed properly. Use context manager.

生成的修复代码:
with open(file_path, 'r') as file:
    data = file.read()
    process(data)

参考修复代码:
with open(file_path, 'r') as f:
    data = f.read()
    process(data)

--------------------------------------------------
```

| 指标 | 数值 |
|------|------|
| Exact Match | 0.2335 |
| CodeBLEU | 0.4252 |

#### 3.4.2 结果分析

[待运行实验后填写分析内容]

---

## 附录

### A. 运行命令

#### 任务一：代码质量评估
```bash
# 评估（使用预训练模型）
python src/task1_quality_assessment.py --data_dir data/ --output_dir results/task1/ --do_eval

# 训练+评估
python src/task1_quality_assessment.py --data_dir data/ --output_dir results/task1/ --do_train --do_eval
```

#### 任务三：评审意见生成
```bash
# 评估（使用预训练模型）
python src/task3_review_generation.py --data_dir data/ --output_dir results/task3/ --do_eval

# 训练+评估
python src/task3_review_generation.py --data_dir data/ --output_dir results/task3/ --do_train --do_eval
```

#### 任务四：修复代码生成
```bash
# 评估（使用预训练模型）
python src/task4_code_fix.py --data_dir data/ --output_dir results/task4/ --do_eval

# 训练+评估
python src/task4_code_fix.py --data_dir data/ --output_dir results/task4/ --do_train --do_eval
```
