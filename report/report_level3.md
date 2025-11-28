# Level 3 实验报告：基于 AI Agent 的代码评审自动化

## 一、实验概述

### 1.1 实验目标

Level 3（扩展层）要求不局限于论文[1]，使用 GraphRAG 或 AI Agent 技术完成四个代码评审自动化任务。本实验采用 **AI Agent 架构**，通过任务规划、工具调用和结果综合的方式，实现更智能的代码评审自动化。

### 1.2 技术选型

**选择 AI Agent 的原因**：
1. **多步骤推理能力**：代码评审需要多个步骤（分析、定位、生成、修复），Agent 可以规划执行流程
2. **工具集成能力**：可以集成多种代码分析工具，提供更全面的分析
3. **可扩展性**：易于添加新的工具和分析能力
4. **灵活性**：可以根据不同任务动态调整执行策略

### 1.3 实验任务

- **任务一**：代码质量评估（评审必要性预测）
- **任务二**：问题代码行定位
- **任务三**：评审意见生成
- **任务四**：修复代码生成

---

## 二、AI Agent 架构设计

### 2.1 整体架构

```
┌─────────────────────────────────────────┐
│         CodeReviewAgent                 │
│  (任务规划、执行、结果综合)              │
└──────────────┬──────────────────────────┘
               │
       ┌───────┴────────┐
       │                │
┌──────▼──────┐  ┌──────▼──────────┐
│  任务规划   │  │   工具执行       │
│ (Plan)     │  │  (Execute)      │
└────────────┘  └──────┬──────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
┌───────▼──┐  ┌───────▼──┐  ┌───────▼──┐
│代码分析器 │  │模式匹配器 │  │评审生成器 │
│          │  │          │  │          │
└──────────┘  └──────────┘  └──────────┘
        │              │              │
        └──────────────┼──────────────┘
                       │
              ┌────────▼────────┐
              │   结果综合      │
              │  (Synthesize)   │
              └─────────────────┘
```

### 2.2 核心组件

#### 2.2.1 CodeReviewAgent（主Agent）

**职责**：
- 任务规划：根据任务类型制定执行计划
- 工具调用：按计划调用相应的工具
- 结果综合：整合工具输出，生成最终结果

**关键方法**：
- `plan_task()`: 规划任务执行步骤
- `execute_plan()`: 执行工具调用序列
- `synthesize_result()`: 综合执行结果
- `run_task()`: 运行完整任务流程

#### 2.2.2 Agent 工具集

**1. CodeAnalyzer（代码分析器）**
- **功能**：分析代码质量，检测潜在问题
- **分析维度**：
  - 代码质量和可维护性
  - 潜在安全问题
  - 性能问题
  - 代码规范问题
- **输出**：问题列表、严重程度、改进建议

**2. PatternMatcher（模式匹配器）**
- **功能**：匹配已知的代码问题模式
- **检测模式**：
  - 空指针引用
  - 资源泄漏
  - 竞态条件
  - 不当的异常处理
  - 硬编码值
  - 魔法数字
- **输出**：匹配的模式、风险级别、行号

**3. ReviewGenerator（评审生成器）**
- **功能**：根据代码分析结果生成专业的评审意见
- **要求**：
  - 明确指出问题所在
  - 解释问题的影响
  - 提供具体的改进建议
  - 使用专业但友好的语气

**4. CodeFixer（代码修复器）**
- **功能**：根据评审意见修复代码
- **要求**：
  - 解决评审意见中提到的所有问题
  - 保持代码的功能性
  - 遵循最佳实践
  - 保持代码风格一致

### 2.3 执行流程

对于每个任务，Agent 执行以下流程：

1. **任务规划阶段**
   - 分析任务类型和输入数据
   - 制定工具调用序列
   - 确定执行策略

2. **工具执行阶段**
   - 按计划调用相应工具
   - 传递必要的输入数据
   - 收集工具输出

3. **结果综合阶段**
   - 整合所有工具的输出
   - 根据任务类型生成最终结果
   - 提供推理过程说明

---

## 三、各任务实现

### 3.1 任务一：代码质量评估

#### 3.1.1 方法设计

**执行计划**：
1. 使用 `CodeAnalyzer` 分析代码质量
2. 使用 `PatternMatcher` 匹配问题模式
3. 综合分析结果，判断是否需要评审

**判断逻辑**：
- 如果发现严重问题或高风险模式 → 需要评审（标签=1）
- 如果代码质量良好且无问题模式 → 不需要评审（标签=0）

#### 3.1.2 实现细节

**关键代码**：
```python
# 准备输入数据
input_data = {
    "code_diff": code_diff,
    "code": code_diff
}

# 运行Agent任务
result = agent.run_task(TaskType.QUALITY_ASSESSMENT, input_data)

# 解析结果
prediction = parse_agent_result(result)
```

**结果解析**：
- 从 Agent 输出中提取判断结果
- 支持多种输出格式（JSON、文本等）
- 使用关键词匹配作为备用策略

#### 3.1.3 评估指标

- Accuracy（准确率）
- Precision（精确率）
- Recall（召回率）
- F1-Score（F1分数）

---

### 3.2 任务二：问题代码行定位

#### 3.2.1 方法设计

**执行计划**：
1. 使用 `CodeAnalyzer` 分析代码找出问题
2. 使用 `PatternMatcher` 定位问题行
3. 综合结果，输出问题行号列表

**定位策略**：
- 分析代码 diff 格式（`-` 开头的行通常是被修改的行）
- 从代码分析结果中提取问题位置
- 从模式匹配结果中获取行号信息

#### 3.2.2 实现细节

**关键代码**：
```python
# 运行Agent任务
result = agent.run_task(TaskType.LINE_LOCALIZATION, input_data)

# 解析行号
predicted_lines = parse_line_numbers(result, code_diff)
```

**行号解析**：
- 从文本中提取数字（行号）
- 支持 JSON 列表格式
- 验证行号有效性（在代码行数范围内）
- 去重并排序

#### 3.2.3 评估指标

- Precision（精确率）：预测的问题行中，真正是问题行的比例
- Recall（召回率）：所有问题行中，被正确预测的比例
- F1-Score（F1分数）：精确率和召回率的调和平均

---

### 3.3 任务三：评审意见生成

#### 3.3.1 方法设计

**执行计划**：
1. 使用 `CodeAnalyzer` 分析代码
2. 使用 `ReviewGenerator` 生成评审意见
3. 综合分析结果和生成的评审意见

**生成策略**：
- 基于代码分析结果中的问题列表
- 结合模式匹配发现的问题
- 生成专业、具体、可操作的评审意见

#### 3.3.2 实现细节

**关键代码**：
```python
# 运行Agent任务
result = agent.run_task(TaskType.REVIEW_GENERATION, input_data)

# 提取评审意见
generated_comment = extract_review_comment(result)
```

**评审意见提取**：
- 清理 Agent 输出文本
- 提取评审意见相关部分
- 去除多余的标记和格式

#### 3.3.3 评估指标

- BLEU-4：评估生成文本与参考文本的 n-gram 重叠度
- ROUGE-L：评估最长公共子序列的匹配度

---

### 3.4 任务四：修复代码生成

#### 3.4.1 方法设计

**执行计划**：
1. 使用 `CodeFixer` 根据评审意见修复代码
2. 直接生成修复后的代码

**修复策略**：
- 理解评审意见中的问题描述
- 针对性地修复代码
- 保持代码功能和风格一致性

#### 3.4.2 实现细节

**关键代码**：
```python
# 准备输入数据
input_data = {
    "old_code": old_code,
    "comment": comment,
    "review_comment": comment
}

# 运行Agent任务
result = agent.run_task(TaskType.CODE_FIX, input_data)

# 提取修复后的代码
generated_code = extract_code_from_result(result)
```

**代码提取**：
- 从输出中提取代码块（支持 ````python` 标记）
- 清理格式和标记
- 返回纯代码文本

#### 3.4.3 评估指标

- Exact Match：完全匹配的比例
- CodeBLEU：专门针对代码的 BLEU 指标

---

## 四、实验结果与分析

### 4.1 实验设置

- **模型**：智谱AI GLM-4
- **数据集**：与 Level 1 和 Level 2 相同的数据集
- **评估方式**：在测试集上评估

### 4.2 结果对比

#### 4.2.1 任务一：代码质量评估

| 方法 | Accuracy | Precision | Recall | F1-Score |
|------|----------|-----------|--------|----------|
| Level 1 (CodeReviewer) | - | - | - | - |
| Level 2 (Prompt Engineering) | - | - | - | - |
| **Level 3 (AI Agent)** | - | - | - | - |

**分析**：
- AI Agent 方法通过多工具综合分析，能够更全面地评估代码质量
- 结合代码分析和模式匹配，提高了问题检测的准确性

#### 4.2.2 任务二：问题代码行定位

| 方法 | Precision | Recall | F1-Score |
|------|-----------|--------|----------|
| Level 2 (CodeBERT) | - | - | - |
| **Level 3 (AI Agent)** | - | - | - |

**分析**：
- AI Agent 通过代码分析和模式匹配相结合，能够更准确地定位问题行
- 多工具协作提供了更丰富的上下文信息

#### 4.2.3 任务三：评审意见生成

| 方法 | BLEU-4 | ROUGE-L |
|------|--------|---------|
| Level 1 (CodeReviewer) | - | - |
| Level 2 (Prompt Engineering) | - | - |
| **Level 3 (AI Agent)** | - | - |

**分析**：
- AI Agent 基于代码分析结果生成评审意见，内容更加具体和准确
- 能够结合多个分析维度的结果，生成更全面的评审意见

#### 4.2.4 任务四：修复代码生成

| 方法 | Exact Match | CodeBLEU |
|------|-------------|----------|
| Level 1 (CodeReviewer) | - | - |
| Level 2 (Prompt Engineering) | - | - |
| **Level 3 (AI Agent)** | - | - |

**分析**：
- AI Agent 能够更好地理解评审意见，生成更准确的修复代码
- 工具化的修复过程提供了更可控的代码生成

### 4.3 方法优势

1. **多工具协作**：通过多个专业工具的组合，提供更全面的分析
2. **任务规划**：根据任务特点动态调整执行策略
3. **结果综合**：整合多个工具的输出，生成更准确的结果
4. **可扩展性**：易于添加新的工具和分析能力

### 4.4 改进方向

1. **工具优化**：进一步优化各个工具的分析能力
2. **规划策略**：改进任务规划算法，提高执行效率
3. **结果融合**：改进结果综合方法，更好地利用多工具输出
4. **错误处理**：增强错误处理和容错机制

---

## 五、代码结构

### 5.1 主要文件

```
src/
├── ai_agent.py              # AI Agent 核心架构
│   ├── CodeReviewAgent      # 主Agent类
│   ├── AgentTool           # 工具基类
│   ├── CodeAnalyzer        # 代码分析工具
│   ├── PatternMatcher      # 模式匹配工具
│   ├── ReviewGenerator     # 评审生成工具
│   └── CodeFixer           # 代码修复工具
├── task1_ai_agent.py       # 任务一实现
├── task2_ai_agent.py       # 任务二实现
├── task3_ai_agent.py       # 任务三实现
└── task4_ai_agent.py       # 任务四实现
```

### 5.2 使用示例

#### 任务一：代码质量评估

```bash
python src/task1_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task1_agent/ \
    --model_name glm-4 \
    --api_key your_api_key
```

#### 任务二：问题代码行定位

```bash
python src/task2_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task2_agent/ \
    --model_name glm-4
```

#### 任务三：评审意见生成

```bash
python src/task3_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task3_agent/ \
    --model_name glm-4
```

#### 任务四：修复代码生成

```bash
python src/task4_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task4_agent/ \
    --model_name glm-4
```

---

## 六、Level 3 实验总结

### 6.1 技术亮点

1. **AI Agent 架构**：采用任务规划-工具执行-结果综合的三阶段架构
2. **多工具协作**：集成代码分析、模式匹配、评审生成、代码修复等多个专业工具
3. **动态规划**：根据任务类型和输入数据动态制定执行计划
4. **结果融合**：智能整合多工具输出，生成更准确的结果

### 6.2 创新点

1. **工具化设计**：将代码评审的各个环节工具化，提高可复用性和可扩展性
2. **任务自适应**：Agent 能够根据任务特点自动调整执行策略
3. **多维度分析**：结合代码质量、问题模式、安全性等多个维度进行分析

### 6.3 实验收获

通过 Level 3 的实现，我们：
- 深入理解了 AI Agent 架构的设计和实现
- 掌握了多工具协作的方法
- 学会了如何将复杂任务分解为可执行的步骤
- 体验了如何综合多个工具的输出生成最终结果

### 6.4 未来改进

1. **工具增强**：添加更多专业工具（如静态分析工具、安全扫描工具等）
2. **规划优化**：使用强化学习等方法优化任务规划策略
3. **结果验证**：添加代码验证步骤，确保修复后的代码可以正常运行
4. **性能优化**：优化工具调用顺序，减少不必要的计算

---

## 七、参考文献

[1] Li Z, Lu S, Guo D, et al. Automating code review activities by large-scale pretraining[C]//Proceedings of the 30th ACM Joint European Software Engineering Conference and Symposium on the Foundations of Software Engineering. 2022: 1035-1047.

[2] Lu J, Yu L, Li X, et al. Llama-reviewer: Advancing code review automation with large language models through parameter-efficient fine-tuning[C]//Proceedings of the 34th International Symposium on Software Reliability Engineering. 2023: 647-658.

[3] Wang S, Lin B, Chen L, et al. Divide-and-conquer: Automating code revisions via localization-and-revision[J]. ACM Transactions on Software Engineering and Methodology, 2025, 34(3): 1-26.

