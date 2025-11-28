# Level 3 快速开始指南

## 一、概述

Level 3 使用 **AI Agent 架构**完成代码评审自动化任务。AI Agent 通过任务规划、工具调用和结果综合的方式，实现更智能的代码评审。

## 二、AI Agent 架构

### 核心组件

1. **CodeReviewAgent**：主 Agent，负责任务规划、执行和结果综合
2. **工具集**：
   - `CodeAnalyzer`：代码分析工具
   - `PatternMatcher`：模式匹配工具
   - `ReviewGenerator`：评审生成工具
   - `CodeFixer`：代码修复工具

### 执行流程

1. **任务规划**：根据任务类型制定执行计划
2. **工具执行**：按计划调用相应工具
3. **结果综合**：整合工具输出，生成最终结果

## 三、配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 设置 API 密钥

```bash
export ZHIPUAI_API_KEY="your_api_key"
```

## 四、运行任务

### 任务一：代码质量评估

```bash
python src/task1_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task1_agent/ \
    --model_name glm-4
```

### 任务二：问题代码行定位

```bash
python src/task2_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task2_agent/ \
    --model_name glm-4
```

### 任务三：评审意见生成

```bash
python src/task3_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task3_agent/ \
    --model_name glm-4
```

### 任务四：修复代码生成

```bash
python src/task4_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task4_agent/ \
    --model_name glm-4
```

## 五、快速测试

使用 `--max_eval_samples` 参数限制样本数进行快速测试：

```bash
# 只评估前 50 条数据
python src/task1_ai_agent.py \
    --data_dir data/ \
    --output_dir results/task1_agent/ \
    --max_eval_samples 50
```

## 六、代码结构

```
src/
├── ai_agent.py              # AI Agent 核心架构
│   ├── CodeReviewAgent      # 主Agent类
│   ├── CodeAnalyzer        # 代码分析工具
│   ├── PatternMatcher      # 模式匹配工具
│   ├── ReviewGenerator     # 评审生成工具
│   └── CodeFixer           # 代码修复工具
├── task1_ai_agent.py       # 任务一实现
├── task2_ai_agent.py       # 任务二实现
├── task3_ai_agent.py       # 任务三实现
└── task4_ai_agent.py       # 任务四实现
```

## 七、详细文档

更多信息请参见：
- `report/report_level3.md` - Level 3 完整实验报告
- `src/ai_agent.py` - AI Agent 架构源码

## 八、注意事项

1. **API 成本**：AI Agent 方法会调用多次 API，注意控制成本
2. **执行时间**：由于需要多步骤执行，运行时间可能较长
3. **结果质量**：AI Agent 通过多工具协作，通常能提供更全面的分析

