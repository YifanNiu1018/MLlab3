# Level 2 快速开始指南

## 一、配置智谱AI API

### 1. 获取 API 密钥

1. 访问 https://open.bigmodel.cn
2. 注册并登录账号
3. 在个人中心创建 API 密钥

### 2. 设置 API 密钥

**方式一：环境变量（推荐）**

```bash
export ZHIPUAI_API_KEY="your_api_key_here"
```

**方式二：命令行参数**

在运行命令时通过 `--api_key` 参数传入

### 3. 安装依赖

```bash
pip install zhipuai
```

或安装所有依赖：

```bash
pip install -r requirements.txt
```

## 二、运行 Level 2 任务

### 任务一：代码质量评估（提示工程）

```bash
# 使用环境变量中的 API Key
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/

# 或通过参数传入
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/ --api_key "your_key" --model_name "glm-4"
```

### 任务二：问题代码行定位

```bash
# 评估
python src/task2_line_localization.py --data_dir data/ --output_dir results/task2/ --do_eval

# 训练+评估
python src/task2_line_localization.py --data_dir data/ --output_dir results/task2/ --do_train --do_eval
```

### 任务三：评审意见生成（提示工程）

```bash
python src/task3_prompt_engineering.py --data_dir data/ --output_dir results/task3_prompt/ --model_name "glm-4"
```

### 任务四：修复代码生成（提示工程）

```bash
python src/task4_prompt_engineering.py --data_dir data/ --output_dir results/task4_prompt/ --model_name "glm-4"
```

## 三、快速测试

如果只想快速测试，可以使用 `--max_eval_samples` 参数限制样本数：

```bash
# 只评估前 100 条数据
python src/task1_prompt_engineering.py --data_dir data/ --output_dir results/task1_prompt/ --max_eval_samples 100
```

## 四、模型选择

智谱AI提供多个模型：

- **glm-4**: 最新模型，性能最好（推荐用于最终评估）
- **glm-4-flash**: 快速版本，速度更快（推荐用于快速测试）

```bash
# 使用快速模型
python src/task1_prompt_engineering.py --data_dir data/ --model_name "glm-4-flash"
```

## 五、注意事项

1. **API 成本**: 注意控制调用次数，可以先在小数据集上测试
2. **速率限制**: 智谱AI对 API 调用频率有限制，大批量调用时注意控制速度
3. **API Key 安全**: 不要将 API Key 提交到 git，使用环境变量

## 六、详细文档

更多配置和使用说明请参见：`docs/ZHIPUAI_API_SETUP.md`

