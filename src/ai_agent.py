"""
AI Agent 架构实现
用于代码评审自动化任务
"""
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum

from llm_client import get_llm_client


class TaskType(Enum):
    """任务类型枚举"""
    QUALITY_ASSESSMENT = "quality_assessment"  # 任务一：代码质量评估
    LINE_LOCALIZATION = "line_localization"   # 任务二：问题代码行定位
    REVIEW_GENERATION = "review_generation"     # 任务三：评审意见生成
    CODE_FIX = "code_fix"                     # 任务四：修复代码生成


class AgentTool:
    """Agent 工具基类"""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    def execute(self, **kwargs) -> Dict[str, Any]:
        """执行工具"""
        raise NotImplementedError


class CodeAnalyzer(AgentTool):
    """代码分析工具"""
    
    def __init__(self):
        super().__init__(
            name="code_analyzer",
            description="分析代码质量，检测潜在问题（如代码异味、安全漏洞、性能问题等）"
        )
    
    def execute(self, code: str, **kwargs) -> Dict[str, Any]:
        """分析代码"""
        # 使用 LLM 进行代码分析
        client = get_llm_client()
        
        prompt = f"""请分析以下代码，识别潜在问题：

```python
{code}
```

请从以下方面分析：
1. 代码质量和可维护性
2. 潜在的安全问题
3. 性能问题
4. 代码规范问题

请以JSON格式返回分析结果：
{{
    "issues": ["问题1", "问题2", ...],
    "severity": ["high/medium/low", ...],
    "suggestions": ["建议1", "建议2", ...]
}}
"""
        
        response = client.call(prompt, temperature=0.3, max_tokens=1024)
        
        # 尝试解析JSON响应
        try:
            # 提取JSON部分
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "{" in response:
                json_str = response[response.find("{"):response.rfind("}")+1]
            else:
                json_str = response
            
            result = json.loads(json_str)
            return result
        except:
            # 如果解析失败，返回原始响应
            return {
                "raw_response": response,
                "issues": [],
                "severity": [],
                "suggestions": []
            }


class PatternMatcher(AgentTool):
    """代码模式匹配工具"""
    
    def __init__(self):
        super().__init__(
            name="pattern_matcher",
            description="匹配已知的代码问题模式（如常见的bug模式、反模式等）"
        )
    
    def execute(self, code: str, **kwargs) -> Dict[str, Any]:
        """匹配代码模式"""
        client = get_llm_client()
        
        prompt = f"""请检查以下代码是否包含常见的代码问题模式：

```python
{code}
```

常见问题模式包括：
- 空指针引用
- 资源泄漏
- 竞态条件
- 不当的异常处理
- 硬编码值
- 魔法数字

请返回匹配到的问题模式列表（JSON格式）：
{{
    "matched_patterns": ["模式1", "模式2", ...],
    "risk_level": "high/medium/low",
    "line_numbers": [行号1, 行号2, ...]
}}
"""
        
        response = client.call(prompt, temperature=0.3, max_tokens=512)
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "{" in response:
                json_str = response[response.find("{"):response.rfind("}")+1]
            else:
                json_str = response
            
            result = json.loads(json_str)
            return result
        except:
            return {
                "raw_response": response,
                "matched_patterns": [],
                "risk_level": "unknown",
                "line_numbers": []
            }


class ReviewGenerator(AgentTool):
    """评审意见生成工具"""
    
    def __init__(self):
        super().__init__(
            name="review_generator",
            description="根据代码分析结果生成专业的评审意见"
        )
    
    def execute(self, code: str, issues: List[str], **kwargs) -> Dict[str, Any]:
        """生成评审意见"""
        client = get_llm_client()
        
        issues_str = "\n".join([f"- {issue}" for issue in issues])
        
        prompt = f"""基于以下代码和发现的问题，生成专业的代码评审意见：

代码：
```python
{code}
```

发现的问题：
{issues_str}

请生成评审意见，要求：
1. 明确指出问题所在
2. 解释问题的影响
3. 提供具体的改进建议
4. 使用专业但友好的语气

评审意见：
"""
        
        response = client.call(prompt, temperature=0.7, max_tokens=512)
        
        return {
            "review_comment": response.strip(),
            "issues_count": len(issues)
        }


class CodeFixer(AgentTool):
    """代码修复工具"""
    
    def __init__(self):
        super().__init__(
            name="code_fixer",
            description="根据评审意见修复代码"
        )
    
    def execute(self, old_code: str, review_comment: str, **kwargs) -> Dict[str, Any]:
        """修复代码"""
        client = get_llm_client()
        
        prompt = f"""请根据以下评审意见修复代码：

评审意见：
{review_comment}

需要修复的代码：
```python
{old_code}
```

请生成修复后的代码，要求：
1. 解决评审意见中提到的所有问题
2. 保持代码的功能性
3. 遵循最佳实践
4. 保持代码风格一致

修复后的代码：
```python
"""
        
        response = client.call(prompt, temperature=0.3, max_tokens=1024)
        
        # 提取代码部分
        if "```python" in response:
            code = response.split("```python")[1].split("```")[0].strip()
        elif "```" in response:
            code = response.split("```")[1].split("```")[0].strip()
        else:
            code = response.strip()
        
        return {
            "fixed_code": code,
            "original_code": old_code,
            "review_comment": review_comment
        }


class CodeReviewAgent:
    """代码评审 AI Agent"""
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "glm-4"):
        """
        初始化 Agent
        
        Args:
            api_key: 智谱AI API密钥
            model_name: 模型名称
        """
        self.client = get_llm_client(api_key=api_key, model_name=model_name)
        
        # 初始化工具
        self.tools = {
            "code_analyzer": CodeAnalyzer(),
            "pattern_matcher": PatternMatcher(),
            "review_generator": ReviewGenerator(),
            "code_fixer": CodeFixer()
        }
    
    def plan_task(self, task_type: TaskType, input_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        规划任务执行步骤
        
        Args:
            task_type: 任务类型
            input_data: 输入数据
            
        Returns:
            执行计划（工具调用序列）
        """
        task_descriptions = {
            TaskType.QUALITY_ASSESSMENT: "评估代码质量，判断是否需要评审",
            TaskType.LINE_LOCALIZATION: "定位代码中的问题行",
            TaskType.REVIEW_GENERATION: "生成代码评审意见",
            TaskType.CODE_FIX: "根据评审意见修复代码"
        }
        
        prompt = f"""你是一个代码评审专家。需要完成以下任务：

任务类型：{task_descriptions[task_type.value]}
输入数据：{json.dumps(input_data, ensure_ascii=False, indent=2)}

可用的工具：
1. code_analyzer: 分析代码质量，检测潜在问题
2. pattern_matcher: 匹配已知的代码问题模式
3. review_generator: 根据代码分析结果生成评审意见
4. code_fixer: 根据评审意见修复代码

请制定执行计划，以JSON格式返回工具调用序列：
{{
    "plan": [
        {{"tool": "工具名", "purpose": "使用目的", "input": "需要的输入"}},
        ...
    ]
}}
"""
        
        response = self.client.call(prompt, temperature=0.3, max_tokens=512)
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "{" in response:
                json_str = response[response.find("{"):response.rfind("}")+1]
            else:
                json_str = response
            
            plan_data = json.loads(json_str)
            return plan_data.get("plan", [])
        except:
            # 默认计划
            return self._get_default_plan(task_type)
    
    def _get_default_plan(self, task_type: TaskType) -> List[Dict[str, str]]:
        """获取默认执行计划"""
        plans = {
            TaskType.QUALITY_ASSESSMENT: [
                {"tool": "code_analyzer", "purpose": "分析代码质量"},
                {"tool": "pattern_matcher", "purpose": "匹配问题模式"}
            ],
            TaskType.LINE_LOCALIZATION: [
                {"tool": "code_analyzer", "purpose": "分析代码找出问题"},
                {"tool": "pattern_matcher", "purpose": "定位问题行"}
            ],
            TaskType.REVIEW_GENERATION: [
                {"tool": "code_analyzer", "purpose": "分析代码"},
                {"tool": "review_generator", "purpose": "生成评审意见"}
            ],
            TaskType.CODE_FIX: [
                {"tool": "code_fixer", "purpose": "修复代码"}
            ]
        }
        return plans.get(task_type, [])
    
    def execute_plan(self, plan: List[Dict[str, str]], input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行计划
        
        Args:
            plan: 执行计划
            input_data: 输入数据
            
        Returns:
            执行结果
        """
        results = {}
        current_data = input_data.copy()
        
        for step in plan:
            tool_name = step.get("tool")
            if tool_name not in self.tools:
                continue
            
            tool = self.tools[tool_name]
            
            # 准备工具输入
            tool_input = self._prepare_tool_input(tool_name, current_data, results)
            
            # 执行工具
            try:
                tool_result = tool.execute(**tool_input)
                results[tool_name] = tool_result
                
                # 更新当前数据，供下一步使用
                current_data.update(tool_result)
            except Exception as e:
                results[tool_name] = {"error": str(e)}
        
        return results
    
    def _prepare_tool_input(self, tool_name: str, input_data: Dict, previous_results: Dict) -> Dict:
        """准备工具输入"""
        if tool_name == "code_analyzer":
            return {"code": input_data.get("code_diff", input_data.get("code", ""))}
        elif tool_name == "pattern_matcher":
            return {"code": input_data.get("code_diff", input_data.get("code", ""))}
        elif tool_name == "review_generator":
            # 从之前的分析结果中提取问题
            issues = []
            if "code_analyzer" in previous_results:
                analyzer_result = previous_results["code_analyzer"]
                issues.extend(analyzer_result.get("issues", []))
            if "pattern_matcher" in previous_results:
                pattern_result = previous_results["pattern_matcher"]
                issues.extend(pattern_result.get("matched_patterns", []))
            
            return {
                "code": input_data.get("code_diff", input_data.get("code", "")),
                "issues": issues
            }
        elif tool_name == "code_fixer":
            return {
                "old_code": input_data.get("old_code", ""),
                "review_comment": input_data.get("comment", input_data.get("review_comment", ""))
            }
        else:
            return {}
    
    def synthesize_result(self, task_type: TaskType, execution_results: Dict[str, Any], input_data: Dict[str, Any]) -> Any:
        """
        综合执行结果，生成最终输出
        
        Args:
            task_type: 任务类型
            execution_results: 执行结果
            input_data: 输入数据
            
        Returns:
            最终结果
        """
        prompt = f"""根据以下执行结果，生成最终输出：

任务类型：{task_type.value}
执行结果：{json.dumps(execution_results, ensure_ascii=False, indent=2)}

请根据任务类型生成最终结果：
- quality_assessment: 返回 0（不需要评审）或 1（需要评审），并说明原因
- line_localization: 返回问题行的行号列表
- review_generation: 返回评审意见文本
- code_fix: 返回修复后的代码

请以JSON格式返回：
{{
    "result": "最终结果",
    "reasoning": "推理过程"
}}
"""
        
        response = self.client.call(prompt, temperature=0.3, max_tokens=512)
        
        try:
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "{" in response:
                json_str = response[response.find("{"):response.rfind("}")+1]
            else:
                json_str = response
            
            result_data = json.loads(json_str)
            return result_data.get("result", response)
        except:
            return response
    
    def run_task(self, task_type: TaskType, input_data: Dict[str, Any]) -> Any:
        """
        运行完整任务流程
        
        Args:
            task_type: 任务类型
            input_data: 输入数据
            
        Returns:
            最终结果
        """
        # 1. 规划任务
        plan = self.plan_task(task_type, input_data)
        
        # 2. 执行计划
        execution_results = self.execute_plan(plan, input_data)
        
        # 3. 综合结果
        final_result = self.synthesize_result(task_type, execution_results, input_data)
        
        return final_result

