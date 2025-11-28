"""
运行所有任务的脚本
"""
import os
import sys
import argparse
import subprocess


def run_task(task_name, data_dir, output_dir, do_train=False, do_eval=True):
    """运行单个任务"""
    print(f"\n{'='*60}")
    print(f"运行任务: {task_name}")
    print(f"{'='*60}\n")
    
    script_map = {
        'task1': 'src/task1_quality_assessment.py',
        'task3': 'src/task3_review_generation.py',
        'task4': 'src/task4_code_fix.py'
    }
    
    if task_name not in script_map:
        print(f"未知任务: {task_name}")
        return False
    
    script_path = script_map[task_name]
    cmd = [
        sys.executable,
        script_path,
        '--data_dir', data_dir,
        '--output_dir', output_dir
    ]
    
    if do_train:
        cmd.append('--do_train')
    if do_eval:
        cmd.append('--do_eval')
    
    try:
        result = subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        print(f"\n任务 {task_name} 完成！\n")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n任务 {task_name} 失败: {e}\n")
        return False


def main():
    parser = argparse.ArgumentParser(description='运行所有 Level 1 任务')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--output_base_dir', type=str, default='results', help='输出基础目录')
    parser.add_argument('--tasks', type=str, nargs='+', 
                       choices=['task1', 'task3', 'task4', 'all'],
                       default=['all'],
                       help='要运行的任务')
    parser.add_argument('--do_train', action='store_true', help='是否训练')
    parser.add_argument('--do_eval', action='store_true', default=True, help='是否评估')
    
    args = parser.parse_args()
    
    tasks_to_run = []
    if 'all' in args.tasks:
        tasks_to_run = ['task1', 'task3', 'task4']
    else:
        tasks_to_run = args.tasks
    
    print("="*60)
    print("代码评审自动化实验 - Level 1")
    print("="*60)
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_base_dir}")
    print(f"运行任务: {', '.join(tasks_to_run)}")
    print(f"训练: {'是' if args.do_train else '否'}")
    print(f"评估: {'是' if args.do_eval else '否'}")
    print("="*60)
    
    results = {}
    for task in tasks_to_run:
        output_dir = os.path.join(args.output_base_dir, task)
        success = run_task(task, args.data_dir, output_dir, args.do_train, args.do_eval)
        results[task] = success
    
    # 总结
    print("\n" + "="*60)
    print("任务执行总结")
    print("="*60)
    for task, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{task}: {status}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()


