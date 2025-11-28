"""
下载 NLTK 数据到项目目录
用于 BLEU 计算等任务
"""
import nltk
import os

# 设置 NLTK 数据目录为项目目录下的 nltk_data
project_dir = os.path.dirname(os.path.abspath(__file__))
nltk_data_dir = os.path.join(project_dir, 'nltk_data')

# 创建目录（如果不存在）
os.makedirs(nltk_data_dir, exist_ok=True)

# 设置 NLTK 数据路径
nltk.data.path.insert(0, nltk_data_dir)

print(f"正在下载 NLTK punkt 数据到: {nltk_data_dir}")
nltk.download('punkt', download_dir=nltk_data_dir, quiet=False)
print(f"下载完成！数据保存在: {nltk_data_dir}")

