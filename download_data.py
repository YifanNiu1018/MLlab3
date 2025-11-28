"""
数据下载和预处理脚本
"""
import os
import requests
import zipfile
import json
from tqdm import tqdm
import argparse


def download_file(url, output_path):
    """下载文件"""
    print(f"正在下载: {url}")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(output_path, 'wb') as f, tqdm(
        desc=output_path,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
    
    print(f"下载完成: {output_path}")


def extract_zip(zip_path, extract_to):
    """解压 ZIP 文件"""
    print(f"正在解压: {zip_path}")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"解压完成: {extract_to}")


def preprocess_data(data_dir):
    """预处理数据"""
    print("预处理数据...")
    
    # 这里可以根据实际数据格式进行预处理
    # 如果数据已经是 JSONL 格式，可能不需要额外处理
    
    # 检查数据文件
    files = os.listdir(data_dir)
    jsonl_files = [f for f in files if f.endswith('.jsonl')]
    
    if jsonl_files:
        print(f"找到 {len(jsonl_files)} 个 JSONL 文件")
        for file in jsonl_files:
            file_path = os.path.join(data_dir, file)
            # 可以在这里添加数据验证和清理逻辑
            print(f"  - {file}")
    else:
        print("未找到 JSONL 文件，请检查数据格式")


def main():
    parser = argparse.ArgumentParser(description='下载和预处理数据')
    parser.add_argument('--data_dir', type=str, default='data', help='数据目录')
    parser.add_argument('--download_url', type=str, 
                       default='https://zenodo.org/records/6900648', 
                       help='数据下载链接')
    parser.add_argument('--skip_download', action='store_true', 
                       help='跳过下载，只进行预处理')
    
    args = parser.parse_args()
    
    # 创建数据目录
    os.makedirs(args.data_dir, exist_ok=True)
    
    if not args.skip_download:
        print("="*50)
        print("数据下载说明")
        print("="*50)
        print("由于 Zenodo 需要手动下载，请按照以下步骤操作：")
        print(f"1. 访问: {args.download_url}")
        print("2. 下载数据集文件")
        print(f"3. 将下载的文件解压到: {args.data_dir}")
        print("="*50)
        print("\n如果您已经下载了数据，可以使用 --skip_download 跳过此步骤")
    
    # 预处理数据
    if os.path.exists(args.data_dir):
        preprocess_data(args.data_dir)
    else:
        print(f"数据目录不存在: {args.data_dir}")


if __name__ == '__main__':
    main()


