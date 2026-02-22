import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil
import numpy as np

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet

def filter_and_stats(df):
    """
    筛选逻辑：
    1. label 列表长度恰好为 1
    2. 该唯一的标签内容不为 "No Finding"
    """
    mask = df['label'].apply(lambda x: isinstance(x, (list, np.ndarray)) 
                             and len(x) == 1 
                             and x[0] != "No Finding")
    
    filtered_df = df[mask].copy()
    filtered_df['single_label'] = filtered_df['label'].apply(lambda x: x[0])
    
    print(f"原始数据量: {len(df)}")
    print(f"筛选后（单标签且非 No Finding）数据量: {len(filtered_df)}")
    print("-" * 30)
    
    dist = filtered_df['single_label'].value_counts()
    stats_df = pd.concat([dist, filtered_df['single_label'].value_counts(normalize=True) * 100], axis=1)
    stats_df.columns = ['Count', 'Percentage (%)']
    print("筛选后的标签分布情况：\n", stats_df)
    
    return filtered_df

def create_final_dataset(filtered_df, target_labels, n_samples=200):
    """
    针对 Zero-shot 评估优化的数据集生成函数
    - 去除年龄、性别、位姿等个体差异干扰
    - 统一输出核心标签字符串
    """
    # 1. 过滤并分层采样
    df_targets = filtered_df[filtered_df['single_label'].isin(target_labels)].copy()
    
    # 使用 group_keys=False 消除 Pandas 新版本的警告
    sampled_df = (df_targets.groupby('single_label', group_keys=False)
                  .apply(lambda x: x.sample(n=min(len(x), n_samples), random_state=42))
                  .reset_index(drop=True))
    
    # 2. 处理图像数据：确保提取出纯字节流 (bytes)
    # 适配 NIH 数据集中可能存在的字典格式 {'bytes': b'...', 'path': '...'}
    sampled_df['image_bytes'] = sampled_df['image'].apply(
        lambda x: x['bytes'] if isinstance(x, dict) else x
    )

    # 3. 处理标签：直接使用疾病名称字符串
    # 这样在评估脚本 load_and_validate_data 时，unique_captions 就会只有 3 个元素
    sampled_df['caption'] = sampled_df['single_label'].astype(str)
    
    # 4. 整理输出格式：保持 caption 和 image 两列
    final_df = sampled_df[['caption', 'image_bytes']].rename(columns={'image_bytes': 'image'})
    
    # 额外存储一列 label 作为备份（可选，为了更好的通用性）
    final_df['label'] = sampled_df['single_label']
    
    return final_df

def atomic_save_parquet(df, output_path, engine='pyarrow'):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
        tmp_path = tmp_file.name

    try:
        df.to_parquet(tmp_path, engine='pyarrow')
        shutil.move(tmp_path, output_path)
        print(f"Successfully saved to {output_path}")
    except Exception as e:
        Path(tmp_path).unlink(missing_ok=True)
        raise e


if __name__ == "__main__":
    # 配置路径
    input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/NIH"
    output_path = Path("/secbasemodel/share/dev/509017/projects/capstone/data/Eval/NIH/nih_3x200.parquet")
    
    # 执行处理
    df = read_parquet(input_path)
    filtered_df = filter_and_stats(df)
    my_targets = ['Infiltration', 'Atelectasis', 'Effusion']
    final_dataset = create_final_dataset(filtered_df, target_labels=my_targets, n_samples=200)
    
    output_path.parent.mkdir(parents=True, exist_ok=True) 
    with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
        tmp_path = tmp_file.name

    try:
        final_dataset.to_parquet(tmp_path, engine='pyarrow')
        shutil.move(tmp_path, str(output_path))
        print(f"\n✅ 成功保存至: {output_path}")
        print("最终样本分布:\n", final_dataset['caption'].str.split('.').str[-1].value_counts())
    except Exception as e:
        if Path(tmp_path).exists(): Path(tmp_path).unlink()
        raise e