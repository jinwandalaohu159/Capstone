import pandas as pd
import numpy as np
from pathlib import Path
import sys
import tempfile
import shutil

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet

DESC_DB_NIH = {
    "Effusion": {
        "positive": (
            "Pleural effusion at the lung bases. There is a dense white fluid level with a classic upward-curving meniscus. "
            "The costophrenic angles are completely blunted and hidden by water-density opacity. "
            "The diaphragm is obscured by lower lung fluid accumulation."
        ),
        "negative": "The lung bases are clear. The costophrenic angles are sharp, deep, and pointy. No evidence of fluid or meniscus sign."
    },
    "Pneumothorax": {
        "positive": (
            "Pneumothorax at the lung periphery. There is abnormal dark lucency and a complete absence of lung markings at the chest wall. "
            "A very sharp, thin white pleural line is visible where the lung has collapsed away from the ribs. "
            "The lung edge is clearly separated by a layer of air."
        ),
        "negative": "No pneumothorax. Lung vascular markings extend all the way to the peripheral chest wall. No pleural line or extra air space."
    },
    "Mass": {
        "positive": (
            "Lung mass. There is a discrete, well-defined circular ball of high density. "
            "A solid round lump with extremely sharp anatomical borders, distinct from the surrounding lung tissue. "
            "A localized focal lesion resembling a dense sphere or coin."
        ),
        "negative": "No focal masses or round lesions. The lung fields are homogenous without any well-defined circular balls or solid lumps."
    }
}

def generate_nih_caption(row, target_labels, current_positive_label):
    """
    基于结构化模板生成长 Caption：
    - current_positive_label: 当前样本被选中的唯一阳性病理
    """
    # 提取人口统计学信息（NIH 列名通常为 Patient Age / Patient Gender）
    gender = row.get('Patient Gender', row.get('Sex', 'M'))
    sex = "male" if gender in ['M', 0] else "female"
    age = int(row.get('Patient Age', row.get('Age', 0)))
    
    pos_parts = []
    neg_parts = []
    
    for col in target_labels:
        if col == current_positive_label:
            desc = DESC_DB_NIH[col]["positive"]
            pos_parts.append(f"{desc}")
        else:
            desc = DESC_DB_NIH[col]["negative"]
            neg_parts.append(desc)
            
    findings_str = " ".join(pos_parts + neg_parts).strip()
    return f"{findings_str} in a {age}-year-old {sex}."

def process_nih_dataset(df, target_labels, samples_per_label=200):
    """
    核心处理逻辑：过滤 -> 采样 -> 生成 Caption
    """
    print(f"🔍 原始数据量: {len(df)}")
    
    # 1. 标签预处理与清洗
    def get_clean_intersection(labels):
        if not isinstance(labels, (list, np.ndarray)): return []
        # 去除空格并取交集
        clean_labels = [str(l).strip() for l in labels]
        return [l for l in clean_labels if l in target_labels]

    df['intersection'] = df['label'].apply(get_clean_intersection)
    
    # 2. 独占性筛选：在目标病理中，有且仅有一个标签
    # (例如：['Infiltration', 'Pneumonia'] 会被保留，因为在 target 中只有 Infiltration)
    df_exclusive = df[df['intersection'].apply(len) == 1].copy()
    df_exclusive['main_label'] = df_exclusive['intersection'].apply(lambda x: x[0])
    
    print(f"✅ 筛选后（独占目标标签）数据量: {len(df_exclusive)}")

    final_list = []
    for label in target_labels:
        subset = df_exclusive[df_exclusive['main_label'] == label].copy()
        
        if subset.empty:
            print(f"⚠️ Warning: 标签 '{label}' 没有可用样本，跳过。")
            continue
            
        # 采样
        num_to_sample = min(len(subset), samples_per_label)
        sampled = subset.sample(n=num_to_sample, random_state=42).copy()
        
        # 3. 生成长 Caption
        print(f"📝 正在为 '{label}' 生成描述 ({num_to_sample} 样本)...")
        sampled['caption'] = sampled.apply(
            lambda r: generate_nih_caption(r, target_labels, label), axis=1
        )
        
        # 4. 图像处理：提取字节流
        sampled['image_bytes'] = sampled['image'].apply(
            lambda x: x['bytes'] if isinstance(x, dict) and 'bytes' in x else x
        )
        
        final_list.append(sampled[['caption', 'image_bytes', 'main_label']])

    if not final_list:
        raise ValueError("最终数据列表为空，请检查标签匹配情况。")

    output_df = pd.concat(final_list, ignore_index=True)
    output_df = output_df.rename(columns={'image_bytes': 'image', 'main_label': 'label'})
    
    return output_df

def atomic_save_parquet(df, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
        tmp_path = tmp_file.name
    try:
        df.to_parquet(tmp_path, engine='pyarrow', index=False)
        shutil.move(tmp_path, output_path)
        print(f"💾 成功保存至: {output_path}")
    except Exception as e:
        if Path(tmp_path).exists(): Path(tmp_path).unlink()
        raise e

if __name__ == "__main__":
    input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/NIH_TRAIN"
    output_path = "/secbasemodel/share/dev/509017/projects/capstone/data/SFT/NIH/nih_3x600.parquet"
    
    target_labels = ['Mass', 'Effusion', 'Pneumothorax']
    
    raw_df = read_parquet(input_path)
    final_dataset = process_nih_dataset(raw_df, target_labels, samples_per_label=600)
    
    print(final_dataset.head())
    print(final_dataset['label'].value_counts())
    
    atomic_save_parquet(final_dataset, output_path)