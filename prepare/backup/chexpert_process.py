import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet


input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Chexpert"
df = read_parquet(input_path)

# --- 筛选列 ---
cols = ['Edema', 'Pneumothorax', 'Pleural Effusion', "Consolidation", "Atelectasis", 'image']
df = df[cols].copy()

# --- 处理标签：仅 3 表示 present ---
pathology_cols = ['Edema', 'Pneumothorax', 'Pleural Effusion', "Consolidation", "Atelectasis"]
for col in pathology_cols:
    df[col] = df[col].apply(lambda x: 1 if x == 3 else 0)

# --- 筛选互斥样本（仅一个阳性）---
df['positive_count'] = df[pathology_cols].sum(axis=1)
df_single = df[df['positive_count'] == 1].copy()

# --- 提取图像 bytes ---
df_single['image_bytes'] = df_single['image'].apply(lambda x: x['bytes'])

# --- 按类别采样 ---
samples = []
for col, label_name in zip(pathology_cols, ['Edema', 'Pneumothorax', 'Pleural Effusion']):
    subset = df_single[df_single[col] == 1][['image_bytes']].head(200)
    subset = subset.rename(columns={'image_bytes': 'image'})
    subset['caption'] = label_name
    samples.append(subset[['caption', 'image']])

# --- 合并 ---
final_df = pd.concat(samples, ignore_index=True)

# --- 验证 ---
assert len(final_df) == 1000, f"Expected 1000 samples, got {len(final_df)}"
print("✅ Final dataset shape:", final_df.shape)
print(final_df['caption'].value_counts())

# --- 安全保存：先写临时文件，再移动 ---
output_path = Path("/secbasemodel/share/dev/509017/projects/capstone/data/Eval/Chexpert/chexpert_5x200.parquet")
output_path.parent.mkdir(parents=True, exist_ok=True) 

with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
    tmp_path = tmp_file.name

try:
    # 写入临时文件
    final_df.to_parquet(tmp_path, engine='pyarrow')
    # 原子移动（在同文件系统下是原子的）
    shutil.move(tmp_path, output_path)
    print(f"✅ Successfully saved to {output_path}")
except Exception as e:
    # 出错时清理临时文件
    Path(tmp_path).unlink(missing_ok=True)
    raise e