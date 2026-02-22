import pandas as pd
from pathlib import Path
import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet

DESC_DB = {
    "Edema": {
        "positive": (
            "pulmonary edema, characterized by increased lung water. Findings include bilateral fluffy alveolar opacities "
            "(often described as 'bat wing' or 'perihilar' distribution), interstitial thickening (such as Kerley B lines), "
            "and possible cardiomegaly (an enlarged heart silhouette)."
        ),
        "negative": "no signs of pulmonary edema or fluid accumulation in the lungs are observed."
    },
    "Pneumothorax": {
        "positive": (
            "pneumothorax, indicating the presence of air in the pleural space. This is identified by a distinct, "
            "sharp white pleural line with a complete absence of lung markings peripheral to that line, "
            "often resulting in lung collapse towards the hilum."
        ),
        "negative": "there is no evidence of a pleural line or air in the chest cavity to suggest a pneumothorax."
    },
    "Pleural Effusion": {
        "positive": (
            "pleural effusion, representing fluid accumulation in the pleural cavity. This typically appears as a "
            "white meniscus or density at the lung periphery, commonly blunting the costophrenic angles, "
            "and may cause obscuration of the diaphragm or lung borders."
        ),
        "negative": "the costophrenic angles are clear, with no signs of pleural effusion or fluid buildup."
    }
}

def generate_medical_caption(row, target_labels):
    """
    基于结构化字典生成图文对：阳性描述优先
    """
    sex = "male" if row['Sex'] == 0 else "female"
    age = int(row['Age'])
    
    pos_parts = []
    neg_parts = []
    
    for col in target_labels:
        val = row[col]
        if val == 3:
            desc = DESC_DB[col]["positive"]
            pos_parts.append(f"there is {desc}")
        else:
            desc = DESC_DB[col]["negative"]
            neg_parts.append(desc)
            
    all_findings = pos_parts + neg_parts
    findings_str = " ".join(all_findings).strip()
    
    caption = f"Findings: {findings_str} in a {age}-year-old {sex}"
    return caption

def extract_chexpert_dataset(df, label_cols, samples_per_label=200):
    """
    核心处理函数
    输入: 
        df: 原始数据
        label_cols: 关注的病理列名列表 (e.g., ['Edema', 'Pneumothorax', ...])
        samples_per_label: 每类抽取的样本数
    输出:
        包含 [caption, image, label] 三列的 DataFrame
    """
    print(f"🔍 Filtering for exclusive samples in labels: {label_cols}...")
    is_present = (df[label_cols] == 3)
    positive_count = is_present.sum(axis=1)
    df_exclusive = df[positive_count == 1].copy()
    
    def get_single_label(row):
        for col in label_cols:
            if row[col] == 3:
                return col
        return None
    
    df_exclusive['label'] = df_exclusive.apply(get_single_label, axis=1)

    if 'image' in df_exclusive.columns:
        df_exclusive['image_data'] = df_exclusive['image'].apply(lambda x: x['bytes'] if isinstance(x, dict) else x)
    else:
        raise ValueError("Column 'image' not found in DataFrame")

    final_list = []

    for label in label_cols:
        subset = df_exclusive[df_exclusive['label'] == label]
  
        if len(subset) < samples_per_label:
            print(f"⚠️ Warning: Label '{label}' only has {len(subset)} exclusive samples, taking all.")
            sampled_subset = subset.copy()
        else:
            sampled_subset = subset.head(samples_per_label).copy()
        
        sampled_subset['caption'] = sampled_subset.apply(
            lambda r: generate_medical_caption(r, label_cols), axis=1
        )
        
        final_list.append(sampled_subset)

    output_df = pd.concat(final_list, ignore_index=True)
    output_df = output_df[['caption', 'image_data', 'label']]
    output_df = output_df.rename(columns={'image_data': 'image'})

    output_df['word_count'] = output_df['caption'].apply(lambda x: len(x.split()))
    avg_words = output_df['word_count'].mean()
    max_words = output_df['word_count'].max()
    min_words = output_df['word_count'].min()
    print(f"📊 Caption Stats: Avg: {avg_words:.1f}, Max: {max_words}, Min: {min_words} words")
    
    print(f"✅ Extraction complete. Final shape: {output_df.shape}")
    return output_df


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
    
    input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Chexpert_Train"
    output_path = "/secbasemodel/share/dev/509017/projects/capstone/data/SFT/Chexpert/chexpert_3x2000.parquet"
    df = read_parquet(input_path)
    target_labels = ['Edema', 'Pneumothorax', 'Pleural Effusion']
    final_dataset = extract_chexpert_dataset(df, target_labels, samples_per_label=2000)
    print(final_dataset.head())
    print(final_dataset['label'].value_counts())
    
    atomic_save_parquet(final_dataset, output_path)