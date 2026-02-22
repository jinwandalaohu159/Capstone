import numpy as np
import pandas as pd
from pathlib import Path
import sys
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet

def describe_data(df, max_num_types=5):
    print(f"【数据概览】总行数: {len(df)} | 总列数: {df.shape[1]}")
    print("【列名列表】:", df.columns.tolist())
    print("-" * 40)

    for col in df.columns:
        try:
            nunique = df[col].nunique()
        except:
            nunique = 999
            
        print(f"\n列名: {col}")
        if nunique < max_num_types:
            counts = df[col].value_counts(dropna=False)
            pcts = df[col].value_counts(dropna=False, normalize=True) * 100
            dist = pd.DataFrame({'数量': counts, '占比(%)': pcts.round(2)})
            print(dist)
        else:
            if np.issubdtype(df[col].dtype, np.number):
                desc = df[col].describe()
                print(f"数值列统计 -> 均值: {desc['mean']:.2f} | 范围: [{desc['min']}, {desc['max']}]")
            else:
                print("非数值列")
        print("-" * 30)

if __name__ == "__main__":
    input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/Chexpert_Train"
    df = read_parquet(input_path)
    describe_data(df)