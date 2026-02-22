import pandas as pd
from pathlib import Path

project_root = Path(__file__).parent.parent.resolve()
df = pd.read_parquet(project_root / "data" / "dataset" / "chexpert" / "train-00000-of-00023.parquet")

for col in df.columns:
    if col != 'image':
        print(f"{col}: {sorted(pd.unique(df[col]))}")