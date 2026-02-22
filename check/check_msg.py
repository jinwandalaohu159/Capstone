import sys
import pandas as pd
from pathlib import Path
import random
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from utils.build_msg import build_chexpert_chinese_report 

# 读取数据
df = pd.read_parquet(project_root / "data" / "dataset" / "chexpert" / "train-00000-of-00023.parquet")

# 测试生成第一条报告
sample_row = random.randint(0, len(df) - 1)
report = build_chexpert_chinese_report(df.iloc[sample_row])
print(report)