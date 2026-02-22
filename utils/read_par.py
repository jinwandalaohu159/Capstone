import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

def read_parquet(path, limit=None):
    """
    读取 Parquet 文件或目录下的所有 Parquet 文件。
    
    Args:
        path (str or Path): 文件路径或目录路径
        limit (int, optional): 最大返回行数（从所有数据中截取前 limit 行）
    
    Returns:
        pd.DataFrame: 合并后的 DataFrame
    """
    path = Path(path)
    
    if path.is_file():
        # 单个文件
        files = [path]
    elif path.is_dir():
        # 目录：获取所有 .parquet 文件（不递归子目录）
        files = sorted(path.glob("*.parquet"))
        print(f'Found {len(files)} .parquet files')
        if not files:
            raise ValueError(f"No .parquet files found in directory: {path}")
    else:
        raise FileNotFoundError(f"Path does not exist: {path}")

    # 逐个读取并合并（流式处理，避免内存爆炸）
    dfs = []
    total_rows = 0

    for file in files:
        table = pq.read_table(file)
        df = table.to_pandas()
        
        if limit is not None:
            remaining = limit - total_rows
            if remaining <= 0:
                break
            if len(df) > remaining:
                df = df.iloc[:remaining]
            dfs.append(df)
            total_rows += len(df)
            if total_rows >= limit:
                break
        else:
            dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)