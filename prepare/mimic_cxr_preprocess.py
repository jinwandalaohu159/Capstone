import pandas as pd
from pathlib import Path
import sys
import tempfile

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
from utils.read_par import read_parquet

if __name__ == "__main__":
    input_path = "/secbasemodel/share/dev/509017/projects/capstone/data/MIMIC-CXR-30k"
    df = read_parquet(input_path)

    df["caption"] = df["findings"].fillna("") + " " + df["impression"].fillna("")
    df["caption"] = df["caption"].str.strip()

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = Path(tmp_dir) / "MIMIC-CXR-30k_with_caption.parquet"
        df = df.drop(columns=["findings", "impression"])
        df.to_parquet(output_path, index=False)
        print(f"✅ Saved to temporary path: {output_path}")

        final_output = Path("/secbasemodel/share/dev/509017/projects/capstone/data/MIMIC-CXR-30k/merged/merged.parquet")
        final_output.parent.mkdir(parents=True, exist_ok=True)
        try:
            import shutil
            shutil.copy(output_path, final_output)
            print(f"✅ Also copied to: {final_output}")
        except OSError as e:
            print(f"⚠️ Failed to copy to final destination: {e}")
            print("Use the temporary file above or change output location.")