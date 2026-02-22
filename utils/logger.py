# utils/logger.py
import logging
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent.resolve()

def setup_root_logger(
    level: int = logging.INFO,
    log_dir: str = "logs",
    use_file: bool = True,
    use_console: bool = True,
) -> logging.Logger:
    """
    配置 root logger，使得所有子 logger 自动继承其 handler。
    """
    root_logger = logging.getLogger()  # ← 获取 root logger
    root_logger.setLevel(level)

    # 清除已有的 handler（防止重复）
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    if use_console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if use_file:
        log_dir_path = project_root / log_dir
        log_dir_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir_path / f"train_{timestamp}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        root_logger.info(f"Logs will be saved to: {log_file}")

    return root_logger