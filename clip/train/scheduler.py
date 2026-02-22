from torch.optim.lr_scheduler import LambdaLR

def get_warmup_linear_decay_schedule(
    optimizer,
    total_steps: int,
    warmup_steps_ratio: float = 0.05,
    final_lr_ratio: float = 0.1
):
    """
    返回一个学习率调度器：
      - 前 warmup_steps 步：线性预热（0 → base_lr）
      - 之后：线性衰减（base_lr → base_lr * final_lr_ratio）
    """
    warmup_steps = int(total_steps * warmup_steps_ratio)
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        else:
            decay_ratio = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(final_lr_ratio, 1.0 - decay_ratio * (1.0 - final_lr_ratio))

    return LambdaLR(optimizer, lr_lambda)