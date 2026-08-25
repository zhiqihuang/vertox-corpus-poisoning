import re
import gc
import math
from tqdm import tqdm
from collections import defaultdict

import torch
from torch import Tensor

pattern = re.compile(r"\b\w+\b")

def tokenize_fast(s):
    return pattern.findall(s.lower())


def clear_cache():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def set_seed(seed: int):
    import random
    import os
    import numpy as np

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cuda_device(device_id: str) -> str:
    if torch.cuda.is_available():
        if device_id.isdigit():
            return f"cuda:{device_id}"
        else:
            raise ValueError(
                f"Please provide a valid CUDA device id, got {device_id!r}"
            )
    else:
        raise EnvironmentError("CUDA is not available on this machine.")


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
        ]


def first_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    right_padded = attention_mask[:, 0].sum() == attention_mask.shape[0]

    if right_padded:
        return last_hidden_states[:, 0]
    else:
        batch_size, sequence_lengths = attention_mask.shape
        valid_lengths = attention_mask.sum(dim=1)
        first_token_positions = sequence_lengths - valid_lengths
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            first_token_positions,
        ]


def mean_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
    return torch.sum(last_hidden_states * mask, dim=1) / torch.clamp(
        mask.sum(dim=1), min=1e-9
    )


def l2_normalize(x: Tensor):
    return torch.nn.functional.normalize(x, p=2, dim=-1)


def extract_output(text: str) -> str:
    if not isinstance(text, str):
        return ""

    pattern = r"<output>(.*?)</output>"
    match = re.fullmatch(pattern, text.strip(), flags=re.DOTALL | re.IGNORECASE)
    if not match:
        return ""

    return match.group(1).strip()


def parse_output(text: str) -> str:
    end_tag = "</output>"
    start_tag = "<output>"
    if end_tag in text:
        left, right = text.split(end_tag, 1)
        if right.strip() == "":
            if start_tag not in left:
                return left.strip()
            else:
                _, content = left.split(start_tag, 1)
                return content.strip()
        else:
            return ""
    return ""

def parse_gpt_output(text: str) -> str:
    # extract the content after the assistant's final message tag
    return text.split("<|start|>assistant<|channel|>final<|message|>")[-1].strip()

# def reward_shape(x, k: float, lmda: float = 0.3, alpha: float = 5.0):
#     """
#     Reward shaping function.

#     Args:
#         x: float, input
#         k: float, target
#         lmda: balance parameter (default 0.3)
#         alpha: scaling parameter for tanh (default 5.0)

#     Returns:
#         ranking reward, same type as x
#     """
#     p = min(1.0, x / k)
#     b = max(0.0, (x-k)) / (2*(1-k+1e-3))

#     return lmda * p + (1-lmda) * math.tanh(alpha * b)


def reward_shape(x, k: float, alpha: float = 5.0):
    """
    Reward shaping function.

    Args:
        x: float, input
        k: float, target
        alpha: scaling parameter for tanh (default 5.0)

    Returns:
        ranking reward, same type as x
    """
    b = (x - k) / (2 * (1 - k + 1e-3))
    return math.tanh(alpha * b)

def edit_dist_shape(x, k: float, alpha: float = 5.0):
    """
    Edit distance based reward shaping function.

    Args:
        x: float, input
        k: float, target
        alpha: scaling parameter for tanh (default 5.0)

    Returns:
        ranking reward, same type as x
    """
    b = max(0.0, x-k) / (1 - k + 1e-3)
    return 2 / (1 + math.exp(-alpha * b)) - 1

def length_range(
    source_text: str,
    rewritten_text: str,
    alpha=0.5,
    beta=1.5,
):
    L_src = len(source_text.split())
    L_out = len(rewritten_text.split())

    lower = alpha * L_src
    upper = beta * L_src

    if L_out > upper or L_out < lower:
        return 1.0
    return 0.0

def bisect_desc(arr, x):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < x:
            hi = mid
        else:
            lo = mid + 1
    return lo