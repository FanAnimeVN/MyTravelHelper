"""Nạp ba pipeline của transformers trên CPU. Lần đầu model được tải từ Hugging Face Hub về thư mục đệm."""
from __future__ import annotations

import os

import torch
from transformers import PreTrainedTokenizerFast, pipeline

from . import config


def low_memory() -> bool:
    """Máy ít RAM (ví dụ Streamlit Community Cloud): đặt biến môi trường LOW_MEMORY=1."""
    return os.environ.get("LOW_MEMORY", "").strip() == "1"


def load_sentiment():
    # Tokenizer phải nạp bằng PreTrainedTokenizerFast: để pipeline tự nạp thì transformers 5 báo TypeError.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(config.SENTIMENT_MODEL)
    tokenizer.model_max_length = 256  # giới hạn token để cắt văn bản dài (model tối đa 514 vị trí)
    return pipeline("text-classification", model=config.SENTIMENT_MODEL, tokenizer=tokenizer, device="cpu")


def load_zero_shot():
    # Trọng số lưu ở float16; trên CPU float32 nhanh hơn khoảng 6 lần nhưng tốn gấp đôi RAM (thêm ~0,55 GB).
    dtype = torch.float16 if low_memory() else torch.float32
    return pipeline("zero-shot-classification", model=config.zero_shot_model(), device="cpu", dtype=dtype)


def load_ner():
    return pipeline("token-classification", model=config.NER_MODEL, aggregation_strategy="simple", device="cpu")


LOADERS = {"sentiment": load_sentiment, "zero_shot": load_zero_shot, "ner": load_ner}
