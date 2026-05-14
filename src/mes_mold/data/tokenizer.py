"""Tokenizer模块 - 字符级分词器，支持保存/加载"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import List, Optional

import torch

from mes_mold.config.settings import AppConfig

logger = logging.getLogger(__name__)

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
DEFAULT_SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


class CharTokenizer:
    """字符级分词器

    基于语料自动构建词表，支持特殊token、编码/解码、保存/加载。
    """

    def __init__(self, special_tokens: Optional[List[str]] = None):
        self.special_tokens = special_tokens or DEFAULT_SPECIAL_TOKENS
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.vocab_size: int = 0

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    def build_vocab(self, text: str, max_vocab_size: int = 8192) -> "CharTokenizer":
        special_set = set(self.special_tokens)
        chars = sorted(set(text) - special_set)

        self.token_to_id = {}
        for idx, token in enumerate(self.special_tokens):
            self.token_to_id[token] = idx
        for idx, char in enumerate(chars, start=len(self.special_tokens)):
            self.token_to_id[char] = idx
            if len(self.token_to_id) >= max_vocab_size:
                break

        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = len(self.token_to_id)
        logger.info("词表构建完成，词表大小: %d", self.vocab_size)
        return self

    def encode(
        self,
        text: str,
        max_len: int = 256,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> torch.Tensor:
        tokens = []
        if add_bos:
            tokens.append(self.bos_id)
        for char in text:
            tokens.append(self.token_to_id.get(char, self.unk_id))
        if add_eos:
            tokens.append(self.eos_id)

        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        else:
            tokens += [self.pad_id] * (max_len - len(tokens))

        return torch.tensor(tokens, dtype=torch.long)

    def decode(self, token_ids: torch.Tensor | list[int], skip_special: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        special_ids = set()
        if skip_special:
            special_ids = {self.token_to_id[t] for t in self.special_tokens}

        chars = []
        for tid in token_ids:
            if tid in special_ids:
                if tid == self.eos_id:
                    break
                continue
            chars.append(self.id_to_token.get(tid, UNK_TOKEN))
        return "".join(chars)

    def save(self, path: str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "token_to_id": self.token_to_id,
                    "special_tokens": self.special_tokens,
                    "vocab_size": self.vocab_size,
                },
                f,
            )
        logger.info("Tokenizer已保存至 %s", path)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "rb") as f:
            data = pickle.load(f)
        tok = cls(special_tokens=data["special_tokens"])
        tok.token_to_id = data["token_to_id"]
        tok.id_to_token = {v: k for k, v in tok.token_to_id.items()}
        tok.vocab_size = data["vocab_size"]
        logger.info("Tokenizer已从 %s 加载，词表大小: %d", path, tok.vocab_size)
        return tok
