"""Tokenizer单元测试"""

import pytest
import torch

from mes_mold.data.tokenizer import CharTokenizer, PAD_ID, UNK_ID, BOS_ID, EOS_ID


@pytest.fixture
def tokenizer():
    tok = CharTokenizer()
    tok.build_vocab("模具类型：塑胶模，CNC粗加工5小时。")
    return tok


class TestTokenizer:
    def test_vocab_size(self, tokenizer):
        assert tokenizer.vocab_size > len(tokenizer.special_tokens)

    def test_encode_decode(self, tokenizer):
        text = "模具类型：塑胶模"
        encoded = tokenizer.encode(text, max_len=20)
        assert encoded.shape == (20,)
        assert encoded.dtype == torch.long
        decoded = tokenizer.decode(encoded, skip_special=True)
        assert decoded == text

    def test_pad(self, tokenizer):
        encoded = tokenizer.encode("短", max_len=10)
        pad_count = (encoded == PAD_ID).sum().item()
        assert pad_count > 0

    def test_bos_eos(self, tokenizer):
        encoded = tokenizer.encode("测试", max_len=10, add_bos=True, add_eos=True)
        assert encoded[0].item() == BOS_ID
        assert encoded[len("测试") + 1].item() == EOS_ID

    def test_save_load(self, tokenizer, tmp_path):
        path = tmp_path / "tokenizer.pkl"
        tokenizer.save(str(path))
        loaded = CharTokenizer.load(str(path))
        assert loaded.vocab_size == tokenizer.vocab_size
        assert loaded.token_to_id == tokenizer.token_to_id
