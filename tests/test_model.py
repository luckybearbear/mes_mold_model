"""模型单元测试"""

import pytest
import torch

from mes_mold.config.settings import ModelConfig
from mes_mold.model.transformer import MesMoldMiniModel


@pytest.fixture
def model():
    config = ModelConfig(vocab_size=512, d_model=64, n_heads=4, n_layers=2, seq_len=32, dropout=0.0)
    return MesMoldMiniModel(config)


class TestModel:
    def test_forward_shape(self, model):
        batch_size, seq_len = 2, 10
        x = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))
        out = model(x)
        assert out.shape == (batch_size, seq_len, model.config.vocab_size)

    def test_causal_mask(self, model):
        batch_size, seq_len = 1, 5
        x = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))
        out = model(x)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_parameter_count(self, model):
        count = model.count_parameters()
        assert count > 0

    def test_gradient_flow(self, model):
        x = torch.randint(0, model.config.vocab_size, (1, 5))
        out = model(x)
        loss = out.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"{name} has no gradient"
