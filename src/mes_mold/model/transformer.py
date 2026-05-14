"""Transformer模型代码 - Decoder-only架构

参考MiniMind项目优化：
1. RMSNorm 替代 LayerNorm（更高效，无需均值中心化）
2. RoPE 替代 正弦位置编码（支持长度外推）
3. SwiGLU 替代 2层FFN（gate_proj + up_proj + down_proj）
4. GQA 分组查询注意力（减少KV缓存，推理更快）
5. KV Cache 推理加速（避免重复计算历史token）
6. 权重绑定（embedding与lm_head共享权重，减少参数）
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mes_mold.config.settings import ModelConfig
from mes_mold.model.position import apply_rotary_pos_emb, precompute_freqs_cis


class RMSNorm(nn.Module):
    """RMSNorm - 替代LayerNorm，更高效"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x))


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA: 将KV头复制以匹配Q头数"""
    if n_rep == 1:
        return x
    bs, slen, n_kv_heads, head_dim = x.shape
    return (x[:, :, :, None, :].expand(bs, slen, n_kv_heads, n_rep, head_dim)
            .reshape(bs, slen, n_kv_heads * n_rep, head_dim))


class Attention(nn.Module):
    """分组查询注意力 (GQA) + RoPE + KV Cache"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads or config.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.d_model // self.n_heads
        self.max_seq_len = config.seq_len

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        xq = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        xk = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        xv = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        # 应用RoPE
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # KV Cache: 拼接历史KV，截断到max_len
        max_kv_len = self.max_seq_len
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
            # 截断超出seq_len的历史KV
            if xk.size(1) > max_kv_len:
                xk = xk[:, -max_kv_len:, :, :]
                xv = xv[:, -max_kv_len:, :, :]
        past_kv = (xk, xv) if use_cache else None

        # GQA: 扩展KV头
        xq = xq.transpose(1, 2)  # [bs, n_heads, q_len, head_dim]
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)  # [bs, n_heads, kv_len, head_dim]
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        # 注意力计算
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 因果掩码：只在无KV cache且seq_len>1时需要
        if past_key_value is None and seq_len > 1:
            mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1)
            scores = scores + mask

        attn_weights = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq))
        output = attn_weights @ xv

        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv


class FeedForward(nn.Module):
    """SwiGLU前馈网络 - 替代简单2层MLP"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        hidden_dim = config.d_model * 4
        # 参考MiniMind：向上取整到64的倍数
        hidden_dim = int(math.ceil(hidden_dim / 64) * 64)
        self.gate_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Transformer Decoder Block - Pre-Norm + RMSNorm + SwiGLU + GQA"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.d_model)
        self.post_attention_layernorm = RMSNorm(config.d_model)
        self.self_attn = Attention(config)
        self.mlp = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        # Pre-Norm + Attention + Residual
        residual = x
        attn_out, present_kv = self.self_attn(
            self.input_layernorm(x), position_embeddings, past_key_value, use_cache
        )
        x = residual + attn_out

        # Pre-Norm + FFN + Residual
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class MesMoldMiniModel(nn.Module):
    """模具MES微缩Transformer模型 - 参考MiniMind架构"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model)

        # 权重绑定：embedding与lm_head共享
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # 预计算RoPE频率（2倍seq_len，覆盖生成阶段）
        head_dim = config.d_model // config.n_heads
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=head_dim, end=config.seq_len * 2, rope_base=config.rope_theta
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        bsz, seq_len = input_ids.shape
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        x = self.dropout(self.embed_tokens(input_ids))

        # 获取当前位置的RoPE
        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_len],
            self.freqs_sin[start_pos:start_pos + seq_len],
        )

        presents = []
        for layer, past_kv in zip(self.layers, past_key_values):
            x, present = layer(x, position_embeddings, past_kv, use_cache)
            presents.append(present)

        x = self.norm(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, presents
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
