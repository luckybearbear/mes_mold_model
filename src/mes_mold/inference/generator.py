"""推理生成器 - 支持多种采样策略 + KV Cache加速"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from mes_mold.config.settings import AppConfig
from mes_mold.data.tokenizer import CharTokenizer, EOS_ID, PAD_ID
from mes_mold.model.transformer import MesMoldMiniModel

logger = logging.getLogger(__name__)


class TextGenerator:
    """自回归文本生成器 - 支持KV Cache加速"""

    def __init__(self, model: MesMoldMiniModel, tokenizer: CharTokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        """编码prompt为token IDs，不padding（推理专用）"""
        tokens = []
        for char in prompt:
            tokens.append(self.tokenizer.token_to_id.get(char, self.tokenizer.token_to_id.get("<unk>", 1)))
        # 限制最大长度，留出生成空间
        max_prompt_len = self.model.config.seq_len - 1
        if len(tokens) > max_prompt_len:
            tokens = tokens[:max_prompt_len]
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        stop_tokens: Optional[list[str]] = None,
        repetition_penalty: float = 1.2,
        use_cache: bool = True,
    ) -> str:
        input_ids = self._encode_prompt(prompt)
        stop_ids = set()
        if stop_tokens:
            for tok in stop_tokens:
                stop_ids.add(self.tokenizer.token_to_id.get(tok, PAD_ID))
        stop_ids.add(EOS_ID)

        if use_cache:
            generated, token_list = self._generate_with_cache(
                input_ids, max_new_tokens, temperature, top_k, top_p, stop_ids, repetition_penalty
            )
        else:
            generated, token_list = self._generate_no_cache(
                input_ids, max_new_tokens, temperature, top_k, top_p, stop_ids, repetition_penalty
            )

        return self.tokenizer.decode(generated[0], skip_special=True)

    def _generate_with_cache(
        self, input_ids, max_new_tokens, temperature, top_k, top_p, stop_ids, repetition_penalty
    ):
        """KV Cache加速生成：每次只计算最新token"""
        past_key_values = None
        generated = input_ids.clone()
        all_tokens = input_ids[0].tolist()

        # 首次前向：处理整个prompt
        outputs = self.model(input_ids, past_key_values=past_key_values, use_cache=True)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        past_key_values = outputs[1] if isinstance(outputs, tuple) else None

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]

            if repetition_penalty > 1.0:
                next_logits = self._apply_repetition_penalty(next_logits, generated[0], repetition_penalty)

            next_token = self._sample_token(next_logits, temperature, top_k, top_p)
            next_token = next_token.reshape(1, 1)  # [1, 1] for batch=1
            all_tokens.append(next_token.item())

            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() in stop_ids:
                break

            # 后续前向：只处理最新token（KV Cache加速）
            outputs = self.model(next_token, past_key_values=past_key_values, use_cache=True)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            past_key_values = outputs[1] if isinstance(outputs, tuple) else None

        return generated, all_tokens

    def _generate_no_cache(
        self, input_ids, max_new_tokens, temperature, top_k, top_p, stop_ids, repetition_penalty
    ):
        """无KV Cache生成（fallback）"""
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            outputs = self.model(generated[:, -self.model.config.seq_len:])
            logits = outputs if not isinstance(outputs, tuple) else outputs[0]
            next_logits = logits[:, -1, :]

            if repetition_penalty > 1.0:
                next_logits = self._apply_repetition_penalty(next_logits, generated[0], repetition_penalty)

            next_token = self._sample_token(next_logits, temperature, top_k, top_p)
            next_token = next_token.reshape(1, 1)  # [1, 1] for batch=1
            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() in stop_ids:
                break

        return generated, generated[0].tolist()

    def _apply_repetition_penalty(
        self, logits: torch.Tensor, generated_ids: torch.Tensor, penalty: float
    ) -> torch.Tensor:
        for tid in set(generated_ids.tolist()):
            if tid == PAD_ID:
                continue
            if logits[0, tid] > 0:
                logits[0, tid] /= penalty
            else:
                logits[0, tid] *= penalty
        return logits

    def _sample_token(self, logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
        if temperature > 0:
            logits = logits / temperature

        if top_k > 0:
            logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = float('-inf')

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cumulative_probs > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            logits[mask.scatter(1, sorted_indices, mask)] = float('-inf')

        probs = F.softmax(logits, dim=-1)

        if temperature == 0:
            return torch.argmax(probs, dim=-1, keepdim=True)

        return torch.multinomial(probs, num_samples=1)


class InferenceEngine:
    """推理引擎"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.device = torch.device(config.resolve_device())
        self.model: Optional[MesMoldMiniModel] = None
        self.tokenizer: Optional[CharTokenizer] = None
        self.generator: Optional[TextGenerator] = None

    def load(self) -> "InferenceEngine":
        import os
        if not os.path.exists(self.config.paths.tokenizer_save):
            raise FileNotFoundError(f"Tokenizer文件不存在: {self.config.paths.tokenizer_save}")
        if not os.path.exists(self.config.paths.model_save):
            raise FileNotFoundError(f"模型文件不存在: {self.config.paths.model_save}")

        self.tokenizer = CharTokenizer.load(self.config.paths.tokenizer_save)
        self.model = MesMoldMiniModel(self.config.model).to(self.device)

        state = torch.load(self.config.paths.model_save, map_location=self.device, weights_only=True)
        if "model_state_dict" in state:
            self.model.load_state_dict(state["model_state_dict"])
        else:
            self.model.load_state_dict(state)

        self.model.eval()
        self.generator = TextGenerator(self.model, self.tokenizer, self.device)
        logger.info("推理引擎加载完成，设备: %s", self.device)
        return self

    def predict(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
        repetition_penalty: float = 1.2,
    ) -> str:
        if self.generator is None:
            raise RuntimeError("推理引擎未加载，请先调用 load()")
        return self.generator.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_tokens=["|end|"],
            repetition_penalty=repetition_penalty,
            use_cache=True,
        )
