#!/usr/bin/env python
"""推理测试脚本"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Fix OpenMP duplicate library issue on Windows + Anaconda
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mes_mold.config.settings import load_config
from mes_mold.inference.generator import InferenceEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PROMPTS = [
    ("生成工艺路线", "|task|route|塑胶模|2腔|P20|output|"),
    ("估算工时", "|task|hours|压铸模|CNC粗加工|output|"),
    ("异常分析", "|task|issue|试模飞边|塑胶模|output|"),
]


def main():
    parser = argparse.ArgumentParser(description="推理测试")
    parser.add_argument("--config", default="configs/train.yaml", help="配置文件路径")
    parser.add_argument("--prompt", default=None, help="自定义提示")
    parser.add_argument("--temperature", type=float, default=0.3,
                        help="采样温度，小模型建议 0.2~0.5")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Top-K 采样，小模型建议 2~5")
    parser.add_argument("--max-tokens", type=int, default=60,
                        help="最大生成 token 数，防止过长乱码")
    args = parser.parse_args()

    config = load_config(args.config)
    engine = InferenceEngine(config).load()

    if args.prompt:
        result = engine.predict(
            args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"输入: {args.prompt}")
        print(f"输出: {result}\n")
        return

    for name, prompt in PROMPTS:
        result = engine.predict(
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=1.3,
        )
        print(f"【{name}】")
        print(f"  输入: {prompt}")
        print(f"  输出: {result}\n")


if __name__ == "__main__":
    main()
