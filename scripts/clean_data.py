#!/usr/bin/env python
"""语料清洗脚本"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mes_mold.data.cleaner import CorpusCleaner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def clean_jsonl(input_path: str, output_path: str) -> int:
    """清洗/验证JSONL语料"""
    input_path = Path(input_path)
    output_path = Path(output_path)

    valid = []
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "task" not in obj or "output" not in obj:
                    logging.warning("第%d行缺少必要字段: %s", i, line[:50])
                    continue
                valid.append(line)
            except json.JSONDecodeError as e:
                logging.warning("第%d行JSON解析失败: %s", i, e)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for line in valid:
            f.write(line + "\n")

    logging.info("JSONL验证完成: %d 条有效", len(valid))
    return len(valid)


def main():
    parser = argparse.ArgumentParser(description="语料清洗工具")
    parser.add_argument("--input", default="data/raw/corpus.jsonl", help="原始语料路径")
    parser.add_argument("--output", default="data/processed/cleaned_corpus.jsonl", help="输出路径")
    parser.add_argument("--min-len", type=int, default=10, help="最小行长度")
    args = parser.parse_args()

    if Path(args.input).suffix.lower() in (".jsonl", ".json"):
        count = clean_jsonl(args.input, args.output)
    else:
        cleaner = CorpusCleaner(min_line_length=args.min_len)
        count = cleaner.process_file(args.input, args.output)

    print(f"清洗完成，有效语料: {count} 条")


if __name__ == "__main__":
    main()
