"""语料清洗模块"""

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


class CorpusCleaner:
    """语料清洗器 - 统一格式、去噪、验证"""

    # 保留的字符模式（中文、数字、基本标点、箭头、英文字母）
    ALLOWED_PATTERN = re.compile(
        r'[^\u4e00-\u9fff\u3000-\u303f\uff00-\uffef'
        r'a-zA-Z0-9，。、？！：；→（）【】\s\-：，。、|]'
    )
    # 箭头统一
    ARROW_PATTERN = re.compile(r'→|->|⟶|➡')
    # 多空格/空行
    MULTI_SPACE = re.compile(r'[ \t]+')
    MULTI_NEWLINE = re.compile(r'\n\s*\n+')

    def __init__(self, min_line_length: int = 10):
        self.min_line_length = min_line_length

    def clean_line(self, line: str) -> str:
        text = line.strip()
        text = self.ALLOWED_PATTERN.sub('', text)
        text = self.ARROW_PATTERN.sub('→', text)
        text = self.MULTI_SPACE.sub(' ', text)
        return text.strip()

    def clean(self, raw_text: str) -> list[str]:
        lines = raw_text.split('\n')
        cleaned = []
        for line in lines:
            cleaned_line = self.clean_line(line)
            if len(cleaned_line) >= self.min_line_length:
                cleaned.append(cleaned_line)
        logger.info("语料清洗完成：%d 条原始 -> %d 条有效", len(lines), len(cleaned))
        return cleaned

    def process_file(self, input_path: str, output_path: str) -> int:
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"原始语料文件不存在: {input_path}")

        raw_text = input_path.read_text(encoding='utf-8', errors='ignore')
        cleaned_lines = self.clean(raw_text)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text('\n'.join(cleaned_lines), encoding='utf-8')

        logger.info("清洗后语料已保存至 %s，共 %d 条", output_path, len(cleaned_lines))
        return len(cleaned_lines)
