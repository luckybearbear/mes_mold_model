"""数据模块单元测试"""

import pytest

from mes_mold.data.cleaner import CorpusCleaner


class TestCorpusCleaner:
    def test_clean_line(self):
        cleaner = CorpusCleaner()
        line = "  模具类型：塑胶模  ，  工艺路线：CNC粗加工→CNC精加工  "
        result = cleaner.clean_line(line)
        assert "塑胶模" in result
        assert "  " not in result
        assert result.startswith("模具类型")

    def test_remove_special_chars(self):
        cleaner = CorpusCleaner()
        line = "模具#类型@塑胶模$工艺"
        result = cleaner.clean_line(line)
        assert "#" not in result
        assert "@" not in result
        assert "$" not in result

    def test_arrow_unify(self):
        cleaner = CorpusCleaner()
        line = "CNC粗加工->CNC精加工→抛光"
        result = cleaner.clean_line(line)
        assert "->" not in result
        assert result.count("→") == 2

    def test_filter_short(self):
        cleaner = CorpusCleaner(min_line_length=20)
        lines = cleaner.clean("短\n" + "模具类型：塑胶模，模腔数：2腔，材质：P20，工艺路线：CNC粗加工→CNC精加工")
        assert len(lines) == 1
