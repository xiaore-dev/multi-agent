"""Pytest 配置和测试 fixtures。"""

import pytest
import sys
import os

# 将 app 目录添加到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(autouse=True)
def reset_settings_cache():
    """在每个测试前重置设置缓存。"""
    from app.core.config import clear_settings_cache

    clear_settings_cache()
    yield
    clear_settings_cache()
