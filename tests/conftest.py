"""Pytest 配置和测试 fixtures。"""

import pytest
import sys
import os

# Add the app directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(autouse=True)
def reset_settings_cache():
    """Reset settings cache before each test."""
    from app.core.config import clear_settings_cache

    clear_settings_cache()
    yield
    clear_settings_cache()
