"""pytest 公共 fixture。合成信号生成器在 tests/synth.py。"""

import pytest

from tests.synth import click_train

SR = 22050


@pytest.fixture(scope="session")
def sr() -> int:
    return SR


@pytest.fixture(scope="session")
def click_120():
    """阶段 1 的验收信号：120 BPM、10 秒、22050 Hz 的 click 序列。返回 (y, onset_times)。"""
    return click_train(120.0, 10.0, SR)
