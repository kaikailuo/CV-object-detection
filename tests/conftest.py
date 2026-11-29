from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def image():
    return np.zeros((48, 64, 3), dtype=np.uint8)


@pytest.fixture
def voc_xml():
    return (Path(__file__).parent / "fixtures/synthetic_voc.xml").read_bytes()
