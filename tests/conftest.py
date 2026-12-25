import sys, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).parent), str(pathlib.Path(__file__).parents[1])]
import pytest
from synth import make
from txo import signal


@pytest.fixture(scope="session")
def panel():
    return make()


@pytest.fixture(scope="session")
def sig(panel):
    return signal.compute(panel, 60)
