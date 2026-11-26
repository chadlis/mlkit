import pytest

from twin import make_twin


@pytest.fixture
def twin(tmp_path):
    return make_twin(tmp_path)
