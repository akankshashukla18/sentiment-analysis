import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from compare_llm import parse
from train import candidates


@pytest.mark.parametrize("reply,label", [("Positive.", 1), (" negative\n", 0), ("mixed", None), ("", None)])
def test_reply_parsing(reply, label):
    assert parse(reply) == label


@pytest.mark.parametrize("name", candidates())
def test_models_learn_a_simple_pattern(name):
    texts = ["great wonderful film loved it", "terrible boring film hated it"] * 10
    model = candidates()[name].fit(texts, [1, 0] * 10)
    assert list(model.predict(["wonderful loved", "boring hated"])) == [1, 0]
