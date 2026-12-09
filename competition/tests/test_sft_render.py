from pathlib import Path

import pytest
import yaml

from competition.sft.render import render


@pytest.mark.parametrize("name", ["v3a", "v3b"])
@pytest.mark.parametrize(
    ("allow_gold_math", "message"),
    [(False, "requires a GSM8K distillation receipt"), (True, "only available for the Mix 1 and Mix 2 ablations")],
)
def test_v3_render_requires_its_distillation_receipt(tmp_path, name, allow_gold_math, message):
    recipe_path = Path(__file__).resolve().parents[1] / "configs" / f"cad-sft-ministral3-8b-lora-{name}.yaml"
    recipe = yaml.safe_load(recipe_path.read_text())
    output = tmp_path / "train_messages.jsonl"
    with pytest.raises(ValueError, match=message):
        render(b"", output, recipe, allow_gold_math=allow_gold_math)
    assert not output.exists()
