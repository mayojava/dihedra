"""Small real Safetensors fixtures for browser upload, query and comparison tests."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

root = Path(__file__).resolve().parents[1] / ".test-data/fixtures"
for label, change in [("a", 0), ("b", 2)]:
    folder = root / f"fixture-{label}"
    folder.mkdir(parents=True, exist_ok=True)
    matrix = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    matrix[0, 0] += change
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": matrix,
            "cube.weight": torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            "nonfinite.weight": torch.tensor(
                [float("nan"), float("inf"), float("-inf"), 0.0]
            ),
            "scalar.weight": torch.tensor(0.5),
        },
        folder / "model.safetensors",
    )
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 4,
                "intermediate_size": 3,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
            }
        )
    )
print("Prepared numerical browser fixtures.")
