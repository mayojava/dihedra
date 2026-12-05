"""Logit lens: read every block's output as a prediction of the next token.

The model's own final normalization and output head are applied to each block's
output at the position that predicts the next token. Only the last block's reading
is something the model was trained to produce, so it is checked against the real
output distribution on every forward pass and the capture stops if they disagree.
"""

from __future__ import annotations

import torch

from .models import block_path

# Names the step between the last block and the output head goes by, next to the list
# of blocks: a final normalization, or the mixer that narrows Qwen 4's widened stream.
FINAL_NORMS = (
    "norm",
    "ln_f",
    "final_layer_norm",
    "final_layernorm",
    "hyper_connection_mixer",
)
TOP = 3
# How far the last block's reading may sit from the real logits, relative to their scale.
TOLERANCE = 1e-3
HALF_PRECISION_TOLERANCE = 5e-2
METHOD = (
    "Logit lens · the model's final normalization and output head applied to each "
    "block's output at the last context position"
)


def final_norm(model):
    """The normalization between the last block and the output head, if it is known."""
    path = block_path(model)
    if path is None:
        return None
    owner = model.get_submodule(path.rpartition(".")[0])
    for name in FINAL_NORMS:
        module = getattr(owner, name, None)
        if isinstance(module, torch.nn.Module):
            return module
    return None


class LensCapture:
    """Keeps each block's last-position output during a forward pass and reads it back."""

    def __init__(self, model, blocks, listen=True):
        # A model with no final normalization is read through its head alone. If a
        # normalization exists under a name not known here, the check in read() fails.
        self.norm = final_norm(model) or torch.nn.Identity()
        self.head = model.get_output_embeddings()
        if self.head is None or not len(blocks):
            raise ValueError(
                "The logit lens could not find this model's blocks and output head. "
                "Turn off Capture logit lens."
            )
        # Gemma 2 squashes its logits before the softmax.
        self.softcap = getattr(model.config, "final_logit_softcapping", None)
        half = next(model.parameters()).dtype == torch.float16
        self.tolerance = HALF_PRECISION_TOLERANCE if half else TOLERANCE
        self.states = {}
        self.count = len(blocks)
        # listen=False reads states the caller supplies instead of hooking the blocks.
        self.hooks = [
            block.register_forward_hook(self.keep(index))
            for index, block in enumerate(blocks if listen else [])
        ]

    def keep(self, index):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            self.states[index] = hidden[0, -1].detach()

        return hook

    def read(self, logits, chosen, tokenizer):
        """One record per block: its top guesses, and where the produced token stood."""
        states = torch.stack([self.states[i] for i in range(self.count)])
        self.states.clear()
        try:
            projected = self.head(self.norm(states)).float()
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                "The logit lens cannot read this architecture: what its blocks pass on "
                "does not fit its output head. Turn off Capture logit lens to generate "
                "without it."
            ) from exc
        if self.softcap:
            projected = torch.tanh(projected / self.softcap) * self.softcap
        if not torch.isfinite(projected).all():
            raise ValueError(
                "The logit lens produced nonfinite values. Try CPU / float32, "
                "or turn off Capture logit lens."
            )
        scale = max(1.0, float(logits.abs().max()))
        difference = float((projected[-1] - logits).abs().max()) / scale
        if not difference <= self.tolerance:
            raise ValueError(
                "The logit lens does not reproduce this model's own output: the last "
                f"block's reading is off by {difference:.1%} of the logit scale. "
                "Turn off Capture logit lens to generate without it."
            )
        probabilities = torch.softmax(projected, dim=-1)
        values, ids = torch.topk(probabilities, min(TOP, probabilities.shape[-1]))
        produced = probabilities[:, chosen]
        ranks = (probabilities > produced[:, None]).sum(dim=-1) + 1
        return [
            {
                "layer": layer,
                "top": [
                    {
                        "id": token,
                        "text": tokenizer.decode([token], skip_special_tokens=False),
                        "probability": probability,
                    }
                    for token, probability in zip(layer_ids, layer_values, strict=True)
                ],
                "probability": probability,
                "rank": rank,
            }
            for layer, (layer_ids, layer_values, probability, rank) in enumerate(
                zip(
                    ids.tolist(),
                    values.tolist(),
                    produced.tolist(),
                    ranks.tolist(),
                    strict=True,
                )
            )
        ]

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.states.clear()
