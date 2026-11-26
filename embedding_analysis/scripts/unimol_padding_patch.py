"""Mask the padded key positions in Uni-Mol2's self-attention.

`unimol_tools` pads `attn_bias` with its padding index, 0, which is the additive
bias a real token also receives, so padded positions are not masked and a
molecule's embedding depends on the length of the longest molecule in its batch.
The pretraining pipeline (`unimol2/unimol2/data/unimol2_dataset.py`,
`pad_attn_bias`) fills those positions with ``-inf`` instead. This rebuilds the
bias from `atom_mask`, which the collator does pad correctly.

Applying it is a no-op at ``batch_size=1``, where no padding exists.
"""

import torch
from unimol_tools.models import unimolv2

NEG = -1e4
_orig = unimolv2.UniMolV2Model.batch_collate_fn


def _patched(self, samples):
    batch, label = _orig(self, samples)
    am = batch["atom_mask"]
    b, length = am.shape
    mask = torch.cat([torch.ones(b, 1, dtype=am.dtype), am], dim=1).float()
    batch["attn_bias"] = (
        (1.0 - mask).unsqueeze(1).expand(b, length + 1, length + 1) * NEG
    ).clone()
    return batch, label


def apply():
    unimolv2.UniMolV2Model.batch_collate_fn = _patched
