"""Genetic memory: inherit trained weights from parent models.

When a child has compatible layer dimensions with a parent,
copy the parent's trained weights to give the child a head start.
This is Lamarckian evolution — learned traits get passed down.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch

from seedcode.models.transformer import TinyCodeModel
from seedcode.core.config import ModelConfig

logger = logging.getLogger(__name__)


def inherit_weights(
    child_model: TinyCodeModel,
    parent_path: str | Path,
    device: str = "cpu",
) -> tuple[TinyCodeModel, list[str]]:
    """Transfer compatible weights from a parent checkpoint to a child model.

    Only copies weights where dimensions match exactly.
    Returns the child model and a log of which layers were inherited.
    """
    parent_path = Path(parent_path)
    if not parent_path.exists():
        logger.warning(f"Parent checkpoint not found: {parent_path}")
        return child_model, []

    parent_data = torch.load(parent_path, map_location=device, weights_only=False)
    parent_state = parent_data["state_dict"]
    child_state = child_model.state_dict()

    inherited: list[str] = []
    skipped: list[str] = []

    parameter_names = {name for name, _ in child_model.named_parameters(remove_duplicate=False)}
    for key in child_state:
        if key not in parameter_names:
            continue  # do not count or inherit fixed attention masks
        if key in parent_state:
            if child_state[key].shape == parent_state[key].shape:
                child_state[key] = parent_state[key].clone()
                inherited.append(key)
            else:
                skipped.append(f"{key}: child={child_state[key].shape} != parent={parent_state[key].shape}")
        else:
            skipped.append(f"{key}: not in parent")

    child_model.load_state_dict(child_state)

    logger.info(f"Weight inheritance: {len(inherited)}/{len(child_state)} layers copied, "
                f"{len(skipped)} skipped")
    return child_model, inherited
