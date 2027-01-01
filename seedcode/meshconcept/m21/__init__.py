"""MeshConcept M2.1: micro-model reliability and composition diagnostics.

Isolated extension of Phase 1.  Implements representations C0-C4, primitive
failure diagnostics, capacity/training sweeps, intermediate-domain conditions
E0-E2, error-propagation controls F0-F5, a synthetic discrete concept world
(G1-G4) and frozen-protocol confirmation.  M3 learned routing and later
milestones are intentionally not implemented.
"""
from seedcode.meshconcept.m21.common import (
    CONFIRMATION_DATASET_SEEDS, DEV_DATASET_SEED, DEV_SUITE_SEED, M21_SEEDS,
    ResourceBudget, ResourceTracker, StageCache,
)
from seedcode.meshconcept.m21.protocol import (
    M21Protocol, create_m21_protocol, load_m21_protocol, save_m21_protocol,
    verify_m21_fingerprints,
)

__all__ = [
    "M21_SEEDS", "DEV_DATASET_SEED", "DEV_SUITE_SEED", "CONFIRMATION_DATASET_SEEDS",
    "ResourceBudget", "ResourceTracker", "StageCache", "M21Protocol",
    "create_m21_protocol", "load_m21_protocol", "save_m21_protocol",
    "verify_m21_fingerprints",
]
