"""Deterministic joint Q4 draw identities shared by uncertainty and contributions."""
from __future__ import annotations

import numpy as np

from .settings import SEED


def draw_joint(replicate, upstream_ids, families, organizations):
    rng = np.random.default_rng(SEED + int(replicate))
    upstream = int(rng.choice(np.asarray(upstream_ids)))
    family_draw = rng.choice(np.asarray(families), len(families), replace=True)
    organization_draw = rng.choice(np.asarray(organizations), len(organizations), replace=True)
    return upstream, family_draw, organization_draw, rng
