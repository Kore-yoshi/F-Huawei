"""Verified pretrained N/D sample and Q4 score-scale evolution covariates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .bridge import score_logit
from .common import OUT, REF, SIX, T0, frozen_parameters, lscale, scale_coordinate, save_json
MODEL_DEFS = {
    "scale_only": ("x",),
    "time_only": ("t",),
    "scale_time": ("x", "t"),
}

from .evolution_fit import group_weights

def _training() -> pd.DataFrame:
    cross = pd.read_csv(OUT / "tables/approved_nd_verified.csv")
    cross = cross[cross.eligible_main.eq(True)].copy()
    c1 = pd.read_csv(OUT / "tables/C1_canonical_models.csv")
    pilot = pd.read_csv(REF / "pilot/approved_evolution_training.csv")
    if len(cross) != 45 or set(cross.Model_lb) != set(pilot.Model_lb):
        raise RuntimeError("verified 45-row population differs from reviewed model group inventory")
    families = pilot.set_index("Model_lb").family.to_dict()
    c1fields = ["Model_trim", "S_mean6", "Submission Date", "Type", "Hub License", "open_main", "open_strict"] + SIX
    cross = cross.merge(c1[c1fields], left_on="Model_lb", right_on="Model_trim", validate="one_to_one")
    if not cross.open_main.all() or not cross.Type.eq("🟢 pretrained").all():
        raise RuntimeError("verified main evolution population not open literal pretrained")
    cross["family"] = cross.Model_lb.map(families)
    cross["release"] = pd.to_datetime(cross.C4_release_raw, errors="coerce")
    cross["submit"] = pd.to_datetime(cross["Submission Date"], errors="coerce")
    if cross.release.isna().any() or cross.release.gt(T0).any() or cross.submit.isna().any():
        raise RuntimeError("evolution publication/submission dates missing or after archive cutoff")
    cross["N_input"] = cross.N_input_B.astype(float) * 1e9
    cross["D_cumulative"] = cross.D_seen.astype(float)
    pars = frozen_parameters()
    cross["L_scale"] = lscale(cross.N_input.to_numpy(), cross.D_cumulative.to_numpy(), pars)
    cross["x"] = scale_coordinate(cross.N_input.to_numpy(), cross.D_cumulative.to_numpy(), pars)
    cross["t"] = (cross.release - pd.Timestamp("2023-01-01")).dt.days / 365.25
    cross["z"] = score_logit(cross.S_mean6)
    cross["w_family"] = group_weights(cross.family)
    cross["N_above_B1_max_factor"] = np.maximum(1, cross.N_input / (11.965825e9))
    cross["D_above_B1_max_factor"] = np.maximum(1, cross.D_cumulative / (299.893e9))
    cross.to_csv(OUT / "tables/evolution_training45.csv", index=False)
    # The independent pilot is a checksum of the reviewed grouping and scale,
    # never the source of final numerical predictions.
    q = cross.set_index("Model_lb").sort_index()
    p = pilot.set_index("Model_lb").sort_index()
    if not np.allclose(q.L_scale, p.L_scale, rtol=1e-9, atol=1e-9):
        raise RuntimeError("reconstructed frozen-Q2 L_scale disagrees with reviewed pilot")
    return cross
