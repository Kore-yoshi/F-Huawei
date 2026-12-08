"""Evidence figures generated only from this run's saved tables."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import OUT


def _save(name, source, draw, title):
    if source.empty:
        return
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    source.to_csv(folder / f"{name}_source.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    draw(ax, source)
    ax.set_title(title, fontsize=10)
    fig.savefig(folder / f"{name}.png", dpi=170)
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)


def figures():
    tables = OUT / "tables"

    canonical = pd.read_csv(tables / "C1_canonical_models.csv")
    scored = canonical[canonical.S_mean6.notna()]
    by_type = scored.groupby("type_class").S_mean6.agg(["count", "median"]).reset_index()
    def draw_type(ax, frame):
        ax.bar(frame.type_class, frame["median"])
        ax.set_ylabel("Six-task mean / 100")
        ax.tick_params(axis="x", rotation=35)
    _save("score_by_type", by_type, draw_type, "C1 complete six-task submissions by model type")

    bridge = pd.read_csv(tables / "C6_high_bridge_LOO.csv")
    bridge = bridge[bridge.target.eq("LB_Average")]
    def draw_bridge(ax, frame):
        ax.scatter(frame.observed_score, frame.loo_prediction, label="High bridge")
        ax.scatter(frame.observed_score, frame.constant_loo_prediction, label="Constant")
        lim = [min(frame.observed_score.min(), frame.loo_prediction.min()),
               max(frame.observed_score.max(), frame.loo_prediction.max())]
        ax.plot(lim, lim, "k:", label="Ideal")
        ax.set_xlabel("Observed six-task score")
        ax.set_ylabel("Leave-one-out prediction")
        ax.legend()
    _save("high_bridge_LOO", bridge, draw_bridge,
          f"C6 High same-source bridge (n={len(bridge)})")

    medium = pd.read_csv(tables / "C6_medium_source_type.csv")
    medium = medium[medium.n.ge(3)]
    def draw_medium(ax, frame):
        ax.scatter(frame.n, frame.rho_improvement)
        ax.axhline(0, color="black", linestyle=":")
        ax.set_xlabel("Models in source/type stratum")
        ax.set_ylabel("Within-source Spearman rho")
    _save("medium_source_diagnostic", medium, draw_medium,
          "C6 Medium source and type strata")

    lofo = pd.read_csv(tables / "evolution_LOFO_predictions.csv")
    lofo = lofo[lofo.model.eq("scale_time")]
    def draw_lofo(ax, frame):
        ax.scatter(frame.observed, frame.predicted, alpha=0.7)
        hi = max(frame.observed.max(), frame.predicted.max())
        ax.plot([0, hi], [0, hi], "k:")
        ax.set_xlabel("Observed score")
        ax.set_ylabel("Held-family prediction")
    _save("evolution_LOFO", lofo, draw_lofo,
          f"Family-held-out capability prediction (n={len(lofo)})")

    components = pd.read_csv(tables / "shapley_components.csv")
    def draw_contrib(ax, frame):
        ax.bar(frame.component, frame.points)
        ax.axhline(0, color="black")
        ax.set_ylabel("Score points")
        ax.tick_params(axis="x", rotation=20)
    _save("shapley_contribution", components, draw_contrib,
          "2023–2024 distribution Shapley association")

    bbh = pd.read_csv(tables / "C8_BBH24_stratified.csv")
    bbh = bbh[bbh.axis.eq("all")]
    def draw_bbh(ax, frame):
        x = np.arange(len(frame))
        ax.bar(x, frame.mean_raw)
        ax.set_xticks(x, [name.replace("leaderboard_bbh_", "") for name in frame.task],
                      rotation=90, fontsize=6)
        ax.set_ylabel("Raw acc_norm / 1")
    _save("BBH24_raw_tasks", bbh, draw_bbh,
          "C8 BBH 24 leaf tasks; raw scoring namespace")

    standard_path = tables / "C8_BBH24_standardized_year.csv"
    if standard_path.is_file():
        standardized = pd.read_csv(standard_path)
        standardized = standardized[
            standardized.status.eq("descriptive_common_support_standardized")].copy()
        standardized = standardized.sort_values(
            "standardized_difference_2024_minus_2023")
        def draw_standardized(ax, frame):
            x = np.arange(len(frame))
            ax.bar(x, frame.standardized_difference_2024_minus_2023)
            ax.axhline(0, color="black", linewidth=0.7)
            ax.set_xticks(x, [name.replace("leaderboard_bbh_", "") for name in frame.task],
                          rotation=90, fontsize=6)
            ax.set_ylabel("2024 − 2023 raw score")
        _save("BBH24_standardized_year", standardized, draw_standardized,
              "C8 BBH24: C2 release year, fixed common type × size composition")

    c4 = pd.read_csv(tables / "C4_compute_population.csv")
    trend = json.loads((OUT / "models/C4_compute_trend.json").read_text(encoding="utf-8"))
    def draw_compute(ax, frame):
        ax.scatter(frame.tC, frame.logC_1e23, s=8, alpha=0.35)
        years = np.sort(frame.tC.to_numpy())
        ax.plot(years, trend["aC"] + trend["gC"] * years, color="red")
        ax.set_xlabel("Years from data cutoff")
        ax.set_ylabel("ln(training FLOPs / 1e23)")
    _save("C4_compute_quantile", c4, draw_compute,
          f"C4 eligible compute trend, q={trend.get('q', 0.9)} (n={len(c4)})")

    q3 = pd.read_csv(tables / "Q3_main_anchor_bridge.csv")
    if {"Loss", "score_conditional_reference"}.issubset(q3):
        def draw_q3(ax, frame):
            ax.scatter(frame.Loss, frame.score_conditional_reference)
            ax.set_xlabel("Frozen Q3 generalized Loss")
            ax.set_ylabel("Conditional reference score / 100")
        _save("Q3_loss_to_score", q3, draw_q3,
              "Q3 conditional mapping; empirical support is separately flagged")
