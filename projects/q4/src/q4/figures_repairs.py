"""Figures for the calibrated record, distribution contributions, and distinct uncertainties."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import OUT, T0


def _save(name, source, draw, caption):
    if source.empty:
        return
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    source.to_csv(folder / f"{name}_source.csv", index=False)
    fig = draw(source)
    fig.suptitle(caption, fontsize=10)
    fig.savefig(folder / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _main_scenario(frame):
    data = frame.copy()
    if "rhoC" in data:
        data = data[np.isclose(data.rhoC.astype(float), 0.5)]
    if "tau" in data:
        data = data[np.isclose(data.tau.astype(float), 2)]
    elif "tau_years" in data:
        data = data[np.isclose(data.tau_years.astype(float), 2)]
    elif "rhoT" in data:
        data = data[np.isclose(data.rhoT.astype(float), 1)]
    if "compute_conversion" in data:
        data = data[np.isclose(data.compute_conversion.astype(float), 1)]
    return data


def _figures():
    tables = OUT / "tables"

    intervals = pd.read_csv(tables / "shapley_conditional_intervals.csv")
    point = json.loads((OUT / "models/shapley_decomposition.json").read_text(encoding="utf-8"))
    names = ["scale_points", "non_scale_time_association_points"]
    contribution = intervals[intervals.component.isin(names)].copy()
    contribution["point"] = contribution.component.map(point)
    def draw_contribution(frame):
        fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
        y = np.arange(len(frame))
        ax.hlines(y, frame.p025, frame.p975, color="tab:blue", linewidth=5, alpha=0.5)
        ax.scatter(frame.point, y, color="black", zorder=3, label="Point estimate")
        ax.axvline(0, color="red", linestyle=":")
        ax.set_yticks(y, frame.component)
        ax.set_xlabel("Contribution / score points")
        ax.legend(fontsize=8)
        return fig
    count = int(contribution.n.iloc[0]) if "n" in contribution and not contribution.empty else "saved"
    _save("shapley_signed_intervals", contribution, draw_contribution,
          f"{count} family-block Bootstrap draws; full-distribution Shapley")

    grid = pd.read_csv(tables / "frontier_scenario_curves.csv")
    grid = _main_scenario(grid)
    history = pd.read_csv(tables / "observed_record_history.csv")
    def draw_frontier(frame):
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
        populations = ["pretrained", "chat_finetuned"]
        for ax, population in zip(axes, populations):
            old = history[history.population.eq(population)].copy()
            if not old.empty:
                old["h_years"] = ((pd.to_datetime(old.date) - T0).dt.days / 365.25)
                ax.plot(old.h_years, old.record_S, "k-", label="Observed record")
            future = frame[frame.population.eq(population)].sort_values("h_years")
            if not future.empty:
                ax.plot(future.h_years, future.record_frontier,
                        color="tab:blue", label="Calibrated record")
                potential = next(
                    (name for name in ["structural_record_frontier", "structural_potential",
                                       "potential_new_model"] if name in future), None)
                if potential in future:
                    ax.plot(future.h_years, future[potential], color="tab:orange",
                            linestyle=":", label="Unshrunk structural potential")
            ax.set_ylabel(population + " score / 100")
            ax.legend(fontsize=8)
        axes[-1].set_xlabel("Years from data cutoff")
        return fig
    _save("record_calibrated_vs_structural", grid, draw_frontier,
          "Observed open-weight record, calibrated forecast, and structural potential")

    point = pd.read_csv(tables / "frontier_target_dates.csv")
    point = _main_scenario(point)[["population", "label", "record_frontier"]].copy()
    parameter = tables / "forecast_parameter_intervals_v1_2.csv"
    structural = tables / "structural_same_metric_envelopes_v1_2.csv"
    if not parameter.is_file():
        parameter = tables / "forecast_parameter_intervals_v1_1.csv"
    if not structural.is_file():
        structural = tables / "structural_same_metric_envelopes_v1_1.csv"
    structural_frame = pd.read_csv(structural) if structural.is_file() else None
    structural_low, structural_high = (
        ("structural_potential_low", "structural_potential_high")
        if structural_frame is not None and
        {"structural_potential_low", "structural_potential_high"}.issubset(
            structural_frame.columns)
        else ("low", "high"))
    sources = [
        ("parameter", parameter, "p025", "p975"),
        ("record_error", tables / "forecast_record_error_bands.csv", "band_low", "band_high"),
        ("structural", structural, structural_low, structural_high),
    ]
    rows = []
    for kind, path, low, high in sources:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if not {"population", "label", low, high}.issubset(frame):
            continue
        merged = point.merge(frame[["population", "label", low, high]],
                             on=["population", "label"], validate="one_to_one")
        for r in merged.itertuples(index=False):
            lo, hi = float(getattr(r, low)), float(getattr(r, high))
            if np.isfinite(lo) and np.isfinite(hi):
                rows.append(dict(population=r.population, label=r.label,
                                 point=r.record_frontier, kind=kind, low=lo, high=hi))
    bands = pd.DataFrame(rows, columns=["population", "label", "point", "kind", "low", "high"])
    def draw_uncertainty(frame):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, layout="constrained")
        colors = {"parameter": "tab:blue", "record_error": "tab:orange",
                  "structural": "tab:green"}
        offsets = {"parameter": -0.22, "record_error": 0, "structural": 0.22}
        for ax, population in zip(axes, ["pretrained", "chat_finetuned"]):
            part = frame[frame.population.eq(population)]
            labels = list(dict.fromkeys(part.label))
            for kind in colors:
                group = part[part.kind.eq(kind)]
                if group.empty:
                    continue
                y = np.array([labels.index(label) for label in group.label]) + offsets[kind]
                ax.hlines(y, group.low, group.high, color=colors[kind],
                          linewidth=4, label=kind.replace("_", " "))
            points = part.drop_duplicates("label")
            ax.scatter(points.point,
                       [labels.index(label) for label in points.label],
                       color="black", s=18, zorder=3, label="Point")
            ax.set_yticks(range(len(labels)), labels, fontsize=7)
            ax.set_xlabel("Six-task score / 100")
            ax.set_title(population)
            ax.legend(loc="lower right", fontsize=7)
        return fig
    title = ("Parameter interval, mature record-error interval, unshrunk structural envelope"
             if "record_error" in bands.kind.values
             else "Parameter interval and unshrunk structural envelope; record error unavailable")
    _save("three_uncertainty_kinds", bands, draw_uncertainty, title)
