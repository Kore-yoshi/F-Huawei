"""Audit whether the archived Q1 coefficient draws reproduce current Q1 bootstrap.

This script reads frozen artifacts only. It never refits Q1 or Q2. Run with
``python runs/q1_current_63_64/audit/verify_q1_bootstrap_equivalence.py``.
"""

from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
Q2 = HERE.parents[2]
Q1_RUN = Q2 / "imports" / "Q1-current"
INTERFACE = Q2 / "imports" / "Q1-current" / "models" / "q2_named_interface.json"
ARCHIVED_DRAWS = Q2 / "imports" / "Q1-v2.1" / "models" / "fixed_hyperparameter_model_bootstrap300.npz"
TEST = Q1_RUN / "intermediate" / "paired_test_1m.parquet"
METRICS = Q1_RUN / "tables" / "mixture_model_bootstrap300_replicates.csv"
REFIT = Q1_RUN / "tables" / "quality_reference_refit_resample20.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=HERE,
                        help='Directory for new audit reports; frozen input files remain unchanged')
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    interface = json.loads(INTERFACE.read_text(encoding="utf-8"))
    assert interface["version"] == "Q1-current"
    frame = pd.read_parquet(TEST)
    domains = interface["input_domains"]
    targets = interface["targets"]
    p = frame[[f"p_{name}" for name in domains]].to_numpy(float)
    y = frame[[f"loss_the_pile_{name}" for name in targets]].to_numpy(float)
    observed_macro = y.mean(axis=1)

    metrics = pd.read_csv(METRICS)
    metrics = metrics.loc[metrics["dataset"].eq("test_1m")].sort_values("replicate")
    np.testing.assert_array_equal(metrics["replicate"], np.arange(1, 301))

    with np.load(ARCHIVED_DRAWS) as draws:
        assert draws["beta"].shape == (300, len(domains), len(targets))
        assert draws["a"].shape == draws["beta"].shape
        assert draws["gamma"].shape == (300, len(domains), len(domains), len(targets))
        assert float(draws["tau"]) == float(interface["tau"])
        assert float(draws["lam"]) == float(interface["lambda"])
        assert float(draws["kappa"]) == float(interface["kappa"])
        logp = np.log1p(p / float(draws["tau"]))
        calculated = []
        for draw in range(300):
            prediction = (
                p @ draws["beta"][draw]
                + logp @ draws["a"][draw]
                + 0.5 * np.einsum(
                    "ni,ijd,nj->nd", p, draws["gamma"][draw], p, optimize=True
                )
            )
            macro = prediction.mean(axis=1)
            calculated.append(
                (
                    float(np.sqrt(np.mean((observed_macro - macro) ** 2))),
                    float(spearmanr(observed_macro, macro).statistic),
                )
            )
        seed = int(draws["seed"])
        n_train = int(draws["n_train"])

    calculated = np.asarray(calculated)
    recorded = metrics[["macro_RMSE", "macro_Spearman"]].to_numpy(float)
    diff = np.abs(calculated - recorded)
    matches = np.all(np.isclose(calculated, recorded, atol=1e-10, rtol=0), axis=1)
    refit = pd.read_csv(REFIT)
    per_domain_refit = [
        c for c in refit.columns
        if c.startswith("Q_mean_") and c != "Q_mean_change"
    ]
    result = {
        "purpose": "Strong per-replicate equivalence check for archived coefficient draws against the frozen current-Q1 snapshot embedded in Q2",
        "status": "verified_current_equivalent" if bool(matches.all()) else "mismatch_do_not_use",
        "draw_provenance": "archived Q1-v2.1 path; not relabelled as an original Q1-current export",
        "q1_validation_source": "frozen Q1-current snapshot in Q2 imports, copied byte-for-byte from the local freeze-time Q1 output",
        "current_interface_version": interface["version"],
        "current_interface_source_model_sha256": interface["source_model_sha256"],
        "draw_seed": seed,
        "draw_training_recipe_count": n_train,
        "test_recipe_count": len(frame),
        "input_domain_count": len(domains),
        "target_domain_count": len(targets),
        "replicate_count": len(calculated),
        "matching_replicates_at_absolute_tolerance_1e_minus_10": int(matches.sum()),
        "max_abs_RMSE_difference": float(diff[:, 0].max()),
        "max_abs_Spearman_difference": float(diff[:, 1].max()),
        "per_domain_reference_refit_columns": per_domain_refit,
        "current_reference_refit_replicates": int(len(refit)),
        "per_domain_reference_refit_available": bool(per_domain_refit),
        "inputs_sha256": {str(path): sha256(path) for path in (INTERFACE, ARCHIVED_DRAWS, TEST, METRICS, REFIT)},
        "inputs_sha256_relative": {path.relative_to(Q2).as_posix(): sha256(path) for path in (INTERFACE, ARCHIVED_DRAWS, TEST, METRICS, REFIT)},
    }
    destination.mkdir(parents=True, exist_ok=True)
    output_json = destination / "q1_bootstrap_equivalence.json"
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md = destination / "q1_bootstrap_equivalence.md"
    output_md.write_text(
        "# Q1 系数抽样与当前冻结版本的逐次等价审计\n\n"
        f"结论：**{result['status']}**。旧归档文件保留原有 Q1-v2.1 来源标签；本审计通过当前 Q1 输出验证其抽样系数可逐次复现。\n\n"
        f"- 当前命名接口来源模型 SHA-256：`{interface['source_model_sha256']}`。\n"
        f"- 旧系数抽样 SHA-256：`{result['inputs_sha256'][str(ARCHIVED_DRAWS)]}`；种子 {seed}，训练配方 {n_train} 行。\n"
        f"- 用 Q2 内冻结的当前 Q1 快照中 {len(frame)} 条 `test_1m` 配方和 13 个目标重算全部 300 次宏平均 RMSE、Spearman。"
        f"逐次匹配 {int(matches.sum())}/300；最大绝对差分别为 {diff[:, 0].max():.3g} 和 {diff[:, 1].max():.3g}。\n"
        "- 当前 Q1 的 20 次 reference-refit 表仅保存整体 `Q_mean_change` 等统计，"
        f"逐域 `Q_mean_*` 列数为 {len(per_domain_refit)}。不能从该表直接传播逐域质量均值到 Q2；"
        "旧 Q1-v2.1 的逐域列不能替代当前冻结输出。\n\n"
        "此审计只证明已存系数抽样与当前 Q1 的逐次 bootstrap 指标等价，不重新拟合 Q1。"
        "参数抽样区间仍是固定超参数条件下的区间；它不覆盖桥接结构情景的不确定性。\n",
        encoding="utf-8",
    )
    print(json.dumps({k: result[k] for k in (
        "status", "matching_replicates_at_absolute_tolerance_1e_minus_10",
        "max_abs_RMSE_difference", "max_abs_Spearman_difference",
        "per_domain_reference_refit_available",
    )}, ensure_ascii=False))
    if not matches.all():
        raise SystemExit("Archived draws do not reproduce current Q1 bootstrap; do not use them")


if __name__ == "__main__":
    main()
