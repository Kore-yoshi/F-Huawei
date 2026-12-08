"""独立复核《质量冲突消解.md》规定的样本级与领域级结果。

用法：python code/scripts/verify_quality_conflict.py --output-dir runs/reproduction
只读取冻结的基础 Q 与本阶段产物；成功后写 audit/quality_conflict_verification.json。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from q1.constants import DOMAINS, QUALITY
from q1 import runtime as rt


EPS = 0.01
VALUE = {"fineweb_edu", "qurater[2]", "qurater[3]", "modernbert_reasoning"}
DEFECT = {
    "ad_en", "modernbert_cleanliness", "rps_doc_frac_chars_top_2gram",
    "rps_doc_frac_chars_top_3gram",
}
PROFESSIONAL = {"modernbert_professionalism", "qurater[1]", "modernbert_reasoning"}
READABLE = {"modernbert_readability", "fluency_en", "qurater[0]"}
B_DOMAINS = {"arxiv", "github", "stackexchange"}
PAIRS = (
    ("fineweb_edu", "qurater[3]"),
    ("modernbert_professionalism", "qurater[1]"),
    ("modernbert_readability", "qurater[0]"),
    ("fluency_en", "modernbert_readability"),
)
GROUPS = {
    "edu": ("fineweb_edu", "qurater[2]", "qurater[3]", "modernbert_reasoning"),
    "professional": ("modernbert_professionalism", "qurater[1]", "modernbert_reasoning"),
    "readability": ("modernbert_readability", "fluency_en", "qurater[0]"),
}
GROUP_FOR = {
    item: group for group, members in GROUPS.items() for item in members
    if item != "modernbert_reasoning"
}
GROUP_FOR["modernbert_reasoning"] = "edu"
INDEX = {name: j for j, name in enumerate(QUALITY)}
CHILDREN = tuple(f"qurater[{j}]" for j in range(4))
ATOL = 2e-9


def fail(message: str) -> None:
    raise AssertionError(message)


def close(actual, expected, label: str, atol: float = ATOL) -> float:
    a = np.asarray(actual, float)
    b = np.asarray(expected, float)
    if a.shape != b.shape:
        fail(f"{label}: shape {a.shape} != {b.shape}")
    if not np.allclose(a, b, rtol=0, atol=atol, equal_nan=True):
        bad = np.flatnonzero(~np.isclose(a.ravel(), b.ravel(), rtol=0, atol=atol, equal_nan=True))
        k = int(bad[0])
        fail(f"{label}: first mismatch at flat row {k}: {a.ravel()[k]} != {b.ravel()[k]}")
    return float(np.nanmax(np.abs(a - b))) if a.size else 0.0


def parsed(value, label: str):
    if isinstance(value, (list, dict)):
        return value
    if pd.isna(value) or value == "":
        return []
    try:
        return json.loads(value)
    except (TypeError, ValueError) as exc:
        fail(f"{label}: invalid JSON: {exc}")


def midcdf(x, reference):
    """A1 经验分布中的中间秩；同值取中点。"""
    x = np.asarray(x, float)
    reference = np.asarray(reference, float)
    reference = reference[np.isfinite(reference)]
    if not len(reference):
        fail("Empty A1 empirical reference")
    unique, mass = np.unique(reference, return_counts=True)
    cumulative = np.cumsum(mass)
    pos = np.searchsorted(unique, x)
    clipped = np.minimum(pos, len(unique) - 1)
    same = (pos < len(unique)) & (unique[clipped] == x)
    result = np.zeros(len(x), float)
    result[same] = (cumulative[clipped[same]] - mass[clipped[same]] / 2) / len(reference)
    between = ~same & (pos > 0) & (pos < len(unique))
    result[between] = cumulative[pos[between] - 1] / len(reference)
    result[pos == len(unique)] = 1.0
    result[~np.isfinite(x)] = np.nan
    return result


def geometric(values, weights):
    return (np.exp(np.log(EPS + (1 - EPS) * values) @ weights) - EPS) / (1 - EPS)


def align(frame: pd.DataFrame, ids: pd.Index, label: str) -> pd.DataFrame:
    if "id" not in frame or frame.id.isna().any() or frame.id.astype(str).duplicated().any():
        fail(f"{label}: IDs are missing or duplicated")
    current = frame.set_index(frame.id.astype(str), drop=False)
    if len(current) != len(ids) or not current.index.difference(ids).empty or not ids.difference(current.index).empty:
        fail(f"{label}: ID set differs from frozen Q")
    return current.loc[ids].reset_index(drop=True)


def require(frame: pd.DataFrame, fields: set[str], label: str) -> None:
    missing = fields - set(frame.columns)
    if missing:
        fail(f"{label}: missing columns {sorted(missing)}")


def verify() -> dict:
    root = rt.outdir()
    scored = pd.read_parquet(root / "intermediate/quality_scored_unique.parquet")
    utility = pd.read_parquet(root / "intermediate/quality_utilities_imputed.parquet")
    raw = pd.read_parquet(root / "intermediate/quality_unique_documents_raw.parquet",
                          columns=["id", "qurater"])
    resolved = pd.read_parquet(root / "intermediate/quality_conflict_resolved.parquet")
    weights_table = pd.read_csv(root / "tables/quality_indicator_weights.csv")
    domains_table = pd.read_csv(root / "tables/quality_conflict_domains.csv")
    classes_table = pd.read_csv(root / "tables/quality_conflict_classes.csv")

    require(scored, {"id", "domain", "source_tag", "Q", "length_bin"}, "frozen Q")
    ids = pd.Index(scored.id.astype(str))
    if ids.has_duplicates:
        fail("Frozen Q has duplicated document IDs")
    utility = align(utility, ids, "22 utilities")
    raw = align(raw, ids, "raw QuRating")
    resolved = align(resolved, ids, "resolved")
    require(resolved, {
        "id", "domain", "source_tag", "length_bin", "Q", "Q_star", "J",
        "J_domain_p95", "high_conflict", "conflict_class",
        "main_conflict_indicators", "main_conflict_contributions",
        "main_conflict_directions", "main_conflict_domain_percentiles",
        "A_high_value_triggers", "A_hard_defect_triggers", "A_ad_gate",
        "A_cleanliness_gate", "A_repetition_gate", "B_source_domain",
        "B_high_professional_triggers", "B_low_readability_triggers",
        "C_trigger_pair", "C_pair_difference", "C_pair_threshold",
        "C_suspected_scorer", "C_scorer_reliability",
        "D_downweighted_indicators", "D_original_weights", "D_adjusted_weights",
    }, "resolved")
    for field in ("domain", "source_tag", "length_bin"):
        if not resolved[field].equals(scored[field]):
            fail(f"resolved {field} differs from frozen Q")
    close(resolved.Q, scored.Q, "frozen Q copied unchanged", atol=1e-12)

    if len(weights_table) != len(QUALITY) or set(weights_table.indicator) != set(QUALITY):
        fail("Frozen indicator weights are not exactly the 22 quality fields")
    wmap = weights_table.set_index("indicator").weight
    weights = wmap.loc[QUALITY].to_numpy(float)
    if (weights <= 0).any():
        fail("Frozen weights must be positive")
    close(weights.sum(), 1.0, "frozen weight sum", atol=1e-12)
    z = utility[["u_" + name for name in QUALITY]].to_numpy(float)
    if not np.isfinite(z).all() or np.min(z) < -1e-12 or np.max(z) > 1 + 1e-12:
        fail("22 utilities must be finite and in [0,1]")
    close(geometric(z, weights), scored.Q, "frozen geometric Q", atol=1e-12)

    domain = scored.domain.to_numpy(str)
    source_tag = scored.source_tag.to_numpy(str)
    length_bin = scored.length_bin.to_numpy()
    reference = source_tag == "A1"
    if set(domain) != set(DOMAINS):
        fail("Frozen domains differ from seven quality domains")
    A = z @ weights
    G = np.exp(np.log(z + EPS) @ weights)
    expected_J = np.log(A + EPS) - np.log(G + EPS)
    max_j_error = close(resolved.J, expected_J, "document AM-GM gap J")
    p95 = {}
    expected_p95 = np.empty(len(scored), float)
    for dom in DOMAINS:
        mask = domain == dom
        if not np.any(mask & reference):
            fail(f"{dom}: no A1 reference")
        p95[dom] = float(np.quantile(expected_J[mask & reference], 0.95))
        expected_p95[mask] = p95[dom]
    close(resolved.J_domain_p95, expected_p95, "A1 within-domain P95")
    expected_high = expected_J > expected_p95
    actual_high = resolved.high_conflict.to_numpy()
    if actual_high.dtype != bool or not np.array_equal(actual_high, expected_high):
        fail("High-conflict flag must equal J > A1 within-domain P95")
    label = resolved.conflict_class.astype(str).to_numpy()
    if set(label) - {"none", "A", "B", "C", "D"}:
        fail("Conflict class contains an invalid label")
    if np.any((label == "none") != ~actual_high):
        fail("Every high-conflict document needs one A/B/C/D label, and others need none")
    qstar = resolved.Q_star.to_numpy(float)
    if not np.isfinite(qstar).all() or np.min(qstar) < -1e-12 or np.max(qstar) > 1 + 1e-12:
        fail("Q_star is nonfinite or outside [0,1]")
    close(qstar[~actual_high], scored.Q.to_numpy(float)[~actual_high], "non-conflict Q_star=Q")

    # r and s always use the 22 parent dimensions; QuRating children are auxiliary.
    high_idx = np.flatnonzero(actual_high)
    high_A = A[high_idx]
    high_s = z[high_idx] - high_A[:, None]
    high_r_num = high_s ** 2 * weights
    high_variance = high_r_num.sum(axis=1)
    if np.any(high_variance <= 0):
        fail("A high-conflict document has zero weighted variance")
    high_r = high_r_num / high_variance[:, None]
    high_q = np.empty_like(high_r)
    for dom in DOMAINS:
        rows = np.flatnonzero(domain[high_idx] == dom)
        ref_rows = reference & (domain == dom)
        for j in range(len(QUALITY)):
            high_q[rows, j] = midcdf(z[high_idx[rows], j], z[ref_rows, j])

    # The four QuRating components are separately standardized on A1, without
    # creating four extra top-level dimensions in r, S, or the frozen weights.
    qraw = np.stack([np.asarray(value, float).reshape(-1) for value in raw.qurater])
    if qraw.shape != (len(scored), 4):
        fail("Raw QuRating is not four-dimensional")
    reference_weights = np.zeros(len(scored), float)
    for dom in DOMAINS:
        reference_weights[reference & (domain == dom)] = 1 / (len(DOMAINS) * np.sum(reference & (domain == dom)))
    # Weighted A1 midcdf for each child matches the frozen QuRating compression.
    def weighted_midcdf(x, values, w):
        ok = np.isfinite(values) & np.isfinite(w) & (w > 0)
        values, w = values[ok], w[ok]
        unique, inv = np.unique(values, return_inverse=True)
        mass = np.bincount(inv, weights=w)
        cumulative = np.cumsum(mass)
        pos = np.searchsorted(unique, x)
        clipped = np.minimum(pos, len(unique) - 1)
        same = (pos < len(unique)) & (unique[clipped] == x)
        out = np.zeros(len(x), float)
        out[same] = (cumulative[clipped[same]] - 0.5 * mass[clipped[same]]) / mass.sum()
        between = ~same & (pos > 0) & (pos < len(unique))
        out[between] = cumulative[pos[between] - 1] / mass.sum()
        out[pos == len(unique)] = 1
        out[~np.isfinite(x)] = np.nan
        return out
    child_z = np.column_stack([
        weighted_midcdf(qraw[:, j], qraw[reference, j], reference_weights[reference])
        for j in range(4)
    ])
    child_q = np.empty((len(high_idx), 4), float)
    for dom in DOMAINS:
        rows = np.flatnonzero(domain[high_idx] == dom)
        ref_rows = reference & (domain == dom)
        for j in range(4):
            child_q[rows, j] = midcdf(child_z[high_idx[rows], j], child_z[ref_rows, j])

    main_sets: list[set[str]] = []
    max_source_error = 0.0
    for pos, i in enumerate(high_idx):
        names = parsed(resolved.at[i, "main_conflict_indicators"], f"main indicators {ids[i]}")
        contributions = parsed(resolved.at[i, "main_conflict_contributions"], f"main contributions {ids[i]}")
        directions = parsed(resolved.at[i, "main_conflict_directions"], f"main directions {ids[i]}")
        percentiles = parsed(resolved.at[i, "main_conflict_domain_percentiles"], f"main percentiles {ids[i]}")
        if not isinstance(names, list) or not names or len(names) != len(set(names)) or not set(names) <= set(QUALITY):
            fail(f"{ids[i]}: invalid 22-dimensional main conflict set")
        if len({len(names), len(contributions), len(directions), len(percentiles)}) != 1:
            fail(f"{ids[i]}: main conflict arrays have different lengths")
        js = [INDEX[name] for name in names]
        max_source_error = max(max_source_error,
                               close(contributions, high_r[pos, js], f"{ids[i]} r"),
                               close(directions, high_s[pos, js], f"{ids[i]} s"),
                               close(percentiles, high_q[pos, js], f"{ids[i]} q"))
        listed = np.asarray(contributions, float)
        if np.any(np.diff(listed) > ATOL) or listed.sum() < 0.8 - ATOL or listed[:-1].sum() >= 0.8 + ATOL:
            fail(f"{ids[i]}: main set is not the minimal descending set reaching 80%")
        excluded = set(QUALITY) - set(names)
        if excluded and max(high_r[pos, INDEX[name]] for name in excluded) > listed[-1] + ATOL:
            fail(f"{ids[i]}: a larger conflict contribution was omitted")
        main_sets.append(set(names))
    for i in np.flatnonzero(~actual_high):
        if parsed(resolved.at[i, "main_conflict_indicators"], f"main indicators {ids[i]}"):
            fail(f"{ids[i]}: non-conflict row contains a main conflict set")

    # Optional long source export provides another independent consistency check.
    source_path = root / "intermediate/quality_conflict_sources.parquet"
    source_rows = 0
    if source_path.exists():
        sources = pd.read_parquet(source_path)
        require(sources, {"sample_id", "domain", "indicator", "z", "weight", "r", "s", "q", "in_main_set"},
                "conflict source table")
        source_rows = len(sources)
        doc_pos = ids.get_indexer(sources.sample_id.astype(str))
        field_pos = pd.Index(QUALITY).get_indexer(sources.indicator.astype(str))
        if (doc_pos < 0).any() or (field_pos < 0).any():
            fail("Source table contains an unknown document or non-parent indicator")
        if sources.duplicated(["sample_id", "indicator"]).any():
            fail("Source table has repeated document/indicator pairs")
        if not np.all(actual_high[doc_pos]):
            fail("Source table contains non-high-conflict documents")
        expected_source_rows = sum(len(main) for main in main_sets)
        if len(sources) != expected_source_rows:
            fail("Source table must contain each high-conflict document's main indicators exactly once")
        high_pos = np.searchsorted(high_idx, doc_pos)
        close(sources.z, z[doc_pos, field_pos], "long source z")
        close(sources.weight, weights[field_pos], "long source frozen weight")
        close(sources.r, high_r[high_pos, field_pos], "long source r")
        close(sources.s, high_s[high_pos, field_pos], "long source s")
        close(sources.q, high_q[high_pos, field_pos], "long source q")
        membership = np.array([
            QUALITY[j] in main_sets[p] for p, j in zip(high_pos, field_pos)
        ], bool)
        if not np.all(membership) or not np.all(sources.in_main_set.to_numpy(bool)):
            fail("Long source table must contain only the main conflict indicators")

    def z_for(name: str):
        if name in INDEX:
            return z[:, INDEX[name]]
        return child_z[:, int(name[8])]

    # Domain+length A1 P99 for the four fixed scorer pairs; empty A1 strata
    # have no C trigger (notably the extra A2 arxiv length stratum).
    pair_delta = [np.abs(z_for(a) - z_for(b)) for a, b in PAIRS]
    pair_threshold = np.full((len(scored), len(PAIRS)), np.nan)
    for dom in DOMAINS:
        for length in np.unique(length_bin[domain == dom]):
            rows = (domain == dom) & (length_bin == length)
            ref_rows = rows & reference
            if not np.any(ref_rows):
                continue
            for p in range(len(PAIRS)):
                valid = pair_delta[p][ref_rows]
                valid = valid[np.isfinite(valid)]
                if len(valid):
                    pair_threshold[rows, p] = np.quantile(valid, 0.99)

    # Scorer deviations from the corresponding leave-one-out median.
    scorer_e = {}
    scorer_threshold = {}
    scorers = set(item for pair in PAIRS for item in pair)
    for scorer in scorers:
        members = GROUPS[GROUP_FOR[scorer]]
        others = [z_for(name) for name in members if name != scorer]
        scorer_e[scorer] = np.abs(z_for(scorer) - np.median(np.column_stack(others), axis=1))
        threshold = np.full(len(scored), np.nan)
        for dom in DOMAINS:
            for length in np.unique(length_bin[domain == dom]):
                rows = (domain == dom) & (length_bin == length)
                ref_rows = rows & reference
                valid = scorer_e[scorer][ref_rows]
                valid = valid[np.isfinite(valid)]
                if len(valid):
                    threshold[rows] = np.quantile(valid, 0.99)
        scorer_threshold[scorer] = threshold

    expected_label = np.full(len(scored), "none", dtype="<U4")
    expected_star = scored.Q.to_numpy(float).copy()
    for pos, i in enumerate(high_idx):
        own_A = A[i]
        main = main_sets[pos]
        def eligible(name: str, high: bool) -> bool:
            if ("qurater" if name in CHILDREN else name) not in main:
                return False
            zz = z_for(name)[i]
            qq = (child_q[pos, int(name[8])] if name in CHILDREN
                  else high_q[pos, INDEX[name]])
            return bool(zz > own_A and qq > 0.90) if high else bool(zz < own_A and qq < 0.10)

        value_triggers = {name for name in VALUE if eligible(name, True)}
        hard_triggers = {name for name in DEFECT if eligible(name, False)}
        professional_triggers = {name for name in PROFESSIONAL if eligible(name, True)}
        readability_triggers = {name for name in READABLE if eligible(name, False)}
        if value_triggers and hard_triggers:
            expected_label[i] = "A"
            def gate(name):
                if name not in hard_triggers:
                    return 1.0
                q = high_q[pos, INDEX[name]]
                return 1 - 0.2 * max(0.0, (0.10 - q) / 0.10)
            ad_gate = gate("ad_en")
            cleanliness_gate = gate("modernbert_cleanliness")
            repeat_gate = min(gate("rps_doc_frac_chars_top_2gram"),
                              gate("rps_doc_frac_chars_top_3gram"))
            expected_star[i] = scored.Q.iat[i] * ad_gate * cleanliness_gate * repeat_gate
            if set(parsed(resolved.at[i, "A_high_value_triggers"], f"A value {ids[i]}")) != value_triggers:
                fail(f"{ids[i]}: A value triggers differ")
            if set(parsed(resolved.at[i, "A_hard_defect_triggers"], f"A defect {ids[i]}")) != hard_triggers:
                fail(f"{ids[i]}: A defect triggers differ")
            close([resolved.at[i, "A_ad_gate"], resolved.at[i, "A_cleanliness_gate"],
                   resolved.at[i, "A_repetition_gate"]],
                  [ad_gate, cleanliness_gate, repeat_gate], f"{ids[i]} A gates")
            continue
        if domain[i] in B_DOMAINS and professional_triggers and readability_triggers:
            expected_label[i] = "B"
            if resolved.at[i, "B_source_domain"] != domain[i]:
                fail(f"{ids[i]}: B domain trigger differs")
            if set(parsed(resolved.at[i, "B_high_professional_triggers"], f"B high {ids[i]}")) != professional_triggers:
                fail(f"{ids[i]}: B high triggers differ")
            if set(parsed(resolved.at[i, "B_low_readability_triggers"], f"B low {ids[i]}")) != readability_triggers:
                fail(f"{ids[i]}: B low triggers differ")
            continue
        triggered = [p for p, (a, b) in enumerate(PAIRS)
                     if np.isfinite(pair_threshold[i, p])
                     and pair_delta[p][i] > pair_threshold[i, p]
                     and (("qurater" if a in CHILDREN else a) in main
                          or ("qurater" if b in CHILDREN else b) in main)]
        if triggered:
            expected_label[i] = "C"
            ratios = [pair_delta[p][i] / pair_threshold[i, p] if pair_threshold[i, p] > 0 else np.inf
                      for p in triggered]
            primary = triggered[int(np.argmax(ratios))]
            pair_name = "~".join(PAIRS[primary])
            if resolved.at[i, "C_trigger_pair"] != pair_name:
                fail(f"{ids[i]}: C primary pair differs")
            close([resolved.at[i, "C_pair_difference"], resolved.at[i, "C_pair_threshold"]],
                  [pair_delta[primary][i], pair_threshold[i, primary]], f"{ids[i]} C primary pair values")
            rho = {name: 1.0 for name in QUALITY}
            scorer_rho = {name: 1.0 for name in scorers}
            suspects = set()
            for p in triggered:
                a, b = PAIRS[p]
                Ea = scorer_e[a][i] / (scorer_threshold[a][i] + EPS)
                Eb = scorer_e[b][i] / (scorer_threshold[b][i] + EPS)
                abnormal = [name for name, E in ((a, Ea), (b, Eb)) if E > 1]
                if not abnormal:
                    affected = (a, b)
                    factors = (0.75, 0.75)
                else:
                    affected = abnormal
                    factors = [1 / (1 + max(0.0, (Ea if name == a else Eb) - 1))
                               for name in abnormal]
                for name, factor in zip(affected, factors):
                    parent = "qurater" if name in CHILDREN else name
                    rho[parent] = min(rho[parent], factor)
                    scorer_rho[name] = min(scorer_rho[name], factor)
                    suspects.add(name)
            adjusted = weights * np.array([rho[name] for name in QUALITY])
            adjusted /= adjusted.sum()
            expected_star[i] = geometric(z[i], adjusted)
            if set(parsed(resolved.at[i, "C_suspected_scorer"], f"C scorer {ids[i]}")) != suspects:
                fail(f"{ids[i]}: C suspected scorers differ")
            saved_rho = parsed(resolved.at[i, "C_scorer_reliability"], f"C reliability {ids[i]}")
            if not isinstance(saved_rho, dict):
                fail(f"{ids[i]}: C reliability must be a JSON object")
            for name, factor in saved_rho.items():
                if name not in rho:
                    fail(f"{ids[i]}: unknown C reliability indicator {name}")
                close(factor, rho[name], f"{ids[i]} C reliability {name}")
            for name, factor in rho.items():
                if factor < 1 and name not in saved_rho:
                    fail(f"{ids[i]}: omitted C reliability for {name}")
            if "C_child_scorer_reliability" in resolved:
                saved_child = parsed(resolved.at[i, "C_child_scorer_reliability"],
                                     f"C child reliability {ids[i]}")
                if not isinstance(saved_child, dict):
                    fail(f"{ids[i]}: C child reliability must be a JSON object")
                for name, factor in saved_child.items():
                    if name not in scorer_rho:
                        fail(f"{ids[i]}: unknown C child reliability scorer {name}")
                    close(factor, scorer_rho[name], f"{ids[i]} C child reliability {name}")
                for name, factor in scorer_rho.items():
                    if factor < 1 and name not in saved_child:
                        fail(f"{ids[i]}: omitted C child reliability for {name}")
            continue
        expected_label[i] = "D"
        adjusted = weights.copy()
        for name in main:
            j = INDEX[name]
            adjusted[j] /= 1 + high_r[pos, j]
        adjusted /= adjusted.sum()
        expected_star[i] = geometric(z[i], adjusted)
        downweighted = parsed(resolved.at[i, "D_downweighted_indicators"], f"D indicators {ids[i]}")
        old_weights = parsed(resolved.at[i, "D_original_weights"], f"D old weights {ids[i]}")
        new_weights = parsed(resolved.at[i, "D_adjusted_weights"], f"D new weights {ids[i]}")
        if len({len(downweighted), len(old_weights), len(new_weights)}) != 1 or set(downweighted) != main:
            fail(f"{ids[i]}: D weight arrays do not match the main set")
        close(old_weights, [weights[INDEX[name]] for name in downweighted], f"{ids[i]} D frozen weights")
        close(new_weights, [adjusted[INDEX[name]] for name in downweighted], f"{ids[i]} D adjusted weights")

    if not np.array_equal(label, expected_label):
        mismatches = np.flatnonzero(label != expected_label)
        i = int(mismatches[0])
        fail(f"{ids[i]}: class {label[i]} != independently derived {expected_label[i]}")
    max_qstar_error = close(qstar, expected_star, "A/B/C/D Q_star and one-pass resolution")
    if np.any(qstar[label == "A"] > scored.Q.to_numpy(float)[label == "A"] + ATOL):
        fail("A non-compensatory gate increased Q")
    close(qstar[label == "B"], scored.Q.to_numpy(float)[label == "B"], "B Q_star=Q")

    # Reconcile every domain summary against all unique resolved documents.
    require(domains_table, {"domain", "n_documents", "Q_mean", "Q_star_mean",
                            "Q_to_Qstar_mean_change", "conflict_rate", "A_rate", "B_rate", "C_rate", "D_rate"},
            "domain summary")
    if len(domains_table) != len(DOMAINS) or set(domains_table.domain) != set(DOMAINS):
        fail("Domain summary must contain the seven domains exactly once")
    for row in domains_table.itertuples(index=False):
        mask = domain == row.domain
        n = int(mask.sum())
        if int(row.n_documents) != n:
            fail(f"{row.domain}: domain count differs")
        close([row.Q_mean, row.Q_star_mean, row.Q_to_Qstar_mean_change, row.conflict_rate,
               row.A_rate, row.B_rate, row.C_rate, row.D_rate],
              [scored.Q.to_numpy(float)[mask].mean(), qstar[mask].mean(),
               (qstar[mask] - scored.Q.to_numpy(float)[mask]).mean(), actual_high[mask].mean(),
               *((label[mask] == cls).mean() for cls in "ABCD")],
              f"{row.domain} summary", atol=1e-8)

    # Class table schemas can include display-only columns, but their counts,
    # shares and score changes must be reconcilable with the sample-level file.
    class_col = "conflict_class" if "conflict_class" in classes_table else "class"
    count_col = "n_documents" if "n_documents" in classes_table else "n"
    require(classes_table, {class_col, count_col}, "class summary")
    if classes_table[class_col].duplicated().any() or set(classes_table[class_col]) != {"none", "A", "B", "C", "D"}:
        fail("Class summary must contain none and A/B/C/D exactly once")
    for row in classes_table.to_dict("records"):
        cls = row[class_col]
        mask = label == cls
        if int(row[count_col]) != int(mask.sum()):
            fail(f"Class {cls}: count differs")
        if "share_all" in row:
            close(row["share_all"], mask.mean(), f"Class {cls} all-document share", atol=1e-8)
        if "share_high_conflict" in row:
            expected_share = mask.sum() / len(high_idx) if cls != "none" else 0.0
            close(row["share_high_conflict"], expected_share,
                  f"Class {cls} high-conflict share", atol=1e-8)
        if "Q_mean" in row and mask.any():
            close(row["Q_mean"], scored.Q.to_numpy(float)[mask].mean(),
                  f"Class {cls} Q mean", atol=1e-8)
        if "Q_star_mean" in row and mask.any():
            close(row["Q_star_mean"], qstar[mask].mean(),
                  f"Class {cls} Q_star mean", atol=1e-8)
        if "mean_change" in row and mask.any():
            close(row["mean_change"],
                  (qstar[mask] - scored.Q.to_numpy(float)[mask]).mean(),
                  f"Class {cls} mean change", atol=1e-8)

    result = {
        "status": "passed", "documents": len(scored), "A1_documents": int(reference.sum()),
        "high_conflict": len(high_idx), "class_counts": {cls: int(np.sum(label == cls)) for cls in "ABCD"},
        "J_A1_domain_p95": p95, "max_abs_J_error": max_j_error,
        "max_abs_main_source_error": max_source_error, "max_abs_Q_star_error": max_qstar_error,
        "long_source_rows_checked": source_rows,
        "Q_star_range": [float(np.min(qstar)), float(np.max(qstar))],
        "C_increase_count": int(np.sum((label == "C") & (qstar > scored.Q.to_numpy(float) + ATOL))),
        "D_increase_count": int(np.sum((label == "D") & (qstar > scored.Q.to_numpy(float) + ATOL))),
        "C_D_upper_clamp_applied": False,
    }
    path = root / "audit/quality_conflict_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/reproduction")
    args = parser.parse_args()
    rt.configure(output_dir=args.output_dir)
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
