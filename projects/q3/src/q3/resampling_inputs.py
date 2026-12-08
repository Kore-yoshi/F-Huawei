"""读取并按编号对齐上游已经保存的抽样；不重训 Q1/Q2。"""
import numpy as np
import pandas as pd
from .bridge import Parameters
from .common import Q1,Q2

def _matched_draws():
    q2csv=pd.read_csv(Q2/"tables/bootstrap_replicates.csv")
    if q2csv.replicate.duplicated().any() or set(q2csv.replicate)!=set(range(300)):
        raise ValueError("Q2 bootstrap replicate keys are not exactly 0..299")
    q2=np.load(Q2/"models/bootstrap_parameters.npz")
    q1=np.load(Q1/"models/fixed_hyperparameter_model_bootstrap300.npz")
    if q1["beta"].shape!=(300,17,13) or q1["a"].shape!=(300,17,13) or q1["gamma"].shape!=(300,17,17,13):
        raise ValueError("Q1 coefficient bootstrap shape mismatch")
    if set(q2["replicate"].tolist())!=set(range(300)):
        raise ValueError("Q2 NPZ replicate keys mismatch")
    q2idx={int(r):i for i,r in enumerate(q2["replicate"])}
    q2csv=q2csv.set_index("replicate")
    for replicate in range(300):
        j=q2idx[replicate]
        v=q2["baseline_parameters"][j]
        k=float(q2["quality_kappa"][j])
        row=q2csv.loc[replicate]
        expected=np.array([row.E,row.A,row.B,row.alpha,row.beta],float)
        if not np.allclose(v,expected,atol=1e-12,rtol=1e-10) or not np.isclose(k,row.quality_kappa):
            raise ValueError(f"Q2 CSV/NPZ mismatch at replicate {replicate}")
        yield replicate,Parameters(*map(float,v),k),q1["beta"][replicate],q1["a"][replicate],q1["gamma"][replicate],float(q2["F_ref"][j])


def _reference_draws():
    df=pd.read_csv(Q1/"tables/quality_reference_refit_resample20.csv")
    if df.replicate.duplicated().any() or set(df.replicate)!=set(range(1,21)):
        raise ValueError("Q1 full-reference replicate keys are not exactly 1..20")
    for _,row in df.iterrows():
        means={x:float(row[f"Q_mean_{x}"]) for x in ["arxiv","book","c4","commoncrawl","github","stackexchange","wikipedia"]}
        yield int(row.replicate),means

