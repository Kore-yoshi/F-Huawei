"""在数值阶段结束时加注 B1/B6 范围；报告阶段不再改写数值表。"""
import numpy as np
import pandas as pd
from .common import OUT

def annotate_support(files=None):
    """Mark original-unit support for every Q3 optimum and control table."""
    files=files if files is not None else ["sensitivity_allocations.csv","parameter_bootstrap_optima.csv",
           "reference_resample_optima.csv","bounded_support_control.csv","fixed_pref_baseline.csv",
           "no_quality_baseline.csv","finite_recipe_library_control.csv","finite_recipe_library_all.csv"]
    for filename in files:
        path=OUT/"tables"/filename
        if not path.is_file():continue
        x=pd.read_csv(path)
        if not {"N","D"}<=set(x):continue
        n=pd.to_numeric(x.N,errors="coerce")/1e9;d=pd.to_numeric(x.D,errors="coerce")/1e9
        x["N_above_B1_max_factor"]=np.maximum(1,n/11.965825)
        x["D_above_B1_max_factor"]=np.maximum(1,d/299.893)
        x["N_above_B6_max_factor"]=np.maximum(1,n/11.97)
        x["D_above_B6_max_factor"]=np.maximum(1,d/600)
        x["inside_B1_rectangle"]=(n>=.070542)&(n<=11.965825)&(d>=.134)&(d<=299.893)
        x["inside_B6_rectangle"]=(n>=.07)&(n<=11.97)&(d>=10)&(d<=600)
        x["joint_observational_validation"]=False
        x.to_csv(path,index=False)

