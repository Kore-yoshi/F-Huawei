"""Frozen Q1/Q2 named bridge; no original A/B data or fitting."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .common import Q1,Q2


@dataclass(frozen=True)
class Parameters:
    E:float; A:float; B:float; alpha:float; beta:float; quality_kappa:float


@dataclass(frozen=True)
class Scenario:
    xi:float=1.0
    transport_lambda:float=1.0
    mapping:str="neutral"
    cost_name:str="exp"
    Lctx:int=2048
    eta:float=.0002
    cost_multiplier:float=1.0
    matched_increment:bool=False

    @property
    def key(self):
        return f"{self.cost_name}|L{self.Lctx}|eta{self.eta:g}|rho{self.cost_multiplier:g}|xi{self.xi:g}|lambda{self.transport_lambda:g}|{self.mapping}|match{int(self.matched_increment)}"


MAIN=Scenario()


class Bridge:
    def __init__(self,params:Parameters|None=None,beta=None,a=None,gamma=None,ref_means=None):
        q2=json.loads((Q2/"models/q3_named_interface.json").read_text(encoding="utf8"))
        q1=json.loads((Q1/"models/q2_named_interface.json").read_text(encoding="utf8"))
        self.names=list(q1["input_domains"]);self.targets=list(q1["targets"])
        self.pref=np.asarray(q1["pref"],float);self.tau=float(q1["tau"])
        self.params=params or Parameters(**q2["parameters"])
        b0=np.asarray(q1["beta"],float) if beta is None else np.asarray(beta,float)
        a0=np.asarray(q1["a"],float) if a is None else np.asarray(a,float)
        g0=np.asarray(q1["gamma"],float) if gamma is None else np.asarray(gamma,float)
        assert b0.shape==(17,13) and a0.shape==(17,13) and g0.shape==(17,17,13)
        self.beta=b0.mean(axis=1);self.a=a0.mean(axis=1);self.gamma=np.triu(g0.mean(axis=2),1)
        self.gsym=self.gamma+self.gamma.T
        self.paired=pd.read_parquet(Q1/"intermediate/paired_train_1m.parquet")
        self.P=self.paired[["p_"+x for x in self.names]].to_numpy(float)
        assert self.P.shape==(512,17) and np.allclose(self.P.sum(axis=1),1,atol=1e-8) and np.all(self.P>=0)
        self.recipe_index=self.paired["index"].to_numpy(int)
        mapping=pd.read_csv(Q1/"tables/mapping_assumptions.csv")
        assert mapping.mixture_domain.is_unique and set(mapping.mixture_domain)==set(self.names)
        self.mapping=mapping.set_index("mixture_domain").reindex(self.names)
        assert self.mapping.index.tolist()==self.names
        quality=pd.read_csv(Q1/"tables/quality_domains.csv")
        self.quality=quality[quality.stratum.eq("joint_unique")].set_index("domain")
        assert len(self.quality)==7
        self.ref_means=ref_means
        self.fref=self.F(self.pref)
        self.F_train=np.array([self.F(p) for p in self.P])

    def recipe(self,p):
        if isinstance(p,(dict,pd.Series)):
            keys = set(p.index) if isinstance(p,pd.Series) else set(p)
            if keys!=set(self.names) or len(p)!=len(self.names):raise ValueError("17 unique named domains required")
            p=np.array([p[n] for n in self.names],float)
        p=np.asarray(p,float)
        if p.shape!=(17,) or not np.isfinite(p).all() or (p<-1e-12).any() or abs(p.sum()-1)>1e-8:
            raise ValueError("p must be 17 nonnegative closed shares")
        return p

    def F(self,p):
        p=self.recipe(p)
        y=float(p@self.beta+np.log1p(p/self.tau)@self.a+p@self.gamma@p)
        if not np.isfinite(y) or y<=0:raise ValueError("F_A_nonpositive")
        return y

    def F_grad(self,p):
        p=self.recipe(p)
        return self.beta+self.a/(self.tau+p)+self.gsym@p

    def qvector(self,name):
        m=self.mapping
        q=m.Q_point_assumed.to_numpy(float).copy();known=np.isfinite(q)
        if self.ref_means is not None:
            for i,dom in enumerate(m.quality_domain):
                if known[i]:q[i]=float(self.ref_means[dom])
        vals=self.quality.Q_mean.to_numpy(float) if self.ref_means is None else np.array(list(self.ref_means.values()),float)
        neutral=float(vals.mean())
        if name=="neutral":q[~known]=neutral
        elif name=="unknown_zero":q[~known]=0
        elif name=="unknown_one":q[~known]=1
        elif name=="unknown_domain_min":q[~known]=float(vals.min())
        elif name=="unknown_domain_max":q[~known]=float(vals.max())
        elif name.startswith("bias_"):
            q[~known]=neutral
            b={"bias_direct_minus_05":(-.05,0),"bias_direct_plus_05":(.05,0),
               "bias_near_minus_05":(0,-.05),"bias_near_plus_05":(0,.05),
               "bias_near_minus_10":(0,-.10),"bias_near_plus_10":(0,.10)}.get(name)
            if b is None:raise ValueError("unknown mapping scenario")
            q[m.mapping_type.eq("direct").to_numpy()]+=b[0]
            q[m.mapping_type.eq("near_direct").to_numpy()]+=b[1]
        else:raise ValueError("unknown mapping scenario")
        if (q<0).any() or (q>1).any():raise ValueError("quality scenario outside [0,1]")
        return q

    def q0(self,p,mapping):return float(self.recipe(p)@self.qvector(mapping))

    def H(self,q,xi):return 1+self.params.quality_kappa*(1-q**xi)

    def predict_joint(self,N,D,Q,p,scenario):
        p=self.recipe(p);q0=self.q0(p,scenario.mapping)
        if N<=0 or D<=0 or not q0-1e-12<=Q<=1:raise ValueError("joint decision domain violation")
        U=self.params.A*(N/1e9)**(-self.params.alpha)
        M=(self.F(p)/self.fref)**scenario.transport_lambda
        V=self.params.B*(D/1e11)**(-self.params.beta)*M
        return self.params.E+self.H(Q,scenario.xi)/self.H(q0,scenario.xi)*(U+V)
