"""The three problem-stated quality costs in FLOPs per token."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Cost:
    name:str
    multiplier:float=1.0

    def g(self,q):
        if self.name=="exp":v=1e7*math.exp(6*q)
        elif self.name=="power":v=5e9*q**4
        elif self.name=="log":v=2e9*math.log1p(10*q)
        else:raise ValueError(self.name)
        return self.multiplier*v

    def gp(self,q):
        if self.name=="exp":v=6e7*math.exp(6*q)
        elif self.name=="power":v=20e9*q**3
        elif self.name=="log":v=20e9/(1+10*q)
        else:raise ValueError(self.name)
        return self.multiplier*v

    def gpp(self,q):
        if self.name=="exp":v=36e7*math.exp(6*q)
        elif self.name=="power":v=60e9*q**2
        elif self.name=="log":v=-200e9/(1+10*q)**2
        else:raise ValueError(self.name)
        return self.multiplier*v

    def increment(self,q,q0):
        if q<q0-1e-12:raise ValueError("Q below Q0")
        dq=q-q0
        if dq==0:return 0.0
        if self.name=="exp":v=1e7*math.exp(6*q0)*math.expm1(6*dq)
        elif self.name=="power":v=5e9*dq*(q+q0)*(q*q+q0*q0)
        elif self.name=="log":v=2e9*math.log1p(10*dq/(1+10*q0))
        else:raise ValueError(self.name)
        return self.multiplier*v


def matched_multiplier(name,qref):
    target=Cost("exp").increment(1,qref)
    return target/Cost(name).increment(1,qref)


def context_coefficient(Lctx,eta):return 6+eta*Lctx
