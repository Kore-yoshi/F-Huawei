"""Budget-eliminated objective, unique Brent N root and exact envelope gradient."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .bridge import Bridge,Scenario
from .costs import Cost,context_coefficient,matched_multiplier


@dataclass
class Eval:
    log_reducible:float
    grad_p:np.ndarray
    grad_s:float
    N:float;D:float;Q:float;Q0:float;s:float
    Loss:float;U:float;V:float;M:float;F_A:float;K:float;G:float
    root_residual:float;root_bracket_expansions:int
    train_cost:float;attention_cost:float;quality_cost:float
    train_share:float;attention_share:float;quality_share:float
    shadow_price:float


class ReducedProblem:
    def __init__(self,bridge:Bridge,scenario:Scenario,C:float):
        if C<=0:raise ValueError("budget must be positive")
        self.bridge=bridge;self.scenario=scenario;self.C=float(C)
        self.params=bridge.params
        self.qv=bridge.qvector(scenario.mapping)
        self.a_ctx=context_coefficient(scenario.Lctx,scenario.eta)
        qref=bridge.q0(bridge.pref,"neutral")
        multiplier=scenario.cost_multiplier*(matched_multiplier(scenario.cost_name,qref) if scenario.matched_increment else 1)
        self.cost=Cost(scenario.cost_name,multiplier)
        self.root_calls=0
        self.has_budget_equality=True

    def _inner(self,G,M):
        p=self.params; a=self.a_ctx; C=self.C;costG=G
        log_n0=(math.log(p.alpha*p.A/(p.beta*p.B*M))+p.beta*math.log(C/(1e20*a)))/(p.alpha+p.beta)
        def compute(x):
            n=math.exp(x);N=1e9*n;K=a*N+costG;D=C/K
            U=p.A*math.exp(-p.alpha*x)
            V=p.B*(D/1e11)**(-p.beta)*M
            h=math.log(p.alpha*U)-math.log(p.beta*V)-math.log(a*N/K)
            return h,N,D,U,V,K
        lo=log_n0-1;hi=log_n0+1
        hlo=compute(lo)[0];hhi=compute(hi)[0]
        expansions=0
        while not (hlo>0 and hhi<0):
            expansions+=1
            if expansions>60:raise RuntimeError("inner root bracketing failed")
            if hlo<=0:lo-=1.5**min(expansions,12);hlo=compute(lo)[0]
            if hhi>=0:hi+=1.5**min(expansions,12);hhi=compute(hi)[0]
        root=brentq(lambda x:compute(x)[0],lo,hi,xtol=1e-12,rtol=1e-14,maxiter=100)
        residual,N,D,U,V,K=compute(root)
        self.root_calls+=1
        return N,D,U,V,K,abs(residual),expansions

    def evaluate(self,p,s):
        b=self.bridge;par=self.params;sc=self.scenario
        p=b.recipe(p)
        if not np.isfinite(s) or s<-1e-12 or s>1+1e-12:raise ValueError("s outside [0,1]")
        s=float(min(1,max(0,s)))
        q0=float(p@self.qv)
        if q0<-1e-12 or q0>1+1e-12:raise ValueError("Q0 outside [0,1]")
        q0=float(min(1,max(0,q0)))
        if q0==0 and sc.xi<1:raise ValueError("nondifferentiable Q0=0, xi<1; no epsilon")
        if q0==1:s=0.0
        Q=q0+(1-q0)*s
        G=self.cost.increment(Q,q0)
        F=b.F(p);M=math.exp(sc.transport_lambda*math.log(F/b.fref))
        N,D,U,V,K,root_resid,expansions=self._inner(G,M)
        Hq=b.H(Q,sc.xi);H0=b.H(q0,sc.xi)
        R=Hq/H0
        reduced=R*(U+V)
        Loss=par.E+reduced
        if not (np.isfinite(Loss) and Loss>par.E):raise ValueError("invalid Loss")
        bQ=par.quality_kappa*sc.xi*Q**(sc.xi-1)/Hq if Q>0 else (par.quality_kappa/Hq if sc.xi==1 else 0.0)
        b0=par.quality_kappa*sc.xi*q0**(sc.xi-1)/H0 if q0>0 else (par.quality_kappa/H0 if sc.xi==1 else 0.0)
        gpQ=self.cost.gp(Q);gp0=self.cost.gp(q0)
        frac=V/(U+V)
        grad_s=(1-q0)*(-bQ+par.beta*frac*gpQ/K) if q0<1 else 0.0
        grad_p=(b0-(1-s)*bQ)*self.qv +frac*(sc.transport_lambda*b.F_grad(p)/F+par.beta/K*(gpQ*(1-s)-gp0)*self.qv)
        ctrain=6*N*D;cattn=sc.eta*sc.Lctx*N*D;cqual=D*G
        total=ctrain+cattn+cqual
        if abs(total-self.C)/self.C>1e-9:raise RuntimeError("budget equality violated")
        return Eval(log_reducible=math.log(reduced),grad_p=grad_p,grad_s=float(grad_s),
                    N=N,D=D,Q=Q,Q0=q0,s=s,Loss=Loss,U=U,V=V,M=M,F_A=F,K=K,G=G,
                    root_residual=root_resid,root_bracket_expansions=expansions,
                    train_cost=ctrain,attention_cost=cattn,quality_cost=cqual,
                    train_share=ctrain/total,attention_share=cattn/total,quality_share=cqual/total,
                    shadow_price=R*par.beta*V/self.C)

    def no_quality_closed_N(self,p):
        b=self.bridge;par=self.params;F=b.F(p);M=(F/b.fref)**self.scenario.transport_lambda
        log_n=(math.log(par.alpha*par.A/(par.beta*par.B*M))+par.beta*math.log(self.C/(1e20*self.a_ctx)))/(par.alpha+par.beta)
        return math.exp(log_n)*1e9

    def external_costs(self,N,D,Q,p):
        q0=float(self.bridge.recipe(p)@self.qv)
        if Q<q0-1e-12 or Q>1:raise ValueError("quality feasibility")
        G=self.cost.increment(Q,q0)
        return dict(Ctrain=6*N*D,Cattention=self.scenario.eta*self.scenario.Lctx*N*D,Cquality=D*G,
                    Ctotal=D*(self.a_ctx*N+G))
