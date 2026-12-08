"""B1 N/D support rectangle control with allowed unused budget."""
from __future__ import annotations

import math
import numpy as np

from .bridge import Bridge,Scenario
from .reduced import Eval,ReducedProblem


class BoundedProblem(ReducedProblem):
    def __init__(self,bridge:Bridge,scenario:Scenario,C:float):
        super().__init__(bridge,scenario,C)
        self.Nmin=.070542e9;self.Nmax=11.965825e9
        self.Dmin=.134e9;self.Dmax=299.893e9
        self.has_budget_equality=False

    def evaluate(self,p,s):
        b=self.bridge;par=self.params;sc=self.scenario;p=b.recipe(p)
        if not np.isfinite(s) or s<-1e-12 or s>1+1e-12:raise ValueError("s outside [0,1]")
        s=float(np.clip(s,0,1));q0=float(p@self.qv)
        if q0==0 and sc.xi<1:raise ValueError("nondifferentiable Q0=0, xi<1")
        if q0==1:s=0
        Q=q0+(1-q0)*s
        G=self.cost.increment(Q,q0);F=b.F(p);M=(F/b.fref)**sc.transport_lambda
        a=self.a_ctx;C=self.C
        Nfeas=min(self.Nmax,(C/self.Dmin-G)/a)
        if Nfeas<self.Nmin-1e-6:raise ValueError("bounded rectangle infeasible at Q,p")
        Nbreak=(C/self.Dmax-G)/a
        candidates=[]
        if Nbreak>=self.Nmin:
            Ncap=min(Nbreak,Nfeas)
            if Ncap>=self.Nmin:
                candidates.append((Ncap,self.Dmax,"Dmax_Nbreak" if Ncap<self.Nmax-1e-5 else "Nmax_Dmax"))
        lower=max(self.Nmin,Nbreak)
        if lower<=Nfeas:
            Nroot,_,_,_,_,root_resid,_=self._inner(G,M)
            Nact=float(np.clip(Nroot,lower,Nfeas))
            Dact=C/(a*Nact+G)
            if self.Dmin-1e-4<=Dact<=self.Dmax+1e-4:
                mode="active_inner" if abs(Nact-Nroot)<1e-4 else ("Dmin_Nfeas" if abs(Nact-Nfeas)<1e-4 and Nfeas<self.Nmax-1e-4 else "N_bound_active")
                candidates.append((Nact,Dact,mode))
        if not candidates:raise ValueError("no bounded N,D candidate")
        def terms(N,D):
            U=par.A*(N/1e9)**(-par.alpha)
            V=par.B*(D/1e11)**(-par.beta)*M
            return U,V
        N,D,mode=min(candidates,key=lambda z:sum(terms(z[0],z[1])))
        U,V=terms(N,D);K=a*N+G
        Hq=b.H(Q,sc.xi);H0=b.H(q0,sc.xi);R=Hq/H0
        red=R*(U+V);Loss=par.E+red
        bQ=par.quality_kappa*sc.xi*Q**(sc.xi-1)/Hq if Q>0 else (par.quality_kappa/Hq if sc.xi==1 else 0.)
        b0=par.quality_kappa*sc.xi*q0**(sc.xi-1)/H0 if q0>0 else (par.quality_kappa/H0 if sc.xi==1 else 0.)
        gpQ=self.cost.gp(Q);gp0=self.cost.gp(q0);frac=V/(U+V)
        gF=b.F_grad(p)/F
        if mode in ["active_inner","N_bound_active"]:
            gs=(1-q0)*(-bQ+par.beta*frac*gpQ/K)
            gp=(b0-(1-s)*bQ)*self.qv+frac*(sc.transport_lambda*gF+par.beta/K*(gpQ*(1-s)-gp0)*self.qv)
        elif mode in ["Dmax_Nbreak","Dmin_Nfeas"]:
            factor=par.alpha*U/(N*(U+V)*a)
            gs=(1-q0)*(-bQ+factor*gpQ)
            gp=(b0-(1-s)*bQ)*self.qv+frac*sc.transport_lambda*gF+factor*(gpQ*(1-s)-gp0)*self.qv
        else:
            gs=-(1-q0)*bQ
            gp=(b0-(1-s)*bQ)*self.qv+frac*sc.transport_lambda*gF
        ct=6*N*D;ca=sc.eta*sc.Lctx*N*D;cq=D*G
        spent=ct+ca+cq
        if spent>C*(1+1e-9):raise RuntimeError("bounded budget overspent")
        result=Eval(math.log(red),gp,float(gs),N,D,Q,q0,s,Loss,U,V,M,F,K,G,0.,0.,
                    ct,ca,cq,ct/C,ca/C,cq/C,0. if spent<C*(1-1e-9) else R*par.beta*V/C)
        result.bounded_mode=mode
        result.unused_budget=max(0.,C-spent)
        return result
