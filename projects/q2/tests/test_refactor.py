"""合成夹具仅用于数学/工程测试，不作为比赛数据或真实实验结果。"""
from __future__ import annotations
import copy,json,sys,unittest,tempfile,subprocess,hashlib,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from q2.baseline_model import Baseline
from q2.bridge_model import Q1Bridge
from q2.joint_model import JointModel,MAIN_SCENARIO
from q2.hull import changed,hull_membership
from q2.baseline_fit import baseline_array,baseline_jac
from q2.quality_fit import fit_quality,quality_predict
from q2 import runtime as rt


def bridge_fixture():
    b=Q1Bridge.__new__(Q1Bridge)
    b.names=[f'd{i}' for i in range(17)];b.targets=[f't{i}' for i in range(13)]
    b.pref=np.full(17,1/17);b.tau=.003
    b.beta=np.linspace(2,3,17);b.a=np.linspace(.001,.006,17)
    b.gamma=np.full((17,17),.01);np.fill_diagonal(b.gamma,0)
    b.beta_full=np.repeat(b.beta[:,None],13,axis=1);b.a_full=np.repeat(b.a[:,None],13,axis=1);b.gamma_full=np.repeat(b.gamma[:,:,None],13,axis=2)
    q=np.linspace(.25,.75,17)
    b.mapping=pd.DataFrame({'mixture_domain':b.names,'quality_domain':b.names,'mapping_type':['direct']*17,'Q_point_assumed':q}).set_index('mixture_domain')
    b.quality_domains=pd.DataFrame({'domain':b.names,'Q_mean':q});b.neutral=float(q.mean());b.fref=b.F(b.pref);b.train_p=np.eye(17)
    return b

class MathTests(unittest.TestCase):
    def setUp(self):
        self.base=Baseline(1.6,.35,.34,.34,.28);self.b=bridge_fixture();self.m=JointModel(self.base,.46,self.b);self.s=MAIN_SCENARIO;self.p=self.b.pref.copy()
    def test_01_units(self):self.assertAlmostEqual(self.base.predict_reference(1e9,1e11),2.29)
    def test_02_invalid_counts(self):
        for n,d in [(0,1),(1,0),(-1,1),(np.nan,1)]:
            with self.assertRaises(ValueError):self.base.terms(n,d)
    def test_03_native_anchor(self):self.assertAlmostEqual(self.m.predict_native_quality(1e9,1e11,1),self.base.predict_reference(1e9,1e11))
    def test_04_joint_anchor(self):self.assertAlmostEqual(self.m.predict_joint(1e9,1e11,self.b.q0(self.p),self.p,self.s),self.base.predict_reference(1e9,1e11))
    def test_05_zero_quality(self):
        m=JointModel(self.base,0,self.b)
        self.assertAlmostEqual(m.predict_joint(1e9,1e11,.9,self.p,self.s),self.base.predict_reference(1e9,1e11))
    def test_06_invalid_quality(self):
        for q in [-.1,1.01,np.nan]:
            with self.assertRaises(ValueError):self.m.predict_native_quality(1e9,1e11,q)
    def test_07_scenario_required(self):
        with self.assertRaises(ValueError):self.m.predict_joint(1e9,1e11,.6,self.p,None)
    def test_08_monotonicity(self):
        f=lambda n,d,q:float(self.m.predict_joint(n,d,q,self.p,self.s));v=f(1e9,1e11,.6)
        self.assertLess(f(2e9,1e11,.6),v);self.assertLess(f(1e9,2e11,.6),v);self.assertLess(f(1e9,1e11,.7),v)
    def test_09_recipe_named_order(self):
        p=dict(zip(self.b.names,self.p));self.assertAlmostEqual(self.b.F(p),self.b.F(dict(reversed(list(p.items())))))
    def test_10_recipe_series_fix(self):self.assertAlmostEqual(self.b.F(pd.Series(dict(zip(self.b.names,self.p)))),self.b.F(self.p))
    def test_11_bad_recipe(self):
        for p in [np.ones(17),np.ones(16)/16,{n:0 for n in self.b.names}]:
            with self.assertRaises(ValueError):self.b.recipe(p)
    def test_12_nonpositive_F(self):
        self.b.beta[:]=-100
        with self.assertRaises(ValueError):self.b.F(self.p)
    def test_13_quality_kappa_bounds(self):
        for k in [-1,11]:
            with self.assertRaises(ValueError):JointModel(self.base,k,self.b)
    def test_14_marginal_gradients(self):
        v=self.m.marginals(1e9,1e11,.6,self.p,self.s)
        for key,dim,h in [('dL_dN',0,1e5),('dL_dD',1,1e7),('dL_dQ',2,1e-6)]:
            a=[1e9,1e11,.6];b=a.copy();a[dim]+=h;b[dim]-=h
            f=lambda x:float(self.m.predict_joint(*x,self.p,self.s));fd=(f(a)-f(b))/(2*h)
            self.assertAlmostEqual(fd,v[key],delta=max(abs(fd)*1e-6,1e-12))
    def test_15_recipe_gradient_fixed_and_natural(self):
        h=1e-6;a=changed(self.p,0,1,h);b=changed(self.p,1,0,h)
        for natural in [False,True]:
            grad=self.m.recipe_gradient(1e9,1e11,.6,self.p,self.s,natural=natural)
            f=lambda p:float(self.m.predict_joint(1e9,1e11,self.b.q0(p) if natural else .6,p,self.s))
            self.assertAlmostEqual((f(a)-f(b))/(2*h),grad[0]-grad[1],delta=1e-6)
    def test_16_equivalent_finite(self):
        e=self.m.equivalent_N(1e9,1e11,.6,.1,self.p,self.s);self.assertEqual(e['status'],'finite')
        self.assertAlmostEqual(self.m.predict_joint(1e9,1e11,.7,self.p,self.s),self.m.predict_joint(1e9*e['N_eq_over_N'],1e11,.6,self.p,self.s))
    def test_17_equivalent_infinite(self):
        t=(1+.46*(1-.7))/(1+.46*(1-.6));m=JointModel(Baseline(1,1,t/(1-t),.34,.28),.46,self.b)
        self.assertEqual(m.equivalent_N(1e9,1e11,.6,.1,self.p,self.s)['status'],'infinite')
    def test_18_equivalent_unreachable(self):
        m=JointModel(Baseline(1,.001,100,.34,.28),.46,self.b)
        self.assertEqual(m.equivalent_N(1e9,1e11,.6,.1,self.p,self.s)['status'],'unreachable')
    def test_19_equivalent_delta_limit(self):
        with self.assertRaises(ValueError):self.m.equivalent_N(1e9,1e11,.95,.1,self.p,self.s)
    def test_20_changed_delta(self):
        p=self.p.copy();p[1]=.015;p[0]+=self.p[1]-.015
        self.assertIsNotNone(changed(p,0,1,.01));self.assertIsNone(changed(p,0,1,.02))
    def test_21_hull(self):
        v=np.array([[.25,.75],[.75,.25]])
        self.assertTrue(hull_membership(np.array([.5,.5]),v)['in_hull']);self.assertFalse(hull_membership(np.array([.1,.9]),v)['in_hull'])
    def test_22_hull_invalid(self):self.assertEqual(hull_membership(np.array([.5,-.5]),np.eye(2))['status'],'invalid_simplex')
    def test_23_baseline_jacobian(self):
        t=np.array([1.6,.35,.34,.34,.28]);n=np.array([.1,1,10]);d=np.array([.5,1,5]);j=baseline_jac(t,n,d)
        for k in range(5):
            a=t.copy();b=t.copy();a[k]+=1e-6;b[k]-=1e-6
            np.testing.assert_allclose((baseline_array(a,n,d)-baseline_array(b,n,d))/2e-6,j[:,k],rtol=1e-6,atol=1e-8)
    def test_24_synthetic_quality_fit(self):
        rows=[]
        for n in [.1,1,10]:
            for d in [10,100]:
                for q in [.1,.3,.6,1]:rows.append({'N_params_B':n,'D_tokens_B':d,'Q_score':q,'val_loss':float(self.m.predict_native_quality(n*1e9,d*1e9,q))})
        x=pd.DataFrame(rows);k,_=fit_quality(x,self.base,'shared');self.assertAlmostEqual(k[0],.46,places=7)

class EngineeringTests(unittest.TestCase):
    def test_26_stage_graph(self):
        from q2.stages import downstream
        self.assertNotIn('quality',downstream('bridge'));self.assertIn('uncertainty',downstream('quality'));self.assertNotIn('report',downstream('figures'))
    def test_27_cli_help(self):
        x=subprocess.run([sys.executable,str(ROOT/'scripts/02_fit_baseline.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(x.returncode,0);self.assertIn('--q1-dir',x.stdout)
    def test_30_q1_missing_is_explicit(self):
        from q2.preflight import check_q1_contract
        old=rt.Q1
        try:
            with tempfile.TemporaryDirectory() as d:
                rt.Q1=Path(d)
                with self.assertRaises(FileNotFoundError):check_q1_contract()
        finally:rt.Q1=old
    def test_31_readonly_guard(self):
        from q2.cli import parser
        args=parser().parse_args(['--output-dir','outputs_q2_v1'])
        keys=['OUT','BROOT','Q1','SOURCE_DOCS','SPEC_FILE','SEED','BOOTSTRAP_REPS','ALLOW_Q1_VERSION_CHANGE'];old={k:getattr(rt,k) for k in keys}
        try:
            with self.assertRaises(ValueError):rt.configure(args)
        finally:
            for k,v in old.items():setattr(rt,k,v)
    def test_32_stage_invalidation(self):
        old=rt.OUT
        try:
            with tempfile.TemporaryDirectory() as d:
                rt.OUT=Path(d);rt.begin('baseline',['quality','bridge']);rt.finish('baseline',True)
                s=rt.read_status();self.assertIn('baseline',s['completed']);self.assertIn('quality',s['stale']);self.assertNotIn('quality',s['completed'])
        finally:rt.OUT=old

if __name__=='__main__':unittest.main(verbosity=2)
