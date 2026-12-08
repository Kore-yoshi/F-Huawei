"""明确标注的合成夹具：只验证数学/工程逻辑，不是新的训练数据。"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'src'))
from q3.bridge import Bridge,Parameters,Scenario,MAIN
from q3.costs import Cost,matched_multiplier,context_coefficient
from q3.reduced import ReducedProblem
from q3.bounded import BoundedProblem
from q3.hull_solver import pref_start,solve_start,solve_multistart,make_starts
from q3.scan_diagnostics import profile_s
from q3 import common as c
from q3 import runtime

class SyntheticBridge(Bridge):
    """人为构造512个合法17维配方、正响应和质量，仅供单元测试。"""
    def __init__(self):
        rng=np.random.default_rng(1729)
        self.names=[f'domain_{i:02d}' for i in range(17)];self.targets=[f'target_{i:02d}' for i in range(13)]
        self.P=np.vstack([np.eye(17),rng.dirichlet(np.full(17,2.),size=495)])
        self.pref=self.P.mean(0);self.recipe_index=np.arange(512)
        self.params=Parameters(1.6,.35,.34,.34,.28,.46);self.tau=.003
        self.beta=np.linspace(2.5,3.8,17);self.a=np.linspace(.002,.005,17)
        self.gamma=np.triu(rng.normal(0,.01,(17,17)),1);self.gsym=self.gamma+self.gamma.T
        self._q=np.linspace(.4,.7,17);self.fref=self.F(self.pref);self.F_train=np.array([self.F(p) for p in self.P])
    def qvector(self,name):return self._q.copy()

class MathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b=SyntheticBridge()
    def test_01_cost_values(self):
        self.assertAlmostEqual(Cost('exp').g(1),1e7*np.exp(6),delta=1e-6)
        self.assertEqual(Cost('power').g(1),5e9)
        self.assertAlmostEqual(Cost('log').g(1),2e9*np.log(11),delta=1e-6)
    def test_02_cost_derivatives(self):
        for name in ['exp','power','log']:
            cost=Cost(name);q=.65;h=1e-5
            self.assertAlmostEqual(cost.gp(q),(cost.g(q+h)-cost.g(q-h))/(2*h),delta=cost.gp(q)*1e-7)
            self.assertAlmostEqual(cost.gpp(q),(cost.gp(q+h)-cost.gp(q-h))/(2*h),delta=abs(cost.gpp(q))*1e-7)
    def test_03_increment_stable(self):
        for name in ['exp','power','log']:
            cost=Cost(name);self.assertEqual(cost.increment(.6,.6),0.)
            self.assertAlmostEqual(cost.increment(.8,.6),cost.g(.8)-cost.g(.6),delta=1e-6)
            self.assertGreater(cost.increment(.6+1e-12,.6),0)
            with self.assertRaises(ValueError):cost.increment(.5,.6)
    def test_04_cost_shapes(self):
        self.assertGreater(Cost('exp').gpp(.8),0);self.assertGreater(Cost('power').gpp(.8),0);self.assertLess(Cost('log').gpp(.8),0)
    def test_05_matched_increment(self):
        for name in ['power','log']:
            ratio=matched_multiplier(name,.55)
            self.assertAlmostEqual(Cost(name,ratio).increment(1,.55),Cost('exp').increment(1,.55),delta=1e-5)
    def test_06_attention_critical(self):
        self.assertEqual(context_coefficient(30000,.0002),12.)
        self.assertEqual(context_coefficient(2048,0),6.)
    def test_07_recipe_dict(self):
        d=dict(zip(self.b.names[::-1],self.b.pref[::-1]));np.testing.assert_allclose(self.b.recipe(d),self.b.pref)
    def test_08_recipe_series_fixed(self):
        d=pd.Series(self.b.pref,index=self.b.names).iloc[::-1];np.testing.assert_allclose(self.b.recipe(d),self.b.pref)
    def test_09_recipe_reject(self):
        with self.assertRaises(ValueError):self.b.recipe(np.ones(17))
        with self.assertRaises(ValueError):self.b.recipe(np.zeros(16))
        with self.assertRaises(ValueError):self.b.recipe(pd.Series([1/17]*17,index=[self.b.names[0]]*17))
    def test_10_F_pair_count(self):
        p=self.b.pref;v=p@self.b.beta+np.log1p(p/self.b.tau)@self.b.a
        v+=sum(self.b.gamma[i,j]*p[i]*p[j] for i in range(17) for j in range(i+1,17))
        self.assertAlmostEqual(self.b.F(p),v,places=12)
    def test_11_F_gradient(self):
        p=self.b.pref;direction=self.b.P[100]-self.b.P[200];h=1e-5
        fd=(self.b.F(p+h*direction)-self.b.F(p-h*direction))/(2*h)
        self.assertAlmostEqual(fd,direction@self.b.F_grad(p),delta=1e-7)
    def test_12_reference_reduction(self):
        p=self.b.pref;q=self.b.q0(p,'neutral');N=1e9;D=1e11;par=self.b.params
        self.assertAlmostEqual(self.b.predict_joint(N,D,q,p,MAIN),par.E+par.A+par.B,places=12)
    def test_13_quality_feasibility(self):
        p=self.b.pref;q0=self.b.q0(p,'neutral')
        with self.assertRaises(ValueError):self.b.predict_joint(1e9,1e11,q0-.1,p,MAIN)
    def test_14_budget_and_root(self):
        for cost in ['exp','power','log']:
            for C in [1e19,1e22,1e24]:
                for s in [0,.35,1]:
                    problem=ReducedProblem(self.b,Scenario(cost_name=cost),C);e=problem.evaluate(self.b.pref,s)
                    self.assertLess(e.root_residual,1e-8)
                    self.assertAlmostEqual((e.train_cost+e.attention_cost+e.quality_cost)/C,1,places=12)
                    self.assertGreater(e.N,0);self.assertGreater(e.D,0)
    def test_15_no_quality_closed(self):
        r=ReducedProblem(self.b,MAIN,1e22);e=r.evaluate(self.b.pref,0)
        self.assertAlmostEqual(e.N/r.no_quality_closed_N(self.b.pref),1,places=10)
    def test_16_quality_gradient(self):
        for cost in ['exp','power','log']:
            for xi in [.5,1,2]:
                r=ReducedProblem(self.b,Scenario(cost_name=cost,xi=xi),1e22);p=self.b.pref;s=.45;h=2e-5;e=r.evaluate(p,s)
                fd=(r.evaluate(p,s+h).log_reducible-r.evaluate(p,s-h).log_reducible)/(2*h)
                self.assertAlmostEqual(fd,e.grad_s,delta=3e-6)
    def test_17_recipe_envelope_gradient(self):
        for cost in ['exp','power','log']:
            for xi in [.5,1,2]:
                r=ReducedProblem(self.b,Scenario(cost_name=cost,xi=xi),1e22);p=self.b.pref;s=.45;h=2e-5
                v=self.b.P[100]-self.b.P[200];e=r.evaluate(p,s)
                fd=(r.evaluate(p+h*v,s).log_reducible-r.evaluate(p-h*v,s).log_reducible)/(2*h)
                self.assertAlmostEqual(fd,v@e.grad_p,delta=3e-6)
    def test_18_degenerate_quality(self):
        b=SyntheticBridge();b._q=np.ones(17);e=ReducedProblem(b,MAIN,1e22).evaluate(b.pref,.5)
        self.assertAlmostEqual(e.Q,1,places=14);self.assertEqual(e.s,0)
    def test_19_nonsmooth_quality_rejection(self):
        b=SyntheticBridge();b._q=np.zeros(17)
        with self.assertRaisesRegex(ValueError,'nondifferentiable'):ReducedProblem(b,Scenario(xi=.5),1e22).evaluate(b.pref,.5)
    def test_20_bounded_slack(self):
        r=BoundedProblem(self.b,MAIN,1e27);e=r.evaluate(self.b.pref,1)
        self.assertAlmostEqual(e.N,r.Nmax,places=2);self.assertAlmostEqual(e.D,r.Dmax,places=2)
        self.assertGreater(e.unused_budget,0)
    def test_21_pref_certificate(self):
        st=pref_start(self.b,.5);p=np.array(st.weights)@self.b.P[st.atoms]
        np.testing.assert_allclose(p,self.b.pref,atol=1e-9)
    def test_22_active_set_solver(self):
        r=ReducedProblem(self.b,MAIN,1e19);sol,_=solve_start(r,pref_start(self.b,0.0))
        self.assertTrue(sol.converged,sol.status);self.assertLess(sol.outer_gap,1e-6)
        np.testing.assert_allclose(sol.weights@self.b.P[sol.atoms],sol.p,atol=1e-10)
    def test_37_multistart_records_failures(self):
        # 实际流程允许单个起点失败；必须保留记录并从收敛起点选择。
        r=ReducedProblem(self.b,MAIN,1e19)
        best,runs,trace=solve_multistart(r,make_starts(self.b,MAIN,anchor=True))
        self.assertIsNotNone(best);self.assertTrue(best.converged)
        self.assertGreaterEqual(len(runs),3)
        self.assertTrue(all(isinstance(x.status,str) and x.status for x in runs))
        self.assertLessEqual(best.value,min(x.value for x in runs if x.converged)+1e-12)
    def test_23_quality_profile(self):
        r=ReducedProblem(self.b,MAIN,1e22);p=profile_s(r,self.b.pref)
        self.assertEqual(p['n_grid'],257);self.assertTrue(0<=p['best_s']<=1)
        self.assertLessEqual(p['best_log_reducible'],min(p['endpoint_s0'],p['endpoint_s1'])+1e-10)
    @unittest.skip('发布包不携带 legacy 归档；此项仅验证历史代码保存')
    def test_24_old_new_formula_parity(self):
        spec=importlib.util.spec_from_file_location('old_q3',P/'legacy/src/q3/__init__.py',submodule_search_locations=[str(P/'legacy/src/q3')])
        pkg=importlib.util.module_from_spec(spec);sys.modules['old_q3']=pkg;spec.loader.exec_module(pkg)
        from old_q3.reduced import ReducedProblem as Old
        for cost in ['exp','power','log']:
            for C in [1e19,1e22,1e24]:
                sc=Scenario(cost_name=cost);new=ReducedProblem(self.b,sc,C).evaluate(self.b.pref,.37);old=Old(self.b,sc,C).evaluate(self.b.pref,.37)
                for f in ['Loss','N','D','Q','grad_s','root_residual']:self.assertEqual(getattr(new,f),getattr(old,f))
                np.testing.assert_array_equal(new.grad_p,old.grad_p)

class EngineeringTests(unittest.TestCase):
    def test_25_source_modules_compile(self):
        for f in (P/'src/q3').glob('*.py'):compile(f.read_text(encoding='utf8'),str(f),'exec')
    def test_26_protected_output(self):
        old={k:getattr(c,k) for k in ['OUT','Q1','Q2','C7','DOCUMENT_DIR','ALLOW_INPUT_VERSION_CHANGE','REQUIRE_DOCUMENTS','INPUTS']}
        try:
            with self.assertRaisesRegex(ValueError,'重叠'):runtime.configure(argparse.Namespace(output_dir='reference_results',seed=20260923))
        finally:
            for k,v in old.items():setattr(c,k,v)
    def test_27_fixed_seed(self):
        old={k:getattr(c,k) for k in ['OUT','Q1','Q2','C7','DOCUMENT_DIR','ALLOW_INPUT_VERSION_CHANGE','REQUIRE_DOCUMENTS','INPUTS']}
        try:
            with self.assertRaisesRegex(ValueError,'固定'):runtime.configure(argparse.Namespace(output_dir='runs/test_seed_forbidden',seed=1))
        finally:
            for k,v in old.items():setattr(c,k,v)
    def test_28_checkpoint_mismatch(self):
        with tempfile.TemporaryDirectory() as d,patch.object(c,'OUT',Path(d)):
            c.ensure_dirs();runtime.checkpoint_guard('regimes',[{'sha256':'a'}])
            file=c.OUT/'tables/event_refinement_checkpoint.csv';file.write_text('event_id\nE1\n')
            runtime.checkpoint_guard('regimes',[{'sha256':'a'}])
            with self.assertRaisesRegex(RuntimeError,'未匹配'):runtime.checkpoint_guard('regimes',[{'sha256':'b'}])
            runtime.checkpoint_guard('regimes',[{'sha256':'b'}],restart=True)
            self.assertFalse(file.exists());self.assertTrue(any((c.OUT/'audit/refactor_checkpoint_archive').rglob('event_refinement_checkpoint.csv')))
    def test_29_downstream_invalidation(self):
        with tempfile.TemporaryDirectory() as d,patch.object(c,'OUT',Path(d)):
            c.ensure_dirs();runtime.write_state(dict(completed={'a':{},'b':{},'c':{}},stale={}))
            runtime.invalidate('a',{'a':[],'b':['a'],'c':['b']});s=runtime.state()
            self.assertIn('b',s['stale']);self.assertIn('c',s['stale']);self.assertNotIn('b',s['completed'])
    def test_30_historical_path_mapping(self):
        self.assertEqual(c.resolve_historical_path('Q1-answer/outputs_q1_v2_1/tables/quality_domains.csv'),c.Q1/'tables/quality_domains.csv')
        with self.assertRaises(ValueError):c.resolve_historical_path('Q1-answer/outputs_q1_v2_1/../../escape')
    def test_31_cli_help_from_other_cwd(self):
        r=subprocess.run([sys.executable,'-s','-X','utf8',str(P/'scripts/03_optimize_budget.py'),'--help'],cwd=tempfile.gettempdir(),capture_output=True,text=True,encoding="utf-8")
        self.assertEqual(r.returncode,0,r.stderr);self.assertIn('--output-dir',r.stdout)
    def test_32_noop_repair_writes_after_audit(self):
        from q3 import repair
        # Empty violation set fixture, not a real rerun of 1596 optimized configurations.
        with tempfile.TemporaryDirectory() as d,patch.object(repair,'OUT',Path(d)),patch.object(repair,'Bridge',return_value=object()),patch.object(repair,'neighbor_audit',return_value=pd.DataFrame({'violation':[False],'feasible_improvement':[0.]})):
            (Path(d)/'tables').mkdir();pd.DataFrame({'x':[1]}).to_csv(Path(d)/'tables/optimal_allocations.csv',index=False);pd.DataFrame({'x':[1]}).to_csv(Path(d)/'tables/recipe_hull_witness.csv',index=False)
            r=repair.run();self.assertEqual(r['repaired'],0);self.assertTrue((Path(d)/'tables/neighbor_feasible_audit_after.csv').is_file())
    @unittest.skip('发布包不携带 legacy 归档；此项仅验证历史代码保存')
    def test_33_original_source_preserved(self):
        records=json.loads((P/'checks/original_file_manifest.json').read_text())
        items=[r for r in records if r['original_path'].endswith('.py')]
        for r in items:self.assertEqual(c.sha256(P/r['preserved_path']),r['sha256'])
        self.assertEqual(len(items),18)
    def test_34_stage_scripts_present(self):
        from q3.stages import STAGES
        self.assertEqual(len(STAGES),12)
        for k,s in STAGES.items():self.assertTrue((P/'scripts'/s['script']).is_file())
    def test_35_json_no_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json'
            with self.assertRaises(ValueError):c.save_json(p,{'x':float('nan')})
            self.assertFalse(p.exists())
    def test_36_dynamic_report_templates(self):
        for name in ['final_report.md','analysis_report.md']:
            text=(P/'docs/report_templates'/name).read_text(encoding='utf8');self.assertIn('{{PROVENANCE}}',text)

if __name__=='__main__':unittest.main()
