"""Math and engineering tests use synthetic data; they do not impersonate raw-input runs."""
import ast
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import pandas as pd
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[1]
FULL_CACHE=(ROOT/'reference_outputs/.full_cache').exists()
sys.path.insert(0,str(ROOT/'src'))
from q4.scaling import lscale,scale_coordinate,compute_exponent,quantity_optimum
from q4.bridge import score_logit,predict_high,fit_local
from q4.evolution_fit import group_weights,fit_model,predict
from q4.frontier import asof,record_at,potential,damped_time
from q4.historical_validation import origin_train,_interval
from q4.contribution_bootstrap import shapley,_block_from_draw
from q4.settings import SIX
from q4.cli import configure,parse,ORDER,DEPS

# Deliberately synthetic parameters for unit tests, not claimed Q2 estimates.
P={'E':1.5,'A':.5,'B':.4,'alpha':.2,'beta':.3}

def frame():
    return pd.DataFrame({'Model_lb':['a','b','c','d'],'family':['a','b','a','b'],
        'release':pd.to_datetime(['2023-03-01','2023-06-01','2024-03-01','2024-06-01']),
        'N_input':[1e9,2e9,2e9,3e9],'D_cumulative':[1e11,2e11,3e11,4e11],
        't':[.2,.4,1.2,1.4],'S_mean6':[20.,22.,26.,28.],'x':[.1,.2,.3,.4]})

class CoreMathTests(unittest.TestCase):
    def test_01_scale_matches_formula(self):
        self.assertAlmostEqual(float(lscale(1e9,1e11,P)),2.4)
    def test_02_scale_rejects_nonpositive(self):
        for n,d in [(0,1),(-1,1),(1,0),(float('nan'),1)]:
            with self.assertRaises(ValueError):lscale(n,d,P)
    def test_03_quantity_budget_identity(self):
        C=np.array([1e19,1e22,1e24]);q=quantity_optimum(C,P)
        np.testing.assert_allclose(q['Ctrain'],C)
    def test_04_quantity_first_order(self):
        q=quantity_optimum(1e22,P);n=q['N']/1e9;d=q['D']/1e11
        self.assertAlmostEqual(float(P['alpha']*P['A']*n**-P['alpha']/(P['beta']*P['B']*d**-P['beta'])),1)
    def test_05_score_domain(self):
        np.testing.assert_allclose(score_logit([20,50,80]),logit([.2,.5,.8]))
        for bad in [[-1],[101],[np.nan]]:
            with self.assertRaises(ValueError):score_logit(bad)
    def test_06_outside_high_is_nan(self):
        p,s=predict_high([1,2,3,4],0,1,2,3)
        self.assertTrue(np.isnan(p[[0,3]]).all());self.assertEqual(list(s),[False,True,True,False])
    def test_07_group_weights_equalize(self):
        groups=np.array(['a','a','b']);weights=group_weights(groups)
        self.assertAlmostEqual(weights[groups=='a'].sum(),weights[groups=='b'].sum())
        self.assertAlmostEqual(weights.sum(),3)
    def test_08_latest_visible_record(self):
        raw=pd.DataFrame({'Model_trim':['m']*3,'submit':pd.to_datetime([None,'2024-01-01','2025-01-01']),
                          'source_row_0based':[9,0,1],'S_mean6':[99,20,80]})
        result=asof(raw,pd.Timestamp('2024-06-01'))
        self.assertEqual(float(result.iloc[0].S_mean6),20)
    def test_09_posttrained_union(self):
        raw=pd.DataFrame({'Model_trim':['a','b','c'],'submit':pd.to_datetime(['2024-01-01']*3),
            'source_row_0based':[0,1,2],'S_mean6':[20.,30.,50.],
            'type_class':['chat','finetuned','pretrained'],'Hub License':['mit']*3,'open_main':[True]*3})
        r=record_at(raw,pd.Timestamp('2025-01-01'),'chat_finetuned')
        self.assertEqual(r['n_eligible'],2);self.assertEqual(r['S0'],30)
    def test_10_blank_license_roundtrip(self):
        x=pd.read_csv(io.StringIO(pd.DataFrame({'license':['',' Other ','UNKNOWN','mit']}).to_csv(index=False)))
        y=x.license.fillna('').str.strip().str.lower()
        self.assertEqual(y.isin(['','other','unknown']).sum(),3)
    def test_11_interval_sign_and_projection(self):
        r=_interval(40,35,-.2,.3)
        self.assertAlmostEqual(r['band_low_before_record_projection'],100*expit(logit(.4)-.2))
        self.assertGreaterEqual(r['band_low'],35)
    def test_12_origin_future_label_injection(self):
        base={'Model_trim':'a','submit':pd.Timestamp('2023-06-01'),'S_mean6':20.,
              'type_class':'pretrained','open_main':True,'source_row_0based':0,**{t:20. for t in SIX}}
        raw=pd.DataFrame([base]);master=frame().iloc[[0]].copy();master['Model_lb']='a'
        origin=pd.Timestamp('2024-01-01')
        initial=origin_train(raw,master,origin)
        future=raw.copy();future['submit']=pd.Timestamp('2025-01-01');future['S_mean6']=99
        after=origin_train(pd.concat([raw,future],ignore_index=True),master,origin)
        pd.testing.assert_frame_equal(initial,after)
    def test_13_shapley_conservation(self):
        r=shapley(frame(),[-1,2,.2],P)
        self.assertAlmostEqual(r['scale_points']+r['non_scale_time_association_points'],r['modeled_change_points'])
    def test_14_small_denominator_is_na(self):
        r=shapley(frame(),[0,0,0],P)
        self.assertTrue(r['small_denominator']);self.assertTrue(np.isnan(r['scale_fraction']))
    def test_15_duplicate_draw_instance_retained(self):
        plan=[];out=_block_from_draw(frame(),'family',['a','a'],0,'family',plan)
        self.assertEqual(out.family.nunique(),2);self.assertEqual(len(out),4)
        self.assertEqual(len(plan),2)
    def test_16_negative_potential_not_truncated(self):
        result=potential(1,40,1e24,-1,2,-.5,P,rhoC=1,rhoT=1)
        self.assertLess(float(result['potential']),40)
    def test_17_zero_horizon_preserves_anchor(self):
        result=potential(0,40,1e24,.9,2,.2,P)
        self.assertAlmostEqual(float(result['potential']),40)
    def test_18_bad_horizon_rejected(self):
        with self.assertRaises(ValueError):potential(-1,40,1e24,.9,2,.2,P)
    def test_19_local_bridge_nonnegative_slope(self):
        coefficients=fit_local([2.1,2.2,2.3,2.4],[40,35,30,25])
        self.assertGreaterEqual(coefficients[1],0)
    def test_20_fit_retains_model_definition(self):
        f=frame();r=fit_model(f)
        self.assertGreaterEqual(r['coefficients'][1],0)
        self.assertEqual(len(predict(f,r)),4)

class EngineeringTests(unittest.TestCase):
    def test_21_order_respects_dependencies(self):
        for stage,deps in DEPS.items():
            for parent in deps:self.assertLess(ORDER.index(parent),ORDER.index(stage))
    def test_22_cannot_write_into_reference_outputs(self):
        with mock.patch.dict('os.environ',{},clear=False):
            with self.assertRaises(ValueError):configure(parse('check',['--output-dir','reference_outputs/new']))
    def test_23_seed_is_frozen(self):
        with self.assertRaises(ValueError):configure(parse('check',['--seed','7']))
    @unittest.skipUnless(FULL_CACHE,'精简版未附完整历史 cache；raw 路线不受影响')
    def test_24_relative_paths_ignore_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=subprocess.run([sys.executable,'-s','-X','utf8',str(ROOT/'scripts/00_check_inputs.py'),'--mode','cache','--output-dir',tmp],cwd=tmp,text=True,encoding="utf-8",capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr)
            check=json.loads((Path(tmp)/'audit/input_check_cache.json').read_text())
            self.assertEqual(Path(check['paths']['cache_dir']),ROOT/'reference_outputs')
    def test_25_missing_raw_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out';inputs=Path(tmp)/'inputs'
            p=subprocess.run([sys.executable,'-s','-X','utf8',str(ROOT/'scripts/00_check_inputs.py'),'--mode','raw','--workspace-root',str(inputs),'--output-dir',str(out)],capture_output=True,text=True,encoding="utf-8")
            self.assertEqual(p.returncode,2)
            self.assertIn('MISSING',p.stdout)
    def test_26_stage_order_blocks_skipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=subprocess.run([sys.executable,'-s','-X','utf8',str(ROOT/'scripts/03_fit_evolution.py'),'--output-dir',tmp],capture_output=True,text=True,encoding="utf-8")
            self.assertNotEqual(p.returncode,0);self.assertIn('audit',p.stderr)
    def test_27_final_model_math(self):
        x=float(scale_coordinate(1e9,1e11,P))
        self.assertAlmostEqual(x,-np.log(P['A']+P['B']))
        self.assertAlmostEqual(compute_exponent(P),P['alpha']*P['beta']/(P['alpha']+P['beta']))
        self.assertAlmostEqual(float(damped_time(1,np.inf)),1.)
        self.assertAlmostEqual(float(damped_time(2,2)),2*(1-np.exp(-1)))
        frozen=potential(2,40,1e24,.9,2,.2,P,w=0)
        self.assertAlmostEqual(float(frozen['potential']),40.)
        f=frame();fit=fit_model(f)
        y=predict(f,fit);w=group_weights(f.family);w=w/w.sum();delta=4.
        objective=delta**2*np.sum(w*(np.sqrt(1+((y-f.S_mean6.to_numpy())/delta)**2)-1))
        self.assertAlmostEqual(fit['objective'],objective,places=7)
    def test_28_markdown_table_escapes_pipes(self):
        from q4.reporting import _table
        text=_table(['name'],[['a|b']]);self.assertIn('a / b',text)

if __name__=='__main__':unittest.main()
