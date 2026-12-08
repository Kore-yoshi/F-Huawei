"""Failure injection tests and untouched historical-result checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FULL_CACHE=(ROOT/'reference_outputs/.full_cache').exists()
sys.path.insert(0,str(ROOT/'src'))

class AtomicTests(unittest.TestCase):
    def test_29_failed_parameter_replicate_leaves_no_partial_outputs(self):
        from q4 import uncertainty as u
        train=pd.DataFrame({'family':['a','b','c','d'],'N_input':[1e9]*4,
                            'D_cumulative':[1e11]*4,'S_mean6':[40.]*4,'t':[1.]*4,
                            'Model_lb':['a','b','c','d'],
                            'release':['2023-01-01','2023-03-01','2024-01-01','2024-02-01']})
        pop=pd.DataFrame({'org_group':[f'o{i}' for i in range(5)],'release':['2024-01-01']*5,'C_reported':[1e24]*5})
        high=pd.DataFrame({'Loss_Comparability':['High']*50,'Val_Loss':np.arange(50)/100+2,'LB_Average':[40.]*50})
        anchors=pd.DataFrame({'population':['pretrained','chat_finetuned'],'open_rule':['open_main']*2,'S0':[40.,50.]})
        hind=pd.DataFrame({'population':['pretrained'],'months':[3],
                           'origin':['2024-01-01'],'status':['pseudo_hindcast_submission_proxy']})
        calibration=pd.DataFrame({'population':['pretrained','chat_finetuned'],
                                  'origin':['2025-03-13']*2,'selected_origins':['']*2})
        q2=pd.DataFrame({'replicate':[0,1],**{k:[v]*2 for k,v in
                         {'E':1.,'A':1.,'B':1.,'alpha':.2,'beta':.3,
                          'quality_kappa':1.}.items()}})
        # First replicate intentionally missing two anchors; failure happens after forecasts were formed.
        rows=[{'kind':'paired_parameter','replicate':i,'budget_FLOPs':b,
               'Loss':2.,'Q0':.8,'Q':.9,'N':1e9,'D':1e11}
              for i in (0,1) for b in ([1e19] if i==0 else [1e19,1e22,1e24])]
        q3=pd.DataFrame(rows)
        lofo=pd.DataFrame({'model':['scale_time']*5,'predicted':[40.]*5,'observed':[39.,40.,41.,42.,43.]})
        mapping={'evolution_training45.csv':train,'C4_compute_population.csv':pop,
                 'C6_named_join.csv':high,'observed_record_anchors.csv':anchors,
                 'frontier_pseudo_hindcast.csv':hind,'frontier_record_calibration.csv':calibration,
                 'bootstrap_replicates.csv':q2,'parameter_bootstrap_optima.csv':q3,
                 'evolution_LOFO_predictions.csv':lofo}
        def read(path,*args,**kwargs):return mapping[Path(path).name].copy()
        def draw(rep,upstream,families,organizations):
            return rep,np.array(families),np.array(organizations),np.random.default_rng(rep)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['tables','logs','models','intermediate']:(root/name).mkdir()
            with mock.patch.object(u,'OUT',root),mock.patch.object(u.pd,'read_csv',side_effect=read),\
                 mock.patch.object(u,'draw_joint',side_effect=draw),\
                 mock.patch.object(u,'fit_model',return_value={'coefficients':[-1,1,.1],'optimality':0.}),\
                 mock.patch.object(u,'fit_compute',return_value={'aC':1.,'gC':.2,'C0':1e24}),\
                 mock.patch.object(u,'fit_local',return_value=[-1,1]),\
                 mock.patch.object(u,'distribution_shapley',return_value={
                     'scale_points':1.,'non_scale_time_association_points':2.,
                     'observed_minus_modeled_residual':0.}),\
                 mock.patch.object(u,'_record_candidate',return_value=45.):
                result=u.run(n_replicates=2)
            self.assertEqual(result['n_failed'],1)
            self.assertEqual(result['n_success'],1)
            for file in ['uncertainty_replicate_parameters.csv','uncertainty_forecast_draws.csv','uncertainty_Q3_paired_draws.csv']:
                saved=pd.read_csv(root/'tables'/file)
                self.assertNotIn(0,set(saved.replicate),file)
                self.assertEqual(set(saved.replicate),{1},file)
    def test_30_failed_monthly_replicate_leaves_no_partial_outputs(self):
        from q4 import sensitivity_propagation as u
        old=pd.DataFrame({'replicate':[0,1],'upstream_replicate':[0,1],
                          'C0':[1e24]*2,'gC':[.2]*2,'b':[1.]*2,'gamma':[.1]*2})
        q2=pd.DataFrame({'replicate':[0,1],**{k:[v]*2 for k,v in {'E':1.,'A':1.,'B':1.,'alpha':.2,'beta':.3}.items()}})
        counter={'n':0}
        def p(h,*args,**kwargs):
            counter['n']+=1
            if counter['n']==1:raise ValueError('injected first-replicate failure')
            return {'potential':np.full_like(h,45.,dtype=float)}
        def read(path,*args,**kwargs):return (q2 if Path(path).name=='bootstrap_replicates.csv' else old).copy()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['tables','logs']:(root/name).mkdir()
            with mock.patch.object(u,'OUT',root),mock.patch.object(u.pd,'read_csv',side_effect=read),\
                 mock.patch.object(u,'_record_weight',return_value=.5),mock.patch.object(u,'potential',side_effect=p):
                result=u._monthly_draws({'pretrained':40.,'chat_finetuned':50.})
            self.assertEqual(result['failures'],1)
            saved=pd.read_csv(root/'tables/forecast_parameter_draws_v1_2.csv')
            self.assertEqual(len(saved),8);self.assertEqual(set(saved.replicate),{1})

class SavedCacheTests(unittest.TestCase):
    @unittest.skipUnless(FULL_CACHE,'精简版未附完整历史 cache；raw 路线不受影响')
    def test_31_all_reference_files_unchanged(self):
        from q4.validation import verify_reference
        result=verify_reference(ROOT/'reference_outputs',ROOT/'checks/reference_manifest.json')
        self.assertTrue(result['passed'],result)
    @unittest.skipUnless(FULL_CACHE,'精简版未附完整历史 cache；raw 路线不受影响')
    def test_32_saved_result_consistency_and_selected_refits(self):
        from q4.validation import verify_results
        result=verify_results(ROOT/'reference_outputs',refit=True)
        self.assertTrue(result['passed'],[r for r in result['checks'] if r['status']!='passed'])
    def test_33_source_compile(self):
        for path in (ROOT/'src').rglob('*.py'):compile(path.read_text(encoding='utf-8'),str(path),'exec')
    @unittest.skipUnless(FULL_CACHE,'精简版未附完整历史 cache；raw 路线不受影响')
    def test_34_c8_missing_group_scores_are_not_fabricated(self):
        groups=pd.read_csv(ROOT/'reference_outputs/tables/C8_reaggregated.csv')
        complete=groups[groups.complete.eq(True)]
        self.assertEqual(complete.raw_group.isna().sum(),4)
        comparable=complete.raw_group.notna()
        np.testing.assert_allclose(complete.loc[comparable,'micro'],complete.loc[comparable,'raw_group'],atol=1e-8)

if __name__=='__main__':unittest.main()
