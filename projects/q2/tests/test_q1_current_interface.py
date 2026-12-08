"""Numerical contract between the current Q1 freeze and the Q2 bridge."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from q2 import runtime as rt
from q2.bridge_model import Q1Bridge
from q2.preflight import check_q1_contract


class Q1CurrentInterfaceTests(unittest.TestCase):
    def test_exported_files_trace_to_current_q1(self):
        manifest = json.loads((ROOT / 'imports/Q1-current/audit/q1_current_export_manifest.json').read_text(encoding='utf8'))
        self.assertEqual(len(manifest['exports']), 4)
        for record in manifest['exports']:
            relative = record['export'].replace('\\', '/').split('/imports/Q1-current/', 1)[1]
            path = ROOT / 'imports/Q1-current' / relative
            self.assertTrue(path.is_file(), str(path))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['export_sha256'])
        frozen = ROOT / 'imports/Q1-current/models/frozen_main_model.json'
        model_record = next(record for record in manifest['exports']
                            if record['export'].endswith('q2_named_interface.json'))
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), model_record['source_sha256'])
        self.assertFalse((ROOT / 'imports/Q1-current/models/fixed_hyperparameter_model_bootstrap300.npz').exists())
        refits = pd.read_csv(ROOT / 'imports/Q1-current/tables/quality_reference_refit_resample20.csv')
        self.assertFalse(any(c.startswith('Q_mean_') and c != 'Q_mean_change' for c in refits.columns))

    def test_q2_bridge_matches_q1_frozen_equation(self):
        old_q1, old_allow = rt.Q1, rt.ALLOW_Q1_VERSION_CHANGE
        try:
            rt.Q1 = ROOT / 'imports/Q1-current'
            rt.ALLOW_Q1_VERSION_CHANGE = True
            bridge = Q1Bridge()
            model_path = rt.Q1 / 'models/frozen_main_model.json'
            frozen = json.loads(Path(model_path).read_text(encoding='utf8'))
            p = bridge.train_p
            targets = p @ np.asarray(frozen['beta']) + np.log1p(p / frozen['tau']) @ np.asarray(frozen['a'])
            targets += 0.5 * np.einsum('ni,ijd,nj->nd', p, np.asarray(frozen['gamma']), p)
            actual = np.array([bridge.F(row) for row in p])
            np.testing.assert_allclose(actual, targets.mean(axis=1), rtol=0, atol=1e-11)
            q = pd.read_csv(rt.Q1 / 'tables/quality_domains.csv').query("stratum == 'joint_unique'")
            self.assertAlmostEqual(bridge.neutral, q.Q_mean.mean(), places=12)
            with self.assertRaises(FileNotFoundError):
                check_q1_contract(full=True)
        finally:
            rt.Q1, rt.ALLOW_Q1_VERSION_CHANGE = old_q1, old_allow


if __name__ == '__main__':
    unittest.main()
