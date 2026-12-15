"""Exercise real Clean-v2 ranking logic with synthetic inputs and a stub generator."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest

import build


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("rdkit", "numpy", "pandas")),
                     "Install requirements-test.txt for ranking tests")
class RankingTests(unittest.TestCase):
    def test_brics_positions(self):
        import numpy as np
        from rdkit import Chem

        def key(s):
            return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]

        base = ["C" * n for n in range(1, 26)]
        extras = ["CO", "CCO", "CCCO"]
        ids = ["promote", "second", "shield", "untouched"]

        def brics(by, base_by, test, roots, **kwargs):
            self.assertEqual(kwargs["LIB_SKIP"], 0.85)
            self.assertTrue(kwargs["USE_V3CF"])
            smi = [base[0]] + extras
            return {m: {"smiles": smi, "keys": list(map(key, smi)),
                        "b1_e3": 0.8 if m != "second" else 0.5,
                        "db_max_e3": 0.4, "b1_cos": 0.5, "db_max_cos": 0.5}
                    for m in ids[:3]}, {}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "submission.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                out.writerow(["molecule_id", "smiles"])
                out.writerows((m, ";".join(base)) for m in ids)
            ns = dict(ROOT=root, INPUT=root, ALL_MIDS=ids, TP_USE=None, IS_RERUN=True,
                      CLEAN_AUDIT={}, NB_T0=time.time(), _brics_gen=brics,
                      CLEAN_BY={m: {"libc": np.array([0.95 if m == "shield" else 0.1])}
                                for m in ids})
            exec(compile(list(build.sources())[-1], "finalize.py", "exec"), ns)
            with path.open(encoding="utf-8") as f:
                rows = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(f)}
            self.assertEqual(list(rows), ids)
            self.assertEqual(rows["untouched"], base)
            for i, m in enumerate(ids[:3]):
                self.assertEqual(rows[m][i:i + 5:2], extras)
                self.assertEqual(len(rows[m]), 25)
                self.assertEqual(len(set(rows[m])), 25)
                self.assertEqual([s for s in rows[m] if s not in extras], base[:22])
            audit = json.loads((root / "clean_audit.json").read_bytes())
            self.assertEqual(audit["brics_inserted"], 3)
            self.assertEqual(audit["brics_r1_gate"], 1)
