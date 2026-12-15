# Clean-v2 | Kaggle runtime and input selection
import glob, json, os, subprocess, sys, time
from pathlib import Path

NB_T0 = time.time()
SESSION_START = NB_T0
ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
os.makedirs(ROOT, exist_ok=True)

# Install offline RDKit 2026.03 wheel if RDKit not installed
try:
    import rdkit
    print('[env] RDKit already present:', rdkit.__version__, flush=True)
except Exception:
    whls = sorted(glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True), key=len)
    assert whls, 'rdkit wheel not found in /kaggle/input'
    py_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    match_w = [w for w in whls if py_tag in os.path.basename(w)]
    w_use = match_w[0] if match_w else whls[-1]
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '-q', w_use],
                       capture_output=True, text=True)
    assert r.returncode == 0, f'rdkit install failed ({w_use}): {r.stderr}'
    import rdkit
    print('[env] Installed RDKit:', rdkit.__version__, flush=True)

import pandas as pd
tp_hits = sorted(glob.glob('/kaggle/input/**/test.parquet', recursive=True),
                 key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
assert tp_hits, 'test.parquet not found'
TEST_PATH = tp_hits[0]
_te_mids = list(pd.unique(pd.read_parquet(TEST_PATH, columns=['molecule_id'])['molecule_id'].astype(str)))
IS_RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
COMMIT_MODE = 'full' if IS_RERUN else 'fast'
SHOW = False
PIPELINE_DONE = True
print(f'[env] TEST_PATH={TEST_PATH} n_mols={len(_te_mids)} IS_RERUN={IS_RERUN} COMMIT_MODE={COMMIT_MODE}', flush=True)

if IS_RERUN:
    TP_USE = TEST_PATH
    ALL_MIDS = _te_mids
else:
    _df_f = pd.read_parquet(TEST_PATH)
    _m5 = _te_mids[:5]
    TP_USE = str(ROOT / '_fast_test5.parquet')
    _df_f[_df_f['molecule_id'].astype(str).isin(set(_m5))].to_parquet(TP_USE, index=False)
    ALL_MIDS = _te_mids
    print(f'[env] Fast commit mode: exercising full pipeline on {len(_m5)} mols ({TP_USE})', flush=True)

CLEAN_AUDIT = dict(engine='casmi26-clean-v2', nist_free=True, is_rerun=IS_RERUN, n_mols_test=len(_te_mids))
