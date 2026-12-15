
# ===== STAGE 4: CLASS-3 ENGINE (50% v2b + 50% v3-CF + GLACIER + MS_GATE [0,2,4]) =====
def _run_clean_class3(by):
    import json, os, time
    import numpy as np, pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    inp = str(INPUT)
    work = str(ROOT)
    sub_path = os.path.join(work, 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    base_by = {str(m): [x for x in str(v).split(';') if x] for m, v in zip(sub['molecule_id'], sub['smiles'])}

    def _ik14(s):
        try:
            m = Chem.MolFromSmiles(s)
            return Chem.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            return None

    br, br_audit = _brics_gen(
        by, base_by, TP_USE, (inp,),
        LIB_SKIP=(1.1 if not IS_RERUN else 0.85),
        DEADLINE_H=8.70,
        USE_DB2=True, USE_V2B=True, USE_V2C=False, USE_V3=True, USE_V3CF=True,
        W_GL=0.45, W_Z=0.35, W_ECFP=0.20,
        USE_SW2=True, SW2_PEN=0.60, USE_RAGB=True, RAGB_PEN=0.75, ANC_DB2=True,
        work_dir=work,
    )
    CLEAN_AUDIT.update(br_audit)

    n_ins = n_r2 = n_r1 = 0
    out_rows = []
    for mid, smi_str in zip(sub['molecule_id'].astype(str), sub['smiles']):
        keep = [x for x in str(smi_str).split(';') if x][:25]
        bv = br.get(mid)
        d = by.get(mid)
        if bv is not None and bv.get('smiles'):
            have_k = {_ik14(s) for s in keep}
            add_s = [s for s, k in zip(bv['smiles'], bv['keys']) if k not in have_k][:3]
            if add_s:
                has_lib = bool(d is not None and len(d['libc']) and float(np.nan_to_num(d['libc']).max()) >= 0.80)
                use_e3 = bv.get('b1_e3', -1.0) >= 0.0
                if use_e3:
                    de3 = float(bv['b1_e3']) - float(bv.get('db_max_e3', 0.0))
                    b1c, dbc = bv.get('b1_cos', np.nan), bv.get('db_max_cos', -1.0)
                    dcos = (float(b1c) - float(dbc)) if (np.isfinite(b1c) and np.isfinite(dbc)) else -1.0
                    S = de3 + 0.35 * dcos
                    r2_gate = (not has_lib) and (S > 0.04) and (de3 > 0.0)
                    r1_gate = (not has_lib) and (S > 0.16) and (de3 > 0.06) and (float(bv['b1_e3']) > 0.45)
                else:
                    r2_gate = (not has_lib) and (float(bv['b1_fs']) > float(bv['db_max_fs']) + 0.04)
                    r1_gate = False
                pos_l = [0, 2, 4] if r1_gate else ([1, 3, 5] if r2_gate else [2, 4, 6])
                for p_, sm_ in zip(pos_l, add_s):
                    keep.insert(min(p_, len(keep)), sm_)
                keep = keep[:25]
                n_ins += 1; n_r2 += int(r2_gate); n_r1 += int(r1_gate)
        out_rows.append(';'.join(keep) if keep else 'C')

    sub['smiles'] = out_rows
    assert len(sub) == len(ALL_MIDS), f'row mismatch {len(sub)} != {len(ALL_MIDS)}'
    assert sub['smiles'].str.split(';').map(len).between(1, 25).all()
    assert sub['smiles'].str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    sub.to_csv(sub_path, index=False)
    CLEAN_AUDIT.update(
        status='clean_v2 written', molecules=len(sub),
        brics_inserted=n_ins, brics_r2_gate=n_r2, brics_r1_gate=n_r1,
        total_s=round(time.time() - NB_T0, 1),
    )
    if '_N1C_DL1_AUDIT' in globals():
        CLEAN_AUDIT['n1c_dl1_status'] = _N1C_DL1_AUDIT
    if '_FW' in globals():
        CLEAN_AUDIT['icegl_status'] = _FW
    open(os.path.join(work, 'clean_audit.json'), 'w', encoding='utf-8').write(json.dumps(CLEAN_AUDIT, indent=2, default=str))
    print('[clean_v2 DONE]', json.dumps({k: CLEAN_AUDIT[k] for k in ('status', 'molecules', 'ext_nist_dropped', 'ext_hits_ge80', 'scorers_loaded', 'scorer_mols', 'npx_status', 'npx_auc', 'brics_done', 'brics_v2b', 'brics_v2c', 'brics_v3', 'brics_v3cf', 'brics_gl_scored', 'brics_inserted', 'brics_r2_gate', 'brics_r1_gate', 'total_s') if k in CLEAN_AUDIT}), flush=True)

_run_clean_class3(CLEAN_BY)
