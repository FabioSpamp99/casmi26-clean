# ===== STAGE 1 + STAGE 2: CLEAN CLASS-1 + RICH-POP CLASS-2 + SCORERS + DUALSYNC + E180X + CLEAN NPX =====
def _run_clean_stage12():
    import glob, json, os, time
    import numpy as np, pandas as pd, torch
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    dev = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
    inp = str(INPUT)
    work = str(ROOT)
    te_df = pd.read_parquet(TP_USE)

    # 1a) Clean External Spectral Libraries (MassBank Harmonized + GNPS2 with source filtering)
    ext_hits, ext_audit = clean_extlib_match(te_df, (inp,), ppm=10.0)
    CLEAN_AUDIT.update(ext_audit)

    # 1b) Core own_cell engine with RICH_POP=True (LOTUS + synonyms + MeSH + src_mask + delta/growth +47k mols!)
    dump = []
    own_run(roots=(inp,), work=work, test_path=TP_USE, out_name='own_stage1.csv', dump=dump,
            W_MODEL=1.0, W_SIM=0.8, W_DOC=0.25, W_NP=2.0, B=6.0, T=0.8,
            SIM_TOP=300, SIM_SPEC=6, SIM_NAME='fragnet_xl.pt',
            OWN_V2B=True, OWN_V3=True, OWN_V3B=True, OWN_TS_K=40,
            RICH_POP=True, DEADLINE_H=6.0, verbose=True)
    by = {d['mid']: d for d in dump}

    # 1c) Fuse Clean ExtLib Class-1 matches into libc + score
    n_ext_up, n_ext_inj = 0, 0
    ext_inj_smiles = {}
    for mid, d in by.items():
        eh = ext_hits.get(mid)
        if not eh:
            continue
        cidx = {str(k): i for i, k in enumerate(d['ident'])}
        libc_new = np.array(d['libc'], dtype=np.float32)
        sc_new = np.array(d['score'], dtype=np.float64)
        best_ext_sim, best_ext_smi, best_ext_ik = 0.0, None, None
        for ik14, (esim, esmi) in eh.items():
            if esim > best_ext_sim:
                best_ext_sim, best_ext_smi, best_ext_ik = esim, esmi, ik14
            if ik14 in cidx:
                j = cidx[ik14]
                eff = 0.95 * esim
                if eff > libc_new[j]:
                    old_b = 6.0 * max(0.0, float(libc_new[j]) - 0.8) / 0.2
                    new_b = 6.0 * max(0.0, float(eff) - 0.8) / 0.2
                    libc_new[j] = eff
                    sc_new[j] += (new_b - old_b)
                    n_ext_up += 1
        d['libc'] = libc_new
        d['score'] = sc_new
        if best_ext_sim >= 0.85 and best_ext_ik not in cidx and best_ext_smi:
            ext_inj_smiles[mid] = (best_ext_ik, best_ext_smi, best_ext_sim)
            n_ext_inj += 1
    CLEAN_AUDIT.update(ext_upgraded=n_ext_up, ext_injected=n_ext_inj)

    # 1d) Rerank Top-60 non-Class-1 candidates with our 3 self-trained Apache-2.0 scorers (v80 + hires + rich, w=0.15)
    if not IS_RERUN:
        for _d in by.values():
            _d['_orig_libc'] = _d['libc'].copy()
            _d['libc'] = np.zeros_like(_d['libc'])
    sc_audit = clean_scorer_rerank(by, te_df, (inp,), dev=dev, top_k=60, w_scorer=0.15)
    if not IS_RERUN:
        for _d in by.values():
            if '_orig_libc' in _d:
                _d['libc'] = _d.pop('_orig_libc')
    CLEAN_AUDIT.update(sc_audit)

    # 1e) Write clean Stage 1+2 submission.csv
    rows_out = []
    for mid in ALL_MIDS:
        d = by.get(mid)
        if d is None or not int(d['ok'].sum()):
            rows_out.append('C')
            continue
        order = [j for j in np.argsort(-d['score'], kind='stable') if d['ok'][j]]
        cands, seen_k = [], set()
        if mid in ext_inj_smiles:
            eik, esm, _ = ext_inj_smiles[mid]
            cands.append(esm); seen_k.add(eik)
        for j in order:
            k = str(d['ident'][j])
            if k in seen_k:
                continue
            seen_k.add(k)
            cands.append(str(d['smiles'][j]))
            if len(cands) >= 25:
                break
        rows_out.append(';'.join(cands) if cands else 'C')
    sub_path = os.path.join(work, 'submission.csv')
    pd.DataFrame({'molecule_id': ALL_MIDS, 'smiles': rows_out}).to_csv(sub_path, index=False)

    # 2a) Clean inline post-processing (Dual-Mode Mass Sync + E180X synthetic demotion)
    tr_hits = sorted(glob.glob(inp + '/**/train.parquet', recursive=True),
                     key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    train_p = tr_hits[0] if tr_hits else None
    ec_hits = sorted(glob.glob(inp + '/**/extra_cands.parquet', recursive=True), key=len)
    ec_p = ec_hits[0] if ec_hits else None
    coco_iks = set()
    if ec_p:
        try:
            _ec = pd.read_parquet(ec_p, columns=['ik14', 'np'])
            coco_iks = set(_ec.loc[_ec['np'] > 0, 'ik14'].astype(str))
        except Exception:
            pass
    pp_audit = clean_postproc_inline(sub_path, TP_USE, train_p, coconut_iks=coco_iks)
    CLEAN_AUDIT.update(pp_audit)

    # 2b) Clean inline NPX (LightGBM NP-likeness trained on COCONUT extra_cands vs enveda-180; strictly protects Class-1 Rank-1!)
    _c1_mids = {m for m, d in by.items() if len(d['libc']) and float(np.nan_to_num(d['libc']).max()) >= 0.80}
    npx_audit = clean_npx_inline(sub_path, train_p, ec_p, n_train=(25000 if IS_RERUN else 5000), lam=0.25, skip_r1_mids=_c1_mids)
    CLEAN_AUDIT.update(npx_audit)

    CLEAN_AUDIT['stage12_s'] = round(time.monotonic() - t0, 1)
    print(f"[stage12] done in {CLEAN_AUDIT['stage12_s']}s | own_mols={len(by)}", flush=True)
    return by

CLEAN_BY = _run_clean_stage12()
