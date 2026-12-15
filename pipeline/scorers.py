# Spectral libraries, auxiliary scorers and postprocessing
# 1. clean_extlib_match: MassBank Harmonized + GNPS2 (strictly excluding ANY NIST rows!)
# 2. clean_scorer_rerank: Self-trained Apache-2.0 scorer trio (ours_v80 + scorer_hires + scorer_rich)
# 3. clean_postproc_inline: Dual-Mode Mass Sync + E180X synthetic demotion (100% inline from train.parquet + COCONUT)


def _flash_entropy(mz, it, noise=0.01):
    import numpy as np
    it = np.asarray(it, np.float64)
    if len(it) == 0:
        return 0.0
    mx = float(it.max())
    if mx <= 0.0:
        return 0.0
    sub = it[it >= noise * mx]
    if len(sub) == 0:
        return 0.0
    p = sub / sub.sum()
    p = p[p > 0.0]
    s = -float((p * np.log(p)).sum())
    if s < 3.0:
        w = (1.0 + s) / 4.0
        wi = sub ** w
        pw = wi / wi.sum()
        pw = pw[pw > 0.0]
        s = -float((pw * np.log(pw)).sum())
    return max(0.0, s)


def _spec_cos_and_ent(mza, ita, mzb, itb, tol=0.01):
    import numpy as np
    mza, ita = np.asarray(mza, np.float64), np.asarray(ita, np.float64)
    mzb, itb = np.asarray(mzb, np.float64), np.asarray(itb, np.float64)
    if len(mza) == 0 or len(mzb) == 0:
        return 0.0, 0.0
    mxa, mxb = float(ita.max()), float(itb.max())
    if mxa <= 0.0 or mxb <= 0.0:
        return 0.0, 0.0
    ma, mb = ita >= 0.01 * mxa, itb >= 0.01 * mxb
    mza, ita = mza[ma], ita[ma] / mxa
    mzb, itb = mzb[mb], itb[mb] / mxb
    if len(mza) == 0 or len(mzb) == 0:
        return 0.0, 0.0
    oa, ob = np.argsort(mza), np.argsort(mzb)
    mza, ita = mza[oa], ita[oa]
    mzb, itb = mzb[ob], itb[ob]
    # Fast two-pointer greedy match for both sqrt-cosine and entropy similarity
    na, nb = len(mza), len(mzb)
    i = j = matched = 0
    dot_sq = 0.0
    merged = []
    while i < na and j < nb:
        d = mza[i] - mzb[j]
        if abs(d) <= tol:
            dot_sq += np.sqrt(ita[i] * itb[j])
            merged.append(ita[i] + itb[j])
            matched += 1
            i += 1; j += 1
        elif d < 0:
            merged.append(ita[i]); i += 1
        else:
            merged.append(itb[j]); j += 1
    if matched == 0:
        return 0.0, 0.0
    while i < na:
        merged.append(ita[i]); i += 1
    while j < nb:
        merged.append(itb[j]); j += 1
    cos = float(dot_sq / (np.sqrt(ita.sum() * itb.sum()) + 1e-12))
    # Entropy similarity
    sa = _flash_entropy(mza, ita, 0.0)
    sb = _flash_entropy(mzb, itb, 0.0)
    sab = _flash_entropy(np.arange(len(merged)), np.asarray(merged, np.float64), 0.0)
    ent = float(max(0.0, min(1.0, 1.0 - (2.0 * sab - sa - sb) / np.log(4.0))))
    return cos, ent


def clean_extlib_match(te, roots, ppm=10.0):
    """Match test molecules against MassBank Harmonized + GNPS2 (STRICTLY 0% NIST!).
    Returns (matches_by_mid: mid -> {ik14: (sim, smiles)}, audit_dict).
    """
    import glob, os, time
    import numpy as np, pandas as pd
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    ad_delta = globals().get('OWN_ADDUCT_DELTA', {
        '[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
        '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013853, '[M-H]-': -1.007276,
        '[M-H2O-H]-': -19.017841, '[M+CH2O2-H]-': 44.998203, '[M+Cl]-': 34.969402,
    })

    def _find_opt(name):
        hits = []
        for r in roots:
            hits += glob.glob(os.path.join(r, '**', name), recursive=True)
        return sorted(hits, key=len)[0] if hits else None

    # Build query neutral-mass & spectra per molecule
    q_by_mid = {}
    for mid, g in te.groupby(te['molecule_id'].astype(str), sort=False):
        ms = [float(r.precursor_mz) - ad_delta[str(r.adduct)] for r in g.itertuples(index=False) if str(r.adduct) in ad_delta]
        if not ms:
            continue
        mass = float(np.median(ms))
        sps = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
                float(r.precursor_mz), str(r.adduct).endswith('+'))
               for r in g.itertuples(index=False)]
        q_by_mid[str(mid)] = (mass, sps)

    out = {m: {} for m in q_by_mid}
    audit = dict(ext_mbh_rows=0, ext_gnps_rows=0, ext_nist_dropped=0, ext_hits_ge80=0)

    def _upd(mid, ik14, smi, sim):
        if not ik14 or len(ik14) < 14 or not smi or sim < 0.30:
            return
        k = str(ik14)[:14]
        prev = out[mid].get(k)
        if prev is None or sim > prev[0]:
            out[mid][k] = (float(sim), str(smi))

    # 1) MassBank Harmonized (MassBank branch)
    mb_p = _find_opt('spectra.parquet')
    if mb_p:
        try:
            mb = pd.read_parquet(mb_p, columns=['smiles', 'inchikey', 'exact_mass', 'precursor_mz', 'adduct', 'ion_mode', 'mzs', 'intensities'])
            mb_mass = mb['exact_mass'].to_numpy(np.float64)
            ok = np.isfinite(mb_mass) & (mb_mass > 30.0) & mb['smiles'].notna() & mb['inchikey'].notna()
            mb = mb.loc[ok].reset_index(drop=True)
            mb_mass = mb['exact_mass'].to_numpy(np.float64)
            ord_m = np.argsort(mb_mass, kind='mergesort')
            mb_mass = mb_mass[ord_m]
            mb_pos = mb['ion_mode'].astype(str).str.lower().str.startswith('p').to_numpy()[ord_m]
            mb_ik = mb['inchikey'].astype(str).str[:14].to_numpy()[ord_m]
            mb_sm = mb['smiles'].astype(str).to_numpy()[ord_m]
            mb_mz = mb['mzs'].to_numpy()[ord_m]
            mb_it = mb['intensities'].to_numpy()[ord_m]
            audit['ext_mbh_rows'] = int(len(mb))
            for mid, (mass, sps) in q_by_mid.items():
                lo, hi = np.searchsorted(mb_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
                if hi <= lo:
                    continue
                qpos = {s[3] for s in sps}
                for j in range(lo, hi):
                    if mb_pos[j] not in qpos:
                        continue
                    rmz, rit = mb_mz[j], mb_it[j]
                    best_s = 0.0
                    for qmz, qit, _, is_p in sps:
                        if is_p != mb_pos[j]:
                            continue
                        c_, e_ = _spec_cos_and_ent(qmz, qit, rmz, rit)
                        s_ = max(c_, e_)
                        if s_ > best_s:
                            best_s = s_
                    if best_s >= 0.30:
                        _upd(mid, mb_ik[j], mb_sm[j], best_s)
        except Exception as e:
            audit['ext_mbh_err'] = f'{type(e).__name__}: {e}'

    # 2) GNPS2 / Multiplex ExtLib (EXPLICITLY DROPPING ALL NIST ROWS!)
    em_p = _find_opt('ext_meta.parquet')
    if em_p:
        try:
            edir = os.path.dirname(em_p)
            mz_p, in_p = os.path.join(edir, 'ext_mz.npy'), os.path.join(edir, 'ext_in.npy')
            if os.path.exists(mz_p) and os.path.exists(in_p):
                em = pd.read_parquet(em_p)
                nist_m = em['source_library'].astype(str).str.contains('nist', case=False, na=False) if 'source_library' in em.columns else np.zeros(len(em), bool)
                audit['ext_nist_dropped'] = int(nist_m.sum())
                keep_idx = np.flatnonzero(~nist_m.to_numpy(bool))
                em_k = em.iloc[keep_idx].reset_index(drop=True)
                em_ad = em_k['adduct'].astype(str).to_numpy()
                em_pmz = em_k['precursor_mz'].to_numpy(np.float64)
                em_nm = np.array([pm - ad_delta.get(ad, np.nan) for pm, ad in zip(em_pmz, em_ad)], dtype=np.float64)
                ok = np.isfinite(em_nm) & (em_nm > 30.0) & em_k['normalized_smiles'].notna() & em_k['inchikey14'].notna()
                ok_i = np.flatnonzero(ok)
                orig_row = keep_idx[ok_i]
                em_nm = em_nm[ok_i]
                ord_e = np.argsort(em_nm, kind='mergesort')
                em_nm = em_nm[ord_e]
                orig_row = orig_row[ord_e]
                em_pos = em_k['ionization_mode'].astype(str).str.lower().str.startswith('p').to_numpy()[ok_i][ord_e]
                em_ik = em_k['inchikey14'].astype(str).str[:14].to_numpy()[ok_i][ord_e]
                em_sm = em_k['normalized_smiles'].astype(str).to_numpy()[ok_i][ord_e]
                ext_mz = np.load(mz_p, mmap_mode='r')
                ext_in = np.load(in_p, mmap_mode='r')
                audit['ext_gnps_rows'] = int(len(em_nm))
                for mid, (mass, sps) in q_by_mid.items():
                    lo, hi = np.searchsorted(em_nm, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
                    if hi <= lo:
                        continue
                    qpos = {s[3] for s in sps}
                    for j in range(lo, hi):
                        if em_pos[j] not in qpos:
                            continue
                        rr = int(orig_row[j])
                        rmz = np.asarray(ext_mz[rr], np.float64)
                        rit = np.asarray(ext_in[rr], np.float64)
                        nz = (rmz > 0.0) & (rit > 0.0)
                        if not nz.any():
                            continue
                        rmz = rmz[nz]
                        rit = (rit[nz] ** 2)   # ext_in is stored as sqrt(intensity/max)
                        best_s = 0.0
                        for qmz, qit, _, is_p in sps:
                            if is_p != em_pos[j]:
                                continue
                            c_, e_ = _spec_cos_and_ent(qmz, qit, rmz, rit)
                            s_ = max(c_, e_)
                            if s_ > best_s:
                                best_s = s_
                        if best_s >= 0.30:
                            _upd(mid, em_ik[j], em_sm[j], best_s)
        except Exception as e:
            audit['ext_gnps_err'] = f'{type(e).__name__}: {e}'

    audit['ext_hits_ge80'] = sum(1 for v in out.values() if v and max(x[0] for x in v.values()) >= 0.80)
    audit['ext_s'] = round(time.monotonic() - t0, 1)
    print(f"[clean_extlib] mbh={audit['ext_mbh_rows']} gnps={audit['ext_gnps_rows']} nist_dropped={audit['ext_nist_dropped']} hits>=0.80={audit['ext_hits_ge80']} in {audit['ext_s']}s", flush=True)
    return out, audit


def clean_scorer_rerank(by, te, roots, dev='cuda', top_k=60, w_scorer=0.15):
    """Rerank Top-K candidates of non-Class-1 molecules with our 3 self-trained Apache-2.0 scorers (v80 + hires + rich)."""
    import concurrent.futures, glob, importlib.util, json, os, time
    import numpy as np, torch
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    audit = dict(scorers_loaded=[], scorer_mols=0, scorer_s=0.0)

    # Locate our clean scorers directory (v80, hires, rich)
    sdirs = {}
    for nm in ('v80', 'hires', 'rich'):
        hits = []
        for r in roots:
            hits += glob.glob(os.path.join(r, '**', nm, 'final_model.pt'), recursive=True)
        # Prefer casmi26-clean-scorers or local artifacts/kaggle_clean_scorers
        hits.sort(key=lambda p: ('clean-scorers' not in p.lower() and 'clean_scorers' not in p.lower(), len(p)))
        if hits:
            sdirs[nm] = os.path.dirname(hits[0])
    if not sdirs:
        print('[clean_scorers] no clean scorer checkpoints found; skipped.', flush=True)
        return audit

    def _load_mod(path, name):
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m

    scorers = {}
    for nm, sdir in sdirs.items():
        try:
            cfg_p = os.path.join(sdir, 'config_used.json')
            if not os.path.exists(cfg_p):
                cfg_p = os.path.join(sdir, 'config.json')
            cfg = json.loads(open(cfg_p, encoding='utf-8').read())
            mmod = _load_mod(os.path.join(sdir, 'model.py'), f'_cs_mod_{nm}')
            fmod = _load_mod(os.path.join(sdir, 'features.py'), f'_cs_feat_{nm}')
            net = mmod.SpectrumCandidateModel(cfg).to(dev)
            ck = torch.load(os.path.join(sdir, 'final_model.pt'), map_location=dev, weights_only=True)
            net.load_state_dict(ck['state_dict'])
            net.eval()
            scorers[nm] = (net, cfg, fmod)
            audit['scorers_loaded'].append(nm)
        except Exception as e:
            audit[f'scorer_{nm}_err'] = f'{type(e).__name__}: {e}'
    if not scorers:
        return audit

    # Collect unique Top-K SMILES across all non-Class-1 molecules for 1x batched FP computation
    feat_fp = scorers['rich'][2] if 'rich' in scorers else next(iter(scorers.values()))[2]
    max_bits = max(int(cfg.get('fp_bits', 2048)) for _, cfg, _ in scorers.values())
    mol_top = {}
    uniq_smis = set()
    for mid, d in by.items():
        if len(d['libc']) and float(np.nan_to_num(d['libc']).max()) >= 0.85:
            continue
        order = [j for j in np.argsort(-d['score'], kind='stable') if d['ok'][j]][:top_k]
        if len(order) < 3:
            continue
        mol_top[mid] = np.asarray(order, dtype=np.int64)
        for j in order:
            uniq_smis.add(str(d['smiles'][j]))
    uniq_list = list(uniq_smis)

    def _one_fp(s):
        try:
            return feat_fp.structure(s, max_bits)[-1]
        except Exception:
            return None

    nw = min(4, os.cpu_count() or 1)
    if nw >= 2 and len(uniq_list) >= 32:
        with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
            vals = list(ex.map(_one_fp, uniq_list))
    else:
        vals = [_one_fp(s) for s in uniq_list]
    fmap = dict(zip(uniq_list, vals))

    te_by = {str(m): g for m, g in te.groupby(te['molecule_id'].astype(str), sort=False)}
    def _zc(a):
        a = np.asarray(a, np.float64); g = np.isfinite(a)
        if g.sum() < max(3, len(a) // 2): return None
        f = np.where(g, a, a[g].min()); sd = float(f.std())
        return (f - float(f.mean())) / (sd + 1e-9) if sd > 1e-9 else None

    with torch.inference_mode():
        for mid, top_idx in mol_top.items():
            gsp = te_by.get(mid)
            if gsp is None:
                continue
            d = by[mid]
            smis = [str(d['smiles'][j]) for j in top_idx]
            ok_i = [j for j, s in enumerate(smis) if fmap.get(s) is not None]
            if len(ok_i) < 3:
                continue
            F_all = torch.from_numpy(np.stack([fmap[smis[j]] for j in ok_i]).astype(np.float32)).to(dev)
            z_parts = []
            for nm, (net, cfg, fmod) in scorers.items():
                nb = int(cfg.get('fp_bits', 2048))
                mpk = int(cfg.get('max_peaks', 96))
                recs = []
                for rw in gsp.head(8).itertuples(index=False):
                    try:
                        pk, n_ = fmod.peaks(rw.ms2_mzs, rw.ms2_normalized_intensities, float(rw.precursor_mz), mpk)
                        if n_ < 3: continue
                        im = 'positive' if str(rw.adduct).endswith('+') else 'negative'
                        ce = getattr(rw, 'collision_energy_ev', None)
                        mt, ad = fmod.metadata(float(rw.precursor_mz), str(rw.adduct), im, ce)
                        recs.append((pk, n_, mt, ad))
                    except Exception:
                        continue
                if not recs:
                    continue
                pk_t = torch.from_numpy(np.stack([r[0] for r in recs])).to(dev)
                ln_t = torch.tensor([r[1] for r in recs], dtype=torch.long, device=dev)
                mt_t = torch.from_numpy(np.stack([r[2] for r in recs])).to(dev)
                ad_t = torch.tensor([r[3] for r in recs], dtype=torch.long, device=dev)
                Z, P = net.encode_spectra(pk_t, ln_t, mt_t, ad_t)
                F_use = F_all[:, :nb]
                M = net.encode_molecules(F_use)
                comb = (Z @ M.T) / float(cfg['temperature']) + float(cfg['fp_score_weight']) * (P @ F_use.T) / float(nb)
                raw = np.full(len(top_idx), np.nan, np.float64)
                raw[ok_i] = comb.mean(dim=0).float().cpu().numpy()
                zz = _zc(raw)
                if zz is not None:
                    z_parts.append(zz)
            if z_parts:
                z_avg = np.mean(z_parts, axis=0)
                sc = np.array(d['score'], dtype=np.float64)
                # Preserve Top-40 TwoStage +1e3 offset if present: apply inside top_idx proportionally
                sc[top_idx] = sc[top_idx] + float(w_scorer) * z_avg
                d['score'] = sc
                audit['scorer_mols'] += 1

    del scorers
    if str(dev).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.empty_cache()
    audit['scorer_s'] = round(time.monotonic() - t0, 1)
    print(f"[clean_scorers] loaded={audit['scorers_loaded']} mols={audit['scorer_mols']} in {audit['scorer_s']}s", flush=True)
    return audit


def clean_postproc_inline(sub_path, test_path, train_path, coconut_iks=None):
    """100% inline clean post-processing on submission.csv:
      1) Dual-Mode Consensus Neutral Mass Synchronization (Ranks 2-25, Rank-1 protected)
      2) E180X synthetic train-only non-NP demotion (Ranks 2-25, Rank-1 protected)
    """
    import time
    import numpy as np, pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    te = pd.read_parquet(test_path, columns=['molecule_id', 'adduct', 'precursor_mz'])
    audit = dict(ds_mols=0, ds_demoted=0, e180x_tierA=0, e180x_moved=0)

    # 1) Dual-Mode Consensus Neutral Mass Sync
    H_MASS = 1.007276466812
    TIMSTOF_SCALE = 1.0 + 1.5e-6
    dual_nm = {}
    for mid, g in te.assign(_m=te['molecule_id'].astype(str)).groupby('_m', sort=False):
        ads = g['adduct'].astype(str)
        pos = g.loc[ads == '[M+H]+', 'precursor_mz'].to_numpy(float)
        neg = g.loc[ads == '[M-H]-', 'precursor_mz'].to_numpy(float)
        if len(pos) and len(neg):
            nm_p = (float(np.median(pos)) - H_MASS) * TIMSTOF_SCALE
            nm_n = (float(np.median(neg)) + H_MASS) * TIMSTOF_SCALE
            avg = 0.5 * (nm_p + nm_n)
            if avg > 0.0 and abs(nm_p - nm_n) / avg * 1e6 <= 25.0:
                dual_nm[str(mid)] = avg

    m_cache, ik_cache = {}, {}
    def _em(s):
        if s not in m_cache:
            m = Chem.MolFromSmiles(s)
            m_cache[s] = float(Descriptors.ExactMolWt(m)) if m is not None else 0.0
            ik_cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else ''
        return m_cache[s]
    def _ik(s):
        if s not in ik_cache:
            _em(s)
        return ik_cache[s]

    # 2) Clean E180X synthetic Enveda-180 tier A (inline from train.parquet minus COCONUT)
    tier_a = set()
    if train_path:
        try:
            tr = pd.read_parquet(train_path, columns=['inchikey14', 'ingest_lib']).drop_duplicates()
            e180 = set(tr.loc[tr['ingest_lib'].astype(str) == 'enveda-180', 'inchikey14'].dropna().astype(str))
            coco = set(coconut_iks or ())
            tier_a = e180 - coco
            audit['e180x_tierA'] = len(tier_a)
        except Exception as e:
            audit['e180x_err'] = f'{type(e).__name__}: {e}'

    out_rows = []
    for mid, sstr in zip(sub['molecule_id'].astype(str), sub['smiles']):
        cands = [x for x in sstr.split(';') if x][:25]
        if len(cands) > 2:
            leader, rest = cands[0], cands[1:]
            # Dual-mode sync on Ranks 2-25
            if mid in dual_nm:
                tgt = dual_nm[mid]
                kp, dm = [], []
                for c in rest:
                    cm = _em(c)
                    if cm > 0.0 and abs(cm - tgt) / tgt * 1e6 > 3.0:
                        dm.append(c)
                    else:
                        kp.append(c)
                if dm:
                    audit['ds_mols'] += 1
                    audit['ds_demoted'] += len(dm)
                    rest = kp + dm
            # E180X demotion on Ranks 2-25
            if tier_a:
                kp2 = [c for c in rest if _ik(c) not in tier_a]
                dm2 = [c for c in rest if _ik(c) in tier_a]
                if dm2 and (kp2 + dm2) != rest:
                    audit['e180x_moved'] += len(dm2)
                    rest = kp2 + dm2
            cands = ([leader] + rest)[:25]
        out_rows.append(';'.join(cands) if cands else 'C')

    sub['smiles'] = out_rows
    sub.to_csv(sub_path, index=False)
    audit['postproc_s'] = round(time.monotonic() - t0, 1)
    print(f"[clean_postproc] dual_sync={audit['ds_mols']} ({audit['ds_demoted']} demoted) | e180x_tierA={audit['e180x_tierA']} ({audit['e180x_moved']} moved) in {audit['postproc_s']}s", flush=True)
    return audit


def clean_npx_inline(sub_path, train_path, extra_cands_path, n_train=25000, lam=0.35, gamma=1.5, rank1=True, skip_r1_mids=None, seed=0):
    """100% clean inline Natural-Product Likeness reranker (COCONUT extra_cands.parquet vs enveda-180 train.parquet).
    Zero natural_products.parquet, zero pool_meta.parquet, zero NIST. Includes held-out AUC + enveda-np-examples gate.
    """
    import math, time
    import numpy as np, pandas as pd
    import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
    from sklearn.metrics import roc_auc_score
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    audit = dict(npx_status='init', npx_auc=0.0, npx_gate_ok=False, npx_changed=0, npx_top1=0)
    if not train_path or not extra_cands_path:
        audit['npx_status'] = 'skipped: missing train or extra_cands'
        return audit
    try:
        ec = pd.read_parquet(extra_cands_path, columns=['ik14', 'smiles', 'np'])
        nat = ec.loc[ec['np'] > 0, ['ik14', 'smiles']].dropna().drop_duplicates('ik14')
        tbl = pq.read_table(train_path, columns=['ingest_lib', 'inchikey14', 'normalized_smiles'])
        tbl = tbl.filter(pc.is_in(tbl['ingest_lib'], value_set=pa.array(['enveda-180', 'enveda-np-examples'])))
        tr = tbl.to_pandas().drop_duplicates(['ingest_lib', 'inchikey14'])
        nat_set = set(nat['ik14'].astype(str))
        syn = tr[(tr['ingest_lib'] == 'enveda-180') & ~tr['inchikey14'].astype(str).isin(nat_set)]
        ex = tr[tr['ingest_lib'] == 'enveda-np-examples']
        ex_set = set(ex['inchikey14'].astype(str))
        nat = nat[~nat['ik14'].astype(str).isin(ex_set)]

        pos = nat.sample(min(n_train + 2000, len(nat)), random_state=seed)['smiles'].tolist()
        neg = syn.sample(min(n_train + 2000, len(syn)), random_state=seed)['normalized_smiles'].tolist()

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
        halogens = {'F', 'Cl', 'Br', 'I'}
        def _feats(smi):
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    return None
                Chem.RemoveStereochemistry(mol)
                atoms = [a.GetSymbol() for a in mol.GetAtoms()]
                heavy = max(1, mol.GetNumHeavyAtoms())
                n_c = atoms.count('C')
                desc = [
                    Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
                    rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol),
                    rdMolDescriptors.CalcNumAromaticRings(mol), rdMolDescriptors.CalcNumAliphaticRings(mol),
                    rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
                    rdMolDescriptors.CalcNumAmideBonds(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
                    heavy, atoms.count('N') / heavy, atoms.count('O') / heavy, atoms.count('S'),
                    sum(a in halogens for a in atoms), atoms.count('O') / max(1, n_c), atoms.count('N') / max(1, n_c),
                    len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)),
                ]
                fp = np.asarray(gen.GetCountFingerprintAsNumPy(mol), dtype=np.float32)
                return np.concatenate([fp, np.asarray(desc, dtype=np.float32)])
            except Exception:
                return None

        X, y = [], []
        for lab, grp in ((1, pos), (0, neg)):
            for s in grp:
                f = _feats(s)
                if f is not None:
                    X.append(f); y.append(lab)
        X, y = np.stack(X), np.asarray(y)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(y))
        X, y = X[perm], y[perm]
        hold = min(4000, len(y) // 5)
        min_leaf = min(40, max(1, (len(y) - hold) // 8))
        try:
            import lightgbm as lgb
            model = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=min_leaf,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=seed, n_jobs=4, verbose=-1,
            ).fit(X[hold:], y[hold:])
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier
            model = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=min_leaf, random_state=seed,
            ).fit(X[hold:], y[hold:])

        auc = float(roc_auc_score(y[:hold], model.predict_proba(X[:hold])[:, 1]))
        exf = [f for f in (_feats(s) for s in ex['normalized_smiles']) if f is not None]
        ex_p = model.predict_proba(np.stack(exf))[:, 1] if exf else np.array([])
        med_p = float(np.median(ex_p)) if len(ex_p) else 0.0
        gate_ok = bool(auc >= 0.90 and len(ex_p) >= 50 and med_p >= 0.60)
        audit.update(npx_auc=round(auc, 4), npx_ex_med=round(med_p, 3), npx_gate_ok=gate_ok)
        if not gate_ok:
            audit['npx_status'] = 'gate_failed'
            return audit

        table = nat_set | ex_set
        sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        lists = {str(m): [x for x in str(s).split(';') if x] for m, s in zip(sub['molecule_id'], sub['smiles'])}
        uniq = sorted({s for c in lists.values() for s in c})
        fmap = {s: _feats(s) for s in uniq}
        ok_s = [s for s in uniq if fmap[s] is not None]
        pmap = dict(zip(ok_s, model.predict_proba(np.stack([fmap[s] for s in ok_s]))[:, 1])) if ok_s else {}
        ik_cache = {}
        def _ik(s):
            if s not in ik_cache:
                m = Chem.MolFromSmiles(s)
                ik_cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else ''
            return ik_cache[s]
        def _logit(x):
            if x is None: return 0.0
            x = min(max(float(x), 1e-6), 1.0 - 1e-6)
            return max(-4.0, min(4.0, math.log(x / (1.0 - x))))

        skip_r1 = set(skip_r1_mids or ())
        changed = top1 = 0
        out_rows = []
        for mid in sub['molecule_id'].astype(str):
            cands = lists[mid]
            if len(cands) >= 2:
                ps = [pmap.get(s) for s in cands]
                tab = [_ik(s) in table for s in cands]
                order = list(range(len(cands)))
                if rank1 and (mid not in skip_r1) and ps[0] is not None and float(ps[0]) < 0.02 and not tab[0]:
                    alt = [i for i in range(1, min(5, len(cands))) if tab[i] and ps[i] is not None and float(ps[i]) > 0.60]
                    if alt:
                        j = alt[0]
                        order = [j, 0] + [i for i in range(1, len(cands)) if i != j]
                head, rest = order[0], order[1:]
                rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * _logit(ps[i])), i))
                new_c = [cands[head]] + [cands[i] for i in rest]
                if new_c != cands:
                    changed += 1
                if new_c[0] != cands[0]:
                    top1 += 1
                cands = new_c
            out_rows.append(';'.join(cands) if cands else 'C')
        if changed:
            sub['smiles'] = out_rows
            sub.to_csv(sub_path, index=False)
        audit.update(npx_status='applied', npx_changed=changed, npx_top1=top1)
    except Exception as e:
        audit.update(npx_status='failed_closed', npx_err=f'{type(e).__name__}: {e}')
    audit['npx_s'] = round(time.monotonic() - t0, 1)
    print(f"[clean_npx] status={audit['npx_status']} auc={audit['npx_auc']} ex_med={audit.get('npx_ex_med')} changed={audit['npx_changed']} top1={audit['npx_top1']} in {audit['npx_s']}s", flush=True)
    return audit
