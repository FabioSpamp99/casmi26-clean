# Mass-window retrieval and candidate ranking
# For every test molecule:
#   candidates = every PubChem-tier structure within PPM of the measured neutral mass, plus training
#                molecules and COCONUT structures of that mass that the tier lacks
#   score      = z(contrastive spectrum<->structure model, two models averaged)
#                + W_DOC * documentation (ln(1+substances) + ln(1+PubMed ids), from the tier)
#                + W_NP  * [flagged as a natural product: COCONUT / LOTUS / NPAtlas]
#                + B * max(0, library cosine - T) / (1 - T)     (best cosine against that structure's training spectra)
#                + W_SIM * z(fragment simulator) on the SIM_TOP best candidates (optional)
# The 25 best distinct structures (InChIKey-14) are the answer. Constants were set on held-out training molecules.

OWN_ADDUCT_DELTA = {'[M+H]+': 1.007276, '[M+NH4]+': 18.033823, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
                    '[M-H2O+H]+': -17.003289, '[M-2H2O+H]+': -35.013853, '[M-H]-': -1.007276,
                    '[M-H2O-H]-': -19.017841, '[M+CH2O2-H]-': 44.998203, '[M+Cl]-': 34.969402}


def _own_find(roots, name):
    import glob, os
    hits = []
    for r in roots:
        hits += glob.glob(os.path.join(r, '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]


def _own_merge_peaks(pairs, mz_tol=0.005):
    """Merge multi-energy spectra of one polarity into one peak list (max intensity per near-duplicate m/z)."""
    import numpy as np
    mzs, its = [], []
    for mz, it in pairs:
        mz = np.asarray(mz, dtype=np.float64)
        it = np.asarray(it, dtype=np.float64)
        if len(mz) == 0 or it.max() <= 0:
            continue
        mzs.append(mz); its.append(it / it.max())
    if not mzs:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    mz = np.concatenate(mzs); it = np.concatenate(its)
    o = np.argsort(mz, kind='mergesort'); mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool); last = 0
    for j in range(1, len(mz)):
        if mz[j] - mz[last] < mz_tol:
            if it[j] >= it[last]:
                keep[last] = False; last = j
            else:
                keep[j] = False
        else:
            last = j
    return mz[keep], it[keep]


def _own_score_q(emb, qv, tau=0.10):
    """Score unit candidate embeddings (N, d) against query vector (d,) or multi-view matrix (K, d) via softmax-LSE."""
    import numpy as np, torch
    qt = torch.from_numpy(np.asarray(qv, dtype=np.float32)).to(emb.device)
    if qt.ndim == 1:
        return emb @ qt
    M = emb @ qt.T
    w = torch.softmax(M / float(tau), dim=1)
    return (M * w).sum(dim=1)


def _own_embed_queries(te, nets, dev, USE_LSE=False):
    """molecule_id -> list (one per model) of mean unit embeddings (or multi-view [singles+merged] matrices if USE_LSE)."""
    import numpy as np, torch
    import torch.nn.functional as F
    ADDUCTS = list(OWN_ADDUCT_DELTA)
    BIN, MAX_MZ, TOP_N, MIN_INT = 0.1, 1000.0, 128, 0.001
    NB = int(MAX_MZ / BIN)
    DIM = 2 * NB + len(ADDUCTS)
    def _feat(mz_a, it_a, pmz_f, ad_s):
        mz = np.asarray(mz_a, dtype=np.float64)
        it = np.asarray(it_a, dtype=np.float64)
        keep = it >= MIN_INT
        mz, it = mz[keep], it[keep]
        if len(mz) > TOP_N:
            sel = np.sort(np.argsort(-it, kind='stable')[:TOP_N])
            mz, it = mz[sel], it[sel]
        mz_t = torch.from_numpy(mz.astype(np.float32))
        w = torch.sqrt(torch.from_numpy(it.astype(np.float16).astype(np.float32)))
        pmz = torch.tensor(float(pmz_f), dtype=torch.float32)
        x = torch.zeros(DIM)
        ok = mz_t < MAX_MZ
        x.index_put_(((mz_t[ok] / BIN).long(),), w[ok], accumulate=True)
        loss = pmz - mz_t
        ok = (loss > 0.5) & (loss < MAX_MZ)
        x.index_put_((NB + (loss[ok] / BIN).long(),), w[ok], accumulate=True)
        if ad_s in ADDUCTS:
            x[2 * NB + ADDUCTS.index(ad_s)] = 1.0
        return x
    mids, rows = [], []
    by_mol_raw = {} if USE_LSE else None
    for r in te.itertuples(index=False):
        mid_s = str(r.molecule_id)
        ad_s = str(r.adduct)
        mids.append(mid_s)
        rows.append(_feat(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, ad_s))
        if USE_LSE:
            by_mol_raw.setdefault(mid_s, []).append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), ad_s))
    if USE_LSE:
        for mid_s, sps in by_mol_raw.items():
            for pol in ('+', '-'):
                sub_s = [s for s in sps if s[3].endswith(pol)]
                if len(sub_s) < 2:
                    continue
                mm, ii = _own_merge_peaks([(s[0], s[1]) for s in sub_s])
                if len(mm) == 0:
                    continue
                pmz_m = float(np.median([s[2] for s in sub_s]))
                ads_m = [s[3] for s in sub_s]
                ad_m = max(ads_m, key=ads_m.count)
                mids.append(mid_s)
                rows.append(_feat(mm, ii, pmz_m, ad_m))
    X = torch.stack(rows)
    with torch.no_grad():
        embs = [torch.cat([F.normalize(head(trunk(X[s:s + 256].to(dev))), dim=1).cpu() for s in range(0, len(X), 256)]).numpy()
                for trunk, head, _ in nets]
    idx = {}
    for i, m in enumerate(mids):
        idx.setdefault(m, []).append(i)
    if USE_LSE:
        return {m: [e[ii] for e in embs] for m, ii in idx.items()}
    return {m: [e[ii].mean(0) for e in embs] for m, ii in idx.items()}


def _own_load(paths, dev):
    import torch, torch.nn as nn
    nets = []
    for p in paths:
        sd = torch.load(p, map_location=dev)
        d, dim, nbits = sd['spec_head.weight'].shape[0], sd['trunk.0.weight'].shape[1], sd['mol.0.weight'].shape[1]
        trunk = nn.Sequential(nn.Linear(dim, 2048), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2048, 2048), nn.ReLU(), nn.Dropout(0.2))
        head = nn.Linear(2048, d)
        mol = nn.Sequential(nn.Linear(nbits, 2048), nn.ReLU(), nn.Linear(2048, d))
        trunk.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith('trunk.')})
        head.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith('spec_head.')})
        mol.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('mol.')})
        nets.append(tuple(m.to(dev).eval() for m in (trunk, head, mol)))
    return nets


def _own_matrix(specs, binw=0.02, top=1300.0):
    """Unit-norm sparse rows [spectra, bins] from (mz, sqrt-intensity) pairs."""
    import numpy as np
    from scipy import sparse
    n = len(specs)
    if n == 0 or sum(len(m) for m, _ in specs) == 0:
        return sparse.csr_matrix((n, int(top / binw) + 2))
    r = np.concatenate([np.full(len(m), i) for i, (m, _) in enumerate(specs)])
    c = np.concatenate([np.round(m / binw).astype(np.int64) for m, _ in specs])
    v = np.concatenate([w for _, w in specs])
    m = sparse.csr_matrix((v, (r, c)), shape=(n, int(top / binw) + 2))
    m.sum_duplicates()
    norm = np.sqrt(m.multiply(m).sum(1)).A1
    return sparse.diags(1 / np.maximum(norm, 1e-12)) @ m


def _own_analog_matrix(owner, mz, inten, pmz, n, binw=0.02, top=1300.0):
    """Unit-norm sparse rows [fragment bins | neutral-loss bins]; weights = sqrt(intensity). owner: spectrum index of each peak."""
    import numpy as np
    from scipy import sparse
    nb = int(top / binw) + 2
    mz, w = np.asarray(mz, np.float64), np.asarray(inten, np.float32)
    loss = np.asarray(pmz, np.float64)[owner] - mz
    k = (w >= 0.01) & (loss > 1.5) & (mz < top) & (loss < top)
    owner, mz, w, loss = owner[k], mz[k], np.sqrt(w[k]), loss[k]
    m = sparse.csr_matrix((np.r_[w, w], (np.r_[owner, owner], np.r_[np.round(mz / binw), nb + np.round(loss / binw)].astype(np.int64))),
                          shape=(n, 2 * nb), dtype=np.float32)
    m.sum_duplicates()
    norm = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
    return sparse.diags((1 / np.maximum(norm, 1e-9)).astype(np.float32)) @ m


def _own_rank_features(d):
    """Features of the learned ranker for ONE molecule's shortlist (rows = candidates).
    Needs: first, z, z0, z1, doc, d_s, d_p, is_np, sim, n_cand, n_np, mass, n_spec, smiles. Used both to train and to predict."""
    import numpy as np, pandas as pd
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    n = len(d['smiles'])
    F = pd.DataFrame(index=np.arange(n))
    for c in ('z', 'z0', 'z1', 'doc', 'd_s', 'd_p', 'is_np', 'sim', 'first', 'n_cand', 'n_np', 'mass', 'n_spec'):
        F[c] = np.asarray(d[c], np.float64)
    F['pos'] = np.argsort(np.argsort(-F['first'].to_numpy(), kind='stable'), kind='stable').astype(np.float64)
    for c in ('z', 'z0', 'z1', 'doc', 'sim', 'first'):
        x = F[c].to_numpy().copy()
        x = np.where(np.isnan(x), np.nanmin(x) if np.isfinite(x).any() else 0.0, x)
        F[c + '_z'] = (x - x.mean()) / max(x.std(), 1e-6)
        F[c + '_r'] = np.argsort(np.argsort(-x, kind='stable'), kind='stable') / n
    F['doc_max'] = F['doc'].max()
    F['sim_max'] = np.nanmax(F['sim'].to_numpy()) if np.isfinite(F['sim'].to_numpy()).any() else np.nan
    F['z_max'] = F['z'].max()
    D = np.full((n, 6), np.nan)
    for i, s in enumerate(d['smiles']):
        try:
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                D[i] = (m.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcFractionCSP3(m), rdMolDescriptors.CalcNumHBD(m),
                        sum(a.GetAtomicNum() not in (1, 6, 7, 8) for a in m.GetAtoms()), sum(a.GetFormalCharge() != 0 for a in m.GetAtoms()))
        except Exception:
            pass
    for i, c in enumerate(('heavy', 'rings', 'fsp3', 'hbd', 'odd_atoms', 'charged')):
        F[c] = D[:, i]
    return F


def own_run(roots=('/kaggle/input',), work='/kaggle/working', test_path=None, out_name='submission.csv', dev=None,
            PPM=10.0, W_MODEL=1.0, W_DOC=0.25, W_NP=2.0, B=6.0, T=0.8, MAX_REF=40, limit=None, verbose=True, dump=None,
            W_SIM=0.0, SIM_TOP=100, SIM_SPEC=6, SIM_NAME='fragnet_big.pt', OWN_V2B=False, OWN_V2C=False, OWN_V3=False, OWN_V3B=False, OWN_TS_K=0,
            MODELS=('full_nce', 'full_dec'), TEST_NAME='test.parquet', table=None, TABLE_TOP=300,
            RANKER=None, W_RANK=1.5,
            GEN=False, GEN_K=20, GEN_BONUS=0.0, GEN_CAP=150, GEN_PER=4, GEN_VOCAB=30000, DEADLINE_H=8.65, USE_LSE=False, RICH_POP=False):
    import os, sys, time
    import numpy as np, pandas as pd, torch
    import torch.nn.functional as F
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    t0 = time.monotonic()
    roots = list(roots)
    if test_path is None:
        test_path = _own_find(roots, TEST_NAME)
    import pyarrow.parquet as pq
    cols = ['molecule_id', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
    if 'collision_energy_ev' in pq.ParquetFile(test_path).schema_arrow.names:   # used by the simulators trained with collision energy
        cols.append('collision_energy_ev')
    te = pd.read_parquet(test_path, columns=cols)
    te['molecule_id'] = te.molecule_id.astype(str)
    mids = list(dict.fromkeys(te.molecule_id))
    if limit:
        mids = mids[:limit]
        te = te[te.molecule_id.isin(set(mids))]

    ranker = None
    if RANKER:   # learned ranker (LightGBM) replacing the fixed-weight sum inside the simulator shortlist
        import lightgbm as lgb
        ranker = lgb.Booster(model_file=_own_find(roots, RANKER))
        rank_cols = ranker.feature_name()
    # ---- resources
    pc = {n: np.load(_own_find(roots, f'pc_{n}.npy'), mmap_mode='r') for n in ('mass', 'ik14', 'lsid', 'lpmid', 'np', 'off', 'smiles')}
    pc_rich = {}
    pc_supps = []
    if RICH_POP:
        for _rn in ('lotus_refs', 'lsynonyms', 'lmesh', 'src_mask'):
            try:
                pc_rich[_rn] = np.load(_own_find(roots, f'pc_{_rn}.npy'), mmap_mode='r')
            except FileNotFoundError:
                pass
        for _pfx in ('delta', 'growth'):
            try:
                _sd = {n: np.load(_own_find(roots, f'{_pfx}_pc_{n}.npy'), mmap_mode='r')
                       for n in ('mass', 'ik14', 'lsid', 'lpmid', 'np', 'off', 'smiles')}
                for _rn in ('lotus_refs', 'lsynonyms', 'src_mask', 'src_observed'):
                    try:
                        _sd[_rn] = np.load(_own_find(roots, f'{_pfx}_pc_{_rn}.npy'), mmap_mode='r')
                    except FileNotFoundError:
                        pass
                pc_supps.append((_pfx, _sd))
            except FileNotFoundError:
                pass
        if verbose:
            print(f'[own] RICH_POP enabled: extra_arrays={sorted(pc_rich.keys())} supplements={[p for p, _ in pc_supps]}', flush=True)
    off_s = np.load(_own_find(roots, 'offsets.npy'), mmap_mode='r')
    lib_dir = os.path.dirname(_own_find(roots, 'lib_meta.parquet'))
    s_mz = np.memmap(os.path.join(lib_dir, 'mz.f32'), dtype=np.float32, mode='r')
    s_in = np.memmap(os.path.join(lib_dir, 'inten.f16'), dtype=np.float16, mode='r')
    s_off = np.load(os.path.join(lib_dir, 'offsets.npy'))
    lib = pd.read_parquet(os.path.join(lib_dir, 'lib_meta.parquet'))
    l_mass, l_row, l_ik, l_pmz, l_pos = (lib[c].to_numpy() for c in ('mass', 'row_id', 'ik14', 'precursor_mz', 'pos'))
    extra = pd.read_parquet(os.path.join(lib_dir, 'extra_cands.parquet'))
    e_mass, e_ik, e_smi, e_np = (extra[c].to_numpy() for c in ('mass', 'ik14', 'smiles', 'np'))
    dev = dev or ('cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu')
    nets = _own_load([_own_find(roots, f'{n}.pt') for n in MODELS], dev)
    Q = _own_embed_queries(te, nets, dev, USE_LSE=USE_LSE)
    simnet = None
    _sim_fn = None
    _ts_v3 = None
    _ts_v3b = None
    if W_SIM > 0:   # fragment simulator: reranks the SIM_TOP best candidates (graph network over the pieces of each candidate)
        if OWN_V2B:
            _sp_sim = _own_find(roots, SIM_NAME)
            _sn_b = globals()['load_fragnet_v2b_beside'](_sp_sim, dev)
            if int(OWN_TS_K) > 0 and OWN_V3 and 'load_fragnet_v3_beside' in globals():
                simnet = _sn_b
                _ts_v3 = globals()['load_fragnet_v3_beside'](_sp_sim, dev)
                if OWN_V3B and 'load_fragnet_v3b_beside' in globals():
                    _ts_v3b = globals()['load_fragnet_v3b_beside'](_sp_sim, dev)
            elif OWN_V3 and 'load_fragnet_v3_beside' in globals():
                _sn_3 = globals()['load_fragnet_v3_beside'](_sp_sim, dev)
                simnet = dict(b=_sn_b, v3=_sn_3, w3=0.50)
            elif OWN_V2C and 'load_fragnet_v2c_beside' in globals():
                _sn_c = globals()['load_fragnet_v2c_beside'](_sp_sim, dev)
                simnet = (_sn_b, _sn_c, 0.30)
            else:
                simnet = _sn_b
            _sim_fn = globals()['fragnet_v2b_only_scores']
        else:
            try:
                from casmi.fragnet import load_fragnet, fragnet_scores
            except ImportError:
                load_fragnet, fragnet_scores = globals()['load_fragnet'], globals()['fragnet_scores']
            simnet = load_fragnet(_own_find(roots, SIM_NAME), dev)
            _sim_fn = fragnet_scores
    agen = None
    if GEN:   # class 3: new structures built by one modification of the spectral relatives found in the training spectra
        try:
            try:
                from casmi.analoggen import AnalogGenerator, build_vocab
            except ImportError:
                AnalogGenerator, build_vocab = globals()['AnalogGenerator'], globals()['build_vocab']
            from scipy import sparse
            rs = np.random.RandomState(0)
            sub_l = lib.iloc[rs.permutation(len(lib))]
            sub_l = sub_l[sub_l.groupby(['ik14', 'pos']).cumcount() < GEN_PER]
            a_code, a_name = pd.factorize(sub_l.ik14)
            a_lib = {}
            for pol in (True, False):
                kk = np.flatnonzero(sub_l.pos.to_numpy() == pol)
                rows_l, pmz_l = sub_l.row_id.to_numpy()[kk], sub_l.precursor_mz.to_numpy()[kk].astype(np.float64)
                parts = []
                for c0 in range(0, len(kk), 100_000):
                    rr_ = rows_l[c0:c0 + 100_000]
                    st_, ln_ = s_off[rr_], s_off[rr_ + 1] - s_off[rr_]
                    own_ = np.repeat(np.arange(len(rr_)), ln_)
                    flat = np.repeat(st_ - np.r_[0, np.cumsum(ln_)[:-1]], ln_) + np.arange(int(ln_.sum()))
                    parts.append(_own_analog_matrix(own_, np.asarray(s_mz)[flat], np.asarray(s_in)[flat], pmz_l[c0:c0 + 100_000], len(rr_)))
                if parts:
                    a_lib[pol] = (sparse.vstack(parts).T.tocsr(), a_code[kk])
            ik2smi = dict(zip(e_ik, e_smi))
            pool = [ik2smi[k] for k in a_name[rs.permutation(len(a_name))[:GEN_VOCAB]] if k in ik2smi]
            agen = AnalogGenerator(build_vocab(pool, top=500))
            if verbose:
                print(f'[own] generator ready: {len(sub_l)} library spectra of {len(a_name)} molecules, {len(agen.names)} substituents, {time.monotonic() - t0:.0f}s', flush=True)
        except Exception as e:
            agen = None
            print(f'[own] generator disabled: {type(e).__name__}: {e}', flush=True)
    nbits = nets[0][2][0].in_features
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    if verbose:
        print(f'[own] {len(mids)} molecules, {len(te)} spectra, device {dev}, resources loaded in {time.monotonic() - t0:.0f}s', flush=True)

    def tier_smiles(rows):
        o, blob = pc['off'], pc['smiles']
        return [bytes(blob[o[r]:o[r + 1]]).decode() for r in rows]

    def ref_spec(row, pmz):
        a, b = s_off[row], s_off[row + 1]
        mz, w = np.asarray(s_mz[a:b], np.float64), np.sqrt(np.asarray(s_in[a:b], np.float64))
        k = (mz < pmz - 0.5) & (mz < 1300)
        return mz[k], w[k]

    def query_spec(r):
        mz = np.asarray(r.ms2_mzs, np.float64)
        it = np.asarray(r.ms2_normalized_intensities, np.float64)
        k = it >= 0.001
        mz, it = mz[k], it[k]
        if len(mz) > 128:
            sel = np.sort(np.argsort(-it, kind='stable')[:128])
            mz, it = mz[sel], it[sel]
        k = (mz < float(r.precursor_mz) - 0.5) & (mz < 1300)
        return mz[k], np.sqrt(it[k])

    answers, stats = {}, dict(n_cand=[], lib_hit=0, no_cand=0, failed=0, sim=0, sim_skip_lib=0, sim_v2b=bool(OWN_V2B), fp_workers=1, time_cut=0, rich_arrays=sorted(pc_rich.keys()), supp_added=0)
    try:
        import psutil as _psu
        _own_born = _psu.Process(os.getpid()).create_time()
    except Exception:
        _own_born = time.time()
    fp_pool, fp_worker_fn = None, None
    try:
        import multiprocessing as _mp
        _nw_fp = min(4, os.cpu_count() or 1)
        if _nw_fp >= 2:
            os.makedirs(work, exist_ok=True)
            _wp = os.path.join(work, '_own_fp_worker.py')
            with open(_wp, 'w', encoding='utf-8') as _wf:
                _wf.write(
                    "import numpy as np\n"
                    "from rdkit import Chem, RDLogger\n"
                    "from rdkit.Chem import rdFingerprintGenerator\n"
                    "RDLogger.DisableLog('rdApp.*')\n"
                    "_G = {}\n"
                    "def run_chunk(args):\n"
                    "    chunk, nbits = args\n"
                    "    if nbits not in _G:\n"
                    "        _G[nbits] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)\n"
                    "    g = _G[nbits]\n"
                    "    fps = np.zeros((len(chunk), nbits), np.uint8)\n"
                    "    ok = np.zeros(len(chunk), bool)\n"
                    "    for i, s in enumerate(chunk):\n"
                    "        m = Chem.MolFromSmiles(s)\n"
                    "        if m is not None:\n"
                    "            fps[i], ok[i] = g.GetFingerprintAsNumPy(m), True\n"
                    "    return fps, ok\n"
                )
            _abs_w = os.path.abspath(work)
            if _abs_w not in sys.path:
                sys.path.insert(0, _abs_w)
            _pp = os.environ.get('PYTHONPATH', '')
            if _abs_w not in _pp.split(os.pathsep):
                os.environ['PYTHONPATH'] = _abs_w + (os.pathsep + _pp if _pp else '')
            import _own_fp_worker as _fpmod
            fp_worker_fn = _fpmod.run_chunk
            fp_pool = _mp.get_context('spawn').Pool(_nw_fp)
            stats['fp_workers'] = _nw_fp
    except Exception as _fpe:
        if verbose:
            print(f'[own] fp_pool fallback 1-core: {type(_fpe).__name__}: {_fpe}', flush=True)
        fp_pool, fp_worker_fn = None, None
    try:
      for n, (mid, g) in enumerate(te.groupby('molecule_id', sort=False)):
        if DEADLINE_H and (time.time() - _own_born) / 3600 > DEADLINE_H:
            stats['time_cut'] += 1
            continue
        try:
            known = g[g.adduct.isin(OWN_ADDUCT_DELTA)]
            if len(known):
                mass = float(np.median(known.precursor_mz.to_numpy() - known.adduct.map(OWN_ADDUCT_DELTA).to_numpy()))
            else:
                mass = float(np.median(g.precursor_mz)) - 1.007276
            lo, hi = np.searchsorted(pc['mass'], [mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)])
            ident, first, inv = np.unique(np.asarray(pc['ik14'][lo:hi]), return_index=True, return_inverse=True)
            doc = np.zeros(len(ident), np.float32)
            d_s, d_p = np.zeros(len(ident), np.float32), np.zeros(len(ident), np.float32)
            is_np = np.zeros(len(ident), np.float32)
            if len(ident):
                _doc_raw = np.asarray(pc['lsid'][lo:hi], np.float32) + np.asarray(pc['lpmid'][lo:hi], np.float32)
                if pc_rich:
                    if 'lotus_refs' in pc_rich:
                        _doc_raw = _doc_raw + 0.60 * np.log1p(np.asarray(pc_rich['lotus_refs'][lo:hi], np.float32))
                    if 'lsynonyms' in pc_rich:
                        _doc_raw = _doc_raw + 0.35 * np.asarray(pc_rich['lsynonyms'][lo:hi], np.float32)
                    if 'lmesh' in pc_rich:
                        _doc_raw = _doc_raw + 0.25 * np.asarray(pc_rich['lmesh'][lo:hi], np.float32)
                    if 'src_mask' in pc_rich:
                        _sm = np.asarray(pc_rich['src_mask'][lo:hi], np.uint16)
                        _doc_raw = (_doc_raw
                                    + 0.80 * ((_sm & 1) > 0).astype(np.float32)
                                    + 0.60 * ((_sm & 30) > 0).astype(np.float32)
                                    + 0.30 * ((_sm & 32) > 0).astype(np.float32)
                                    - 0.25 * (_sm == 256).astype(np.float32))
                np.maximum.at(doc, inv, _doc_raw)
                np.maximum.at(is_np, inv, (np.asarray(pc['np'][lo:hi]) > 0).astype(np.float32))
                np.maximum.at(d_s, inv, np.asarray(pc['lsid'][lo:hi], np.float32))
                np.maximum.at(d_p, inv, np.asarray(pc['lpmid'][lo:hi], np.float32))
            ident = ident.astype(str)
            smiles = tier_smiles(lo + first)
            if pc_supps:
                _have_s = set(ident)
                for _pfx, _sd in pc_supps:
                    _slo, _shi = np.searchsorted(_sd['mass'], [mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)])
                    if _shi <= _slo:
                        continue
                    _s_ik = np.asarray(_sd['ik14'][_slo:_shi]).astype(str)
                    _keep_j = [j_ for j_ in range(_shi - _slo) if _s_ik[j_] not in _have_s]
                    if not _keep_j:
                        continue
                    _add_ik, _add_sm, _add_doc, _add_ds, _add_dp, _add_np = [], [], [], [], [], []
                    for j_ in _keep_j:
                        _k = _s_ik[j_]
                        if _k in _have_s:
                            continue
                        _have_s.add(_k)
                        _r = _slo + j_
                        _ds_v = float(_sd['lsid'][_r])
                        _dp_v = float(_sd['lpmid'][_r])
                        _dv = _ds_v + _dp_v
                        if 'lotus_refs' in _sd:
                            _dv += 0.60 * float(np.log1p(float(_sd['lotus_refs'][_r])))
                        if 'lsynonyms' in _sd:
                            _dv += 0.35 * float(_sd['lsynonyms'][_r])
                        if 'src_mask' in _sd and ('src_observed' not in _sd or int(_sd['src_observed'][_r]) > 0):
                            _sm_v = int(_sd['src_mask'][_r])
                            _dv += 0.80 * int((_sm_v & 1) > 0) + 0.60 * int((_sm_v & 30) > 0) + 0.30 * int((_sm_v & 32) > 0) - 0.25 * int(_sm_v == 256)
                        _add_ik.append(_k)
                        _add_sm.append(bytes(_sd['smiles'][_sd['off'][_r]:_sd['off'][_r + 1]]).decode())
                        _add_doc.append(_dv)
                        _add_ds.append(_ds_v)
                        _add_dp.append(_dp_v)
                        _add_np.append(1.0 if int(_sd['np'][_r]) > 0 else 0.0)
                    if _add_ik:
                        ident = np.concatenate([ident, np.array(_add_ik, dtype=str)])
                        smiles += _add_sm
                        doc = np.concatenate([doc, np.array(_add_doc, np.float32)])
                        d_s = np.concatenate([d_s, np.array(_add_ds, np.float32)])
                        d_p = np.concatenate([d_p, np.array(_add_dp, np.float32)])
                        is_np = np.concatenate([is_np, np.array(_add_np, np.float32)])
                        stats['supp_added'] += len(_add_ik)
            elo, ehi = np.searchsorted(e_mass, [mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)])
            have = set(ident)
            add = [j for j in range(elo, ehi) if e_ik[j] not in have]
            if add:
                ident = np.concatenate([ident, e_ik[add].astype(str)])
                smiles += list(e_smi[add])
                doc = np.concatenate([doc, np.zeros(len(add), np.float32)])
                d_s, d_p = np.concatenate([d_s, np.zeros(len(add), np.float32)]), np.concatenate([d_p, np.zeros(len(add), np.float32)])
                is_np = np.concatenate([is_np, e_np[add].astype(np.float32)])
            # candidates already in the tier that COCONUT also lists count as natural products
            if ehi > elo:
                coco_here = set(e_ik[elo:ehi][e_np[elo:ehi]])
                is_np = np.maximum(is_np, np.array([k in coco_here for k in ident], np.float32))
            n_db = len(ident)
            if agen is not None:
                try:
                    bestrel = {}
                    for pol, (LT, codes) in a_lib.items():
                        gq = g[g.adduct.astype(str).str.endswith('+') == pol].head(8)
                        if not len(gq):
                            continue
                        mzs = [np.asarray(r.ms2_mzs, np.float64) for r in gq.itertuples(index=False)]
                        its = [np.asarray(r.ms2_normalized_intensities, np.float64) for r in gq.itertuples(index=False)]
                        own_ = np.repeat(np.arange(len(mzs)), [len(m) for m in mzs])
                        Qm = _own_analog_matrix(own_, np.concatenate(mzs), np.concatenate(its), gq.precursor_mz.to_numpy(np.float64), len(mzs))
                        S = (Qm @ LT).toarray()
                        kk = min(4 * GEN_K, S.shape[1] - 1)
                        for row in S:
                            for j in np.argpartition(-row, kk)[:kk]:
                                if row[j] > bestrel.get(codes[j], 0.0):
                                    bestrel[codes[j]] = float(row[j])
                    rel = sorted(bestrel, key=bestrel.get, reverse=True)[:GEN_K]
                    have = set(ident)
                    new = [(k, sm) for k, sm, _, _ in agen.generate([ik2smi.get(a_name[c]) for c in rel], mass, PPM) if k not in have][:GEN_CAP]
                    if new:
                        ident = np.concatenate([ident, np.array([k for k, _ in new])])
                        smiles = list(smiles) + [sm for _, sm in new]
                        zpad = np.zeros(len(new), np.float32)
                        doc, d_s, d_p, is_np = (np.concatenate([a, zpad]) for a in (doc, d_s, d_p, is_np))
                        stats['gen_mols'] = stats.get('gen_mols', 0) + 1
                        stats['gen_n'] = stats.get('gen_n', 0) + len(new)
                except Exception as e:
                    stats['gen_failed'] = stats.get('gen_failed', 0) + 1
                    if verbose:
                        print(f'[own] {mid}: generator {type(e).__name__}: {e}', flush=True)
            is_gen = np.arange(len(ident)) >= n_db
            # ---- library FIRST (0.02s/mol): allows lossless Class-1 fast path skipping 15k synthetic Morgan FPs when libc >= 0.90!
            libc = np.zeros(len(ident), np.float32)
            llo, lhi = np.searchsorted(l_mass, [mass * (1 - PPM * 1e-6), mass * (1 + PPM * 1e-6)])
            if lhi > llo:
                pos_q = set(str(a).endswith('+') for a in g.adduct)
                sel = np.array([j for j in range(llo, lhi) if l_pos[j] in pos_q], dtype=np.int64)
                if len(sel):
                    cidx = {k: i for i, k in enumerate(ident)}
                    count, keep, owner = {}, [], []
                    for j in sel:
                        k = l_ik[j]
                        if k in cidx and count.get(k, 0) < MAX_REF:
                            count[k] = count.get(k, 0) + 1
                            keep.append(j)
                            owner.append(cidx[k])
                    if keep:
                        R = _own_matrix([ref_spec(l_row[j], l_pmz[j]) for j in keep])
                        Qm = _own_matrix([query_spec(r) for r in g.itertuples(index=False)])
                        S = np.asarray((Qm @ R.T).max(axis=0).todense()).ravel()
                        np.maximum.at(libc, np.array(owner), S.astype(np.float32))
            # Lossless Class-1 fast path: when exact library match >= 0.90, keep ALL lib>=0.30, ALL NP, ALL gen + top-500 by doc (cuts 15k -> ~800 FPs, ~15x faster on Class-1, 0% impact on C2/C3!)
            if len(libc) and float(libc.max()) >= 0.90 and len(ident) > 1200:
                _keep_c1 = (libc >= 0.30) | (is_np > 0) | is_gen
                if len(doc) > 500:
                    _topd = np.argpartition(-doc, 500)[:500]
                    _keep_c1[_topd] = True
                else:
                    _keep_c1 |= (doc > 0)
                if int(_keep_c1.sum()) >= 50:
                    _ci = np.flatnonzero(_keep_c1)
                    ident = ident[_ci]
                    smiles = [smiles[j] for j in _ci]
                    doc, d_s, d_p, is_np, libc, is_gen = (a[_ci] for a in (doc, d_s, d_p, is_np, libc, is_gen))
            if fp_pool is not None and len(smiles) >= 500:
                _k = (len(smiles) + 3) // 4
                _parts = fp_pool.map(fp_worker_fn, [(smiles[i:i + _k], nbits) for i in range(0, len(smiles), _k)])
                fps = np.concatenate([p[0] for p in _parts], axis=0)
                ok = np.concatenate([p[1] for p in _parts], axis=0)
            else:
                fps, ok = np.zeros((len(ident), nbits), np.uint8), np.zeros(len(ident), bool)
                for j, s in enumerate(smiles):
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        fps[j], ok[j] = gen.GetFingerprintAsNumPy(m), True
            if ok.sum() == 0:
                stats['no_cand'] += 1
                answers[mid] = []
                continue
            z = np.zeros(len(ident), np.float32)
            zparts, zst = [], []
            zb = ok & ~is_gen if (ok & ~is_gen).sum() >= 2 else ok   # generated structures must not shift the scale
            with torch.no_grad():
                for (_, _, mol), q in zip(nets, Q[mid]):
                    s = np.concatenate([_own_score_q(F.normalize(mol(torch.from_numpy(fps[i:i + 8192]).float().to(dev)), dim=1),
                                                     q).cpu().numpy() for i in range(0, len(fps), 8192)])
                    zparts.append((s - s[zb].mean()) / (s[zb].std() + 1e-9))
                    zst.append((float(s[zb].mean()), float(s[zb].std() + 1e-9)))
                    z += zparts[-1]
            zz = (float(z[zb].mean()), float(z[zb].std() + 1e-9))   # scale of the model score, for structures scored later (guided search)
            z = (z - z[zb].mean()) / (z[zb].std() + 1e-9)
            score = W_MODEL * z + W_DOC * doc + W_NP * is_np + B * np.maximum(0, libc - T) / (1 - T) + GEN_BONUS * is_gen
            score[~ok] = -1e9
            sim_z = np.zeros(len(ident), np.float32)
            sim_raw = np.full(len(ident), np.nan, np.float32)
            first = score.copy()
            if simnet is not None and (not len(libc) or float(libc.max()) < 0.90):
                top = np.array([j for j in np.argsort(-score, kind='stable')[:SIM_TOP] if ok[j]])
                if is_gen.any():   # every generated structure is simulated
                    intop = set(top.tolist())
                    top = np.concatenate([top, np.array([j for j in np.flatnonzero(is_gen & ok) if j not in intop], dtype=top.dtype)])
                specs = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64), float(r.precursor_mz), str(r.adduct),
                          getattr(r, 'collision_energy_ev', None), True)
                         for r in g.head(SIM_SPEC).itertuples(index=False)]
                try:
                    sim = _sim_fn(simnet, [smiles[j] for j in top], specs, dev)
                except Exception as e:   # the simulator must never cost us the first-stage answer
                    sim = np.full(len(top), np.nan)
                    stats['sim_failed'] = stats.get('sim_failed', 0) + 1
                    if verbose:
                        print(f'[own] {mid}: simulator {type(e).__name__}: {e}', flush=True)
                sim_raw[top] = sim
                good = ~np.isnan(sim)
                if good.sum() >= max(3, len(top) // 2):
                    sim = np.where(good, sim, sim[good].min())
                    ref = sim[~is_gen[top]] if (~is_gen[top]).sum() >= 3 else sim
                    sim_z[top] = (sim - ref.mean()) / (ref.std() + 1e-9)
                    score[top] += W_SIM * sim_z[top]
                    stats['sim'] += 1
                    if _ts_v3 is not None and int(OWN_TS_K) > 0 and len(top) >= 3:
                        try:
                            _k_ts = min(int(OWN_TS_K), len(top))
                            _tk_rel = np.argsort(-score[top], kind='stable')[:_k_ts]
                            _tk_idx = top[_tk_rel]
                            _r3, _r3b = globals()['fragnet_v3_pair_scores'](_ts_v3, _ts_v3b, [smiles[j] for j in _tk_idx], specs, dev)
                            def _zc_ts(arr_):
                                if arr_ is None:
                                    return None
                                a_ = np.asarray(arr_, np.float64)
                                g_ = np.isfinite(a_)
                                if g_.sum() < max(3, len(a_) // 2):
                                    return None
                                f_ = np.where(g_, a_, a_[g_].min())
                                sd_ = float(f_.std())
                                return (f_ - float(f_.mean())) / (sd_ + 1e-9) if sd_ > 1e-9 else None
                            _v2k = sim_z[_tk_idx].astype(np.float64)
                            _sdk = max(float(_v2k.std()), 0.25)
                            _muk = float(_v2k.mean())
                            _z3, _z3b = _zc_ts(_r3), _zc_ts(_r3b)
                            if _z3 is not None and _z3b is not None:
                                _bk = 0.40 * _v2k + 0.35 * (_z3 * _sdk + _muk) + 0.25 * (_z3b * _sdk + _muk)
                            elif _z3 is not None:
                                _bk = 0.50 * _v2k + 0.50 * (_z3 * _sdk + _muk)
                            elif _z3b is not None:
                                _bk = 0.50 * _v2k + 0.50 * (_z3b * _sdk + _muk)
                            else:
                                _bk = None
                            if _bk is not None:
                                sim_z[_tk_idx] = _bk.astype(np.float32)
                                score[_tk_idx] = first[_tk_idx] + W_SIM * _bk + 1e3
                                stats['sim_ts'] = stats.get('sim_ts', 0) + 1
                        except Exception as _tse:
                            stats['sim_ts_failed'] = stats.get('sim_ts_failed', 0) + 1
                            if verbose:
                                print(f'[own] {mid}: twostage {type(_tse).__name__}: {_tse}', flush=True)
                    if ranker is not None:
                        try:   # features use the first-stage score WITHOUT the library bonus (the ranker was trained with B=0)
                            libb = B * np.maximum(0, libc - T) / (1 - T)
                            Fr = _own_rank_features(dict(first=(first - libb)[top], z=z[top], z0=zparts[0][top], z1=zparts[-1][top], doc=doc[top], d_s=d_s[top],
                                                         d_p=d_p[top], is_np=is_np[top], sim=sim_raw[top], n_cand=np.full(len(top), int(ok.sum())),
                                                         n_np=np.full(len(top), int(is_np[ok].sum())), mass=np.full(len(top), mass),
                                                         n_spec=np.full(len(top), len(g)), smiles=[smiles[j] for j in top]))
                            pr = ranker.predict(Fr[rank_cols])
                            score[top] = 1e3 + W_RANK * (pr - pr.mean()) / (pr.std() + 1e-9) + libb[top]
                            stats['ranked'] = stats.get('ranked', 0) + 1
                        except Exception as e:   # keep the fixed-weight ordering
                            stats['rank_failed'] = stats.get('rank_failed', 0) + 1
                            if verbose:
                                print(f'[own] {mid}: ranker {type(e).__name__}: {e}', flush=True)
            elif simnet is not None:
                stats['sim_skip_lib'] += 1
            if table is not None:   # training table for the learned ranker: the TABLE_TOP best candidates of the first stage, with every signal
                tt = [j for j in np.argsort(-first, kind='stable')[:TABLE_TOP] if ok[j]]
                table.append(pd.DataFrame(dict(mid=mid, ident=ident[tt], smiles=[smiles[j] for j in tt], pos=np.arange(len(tt)), first=first[tt], z=z[tt],
                                               z0=zparts[0][tt], z1=zparts[-1][tt], doc=doc[tt], d_s=d_s[tt], d_p=d_p[tt], is_np=is_np[tt], libc=libc[tt],
                                               sim=sim_raw[tt], n_cand=int(ok.sum()), n_np=int(is_np[ok].sum()), mass=mass, n_spec=len(g))))
            if dump is not None:   # local diagnostics only: per-candidate signals
                dump.append(dict(mid=mid, mass=mass, ident=ident, z=z, doc=doc, is_np=is_np, libc=libc, ok=ok, score=score.copy(), sim_z=sim_z, smiles=smiles, zst=zst, zz=zz))
            order = np.argsort(-score, kind='stable')[:25]
            answers[mid] = [smiles[j] for j in order if ok[j]]
            if is_gen.any():
                stats['gen_top25'] = stats.get('gen_top25', 0) + int(is_gen[order].any())
                stats['gen_top1'] = stats.get('gen_top1', 0) + int(bool(len(order)) and bool(is_gen[order[0]]))
            stats['n_cand'].append(int(ok.sum()))
            stats['lib_hit'] += int(libc.max() >= T)
        except Exception as e:
            stats['failed'] += 1
            answers[mid] = []
            if verbose:
                print(f'[own] {mid}: {type(e).__name__}: {e}', flush=True)
        if verbose and n % 50 == 0:
            print(f'[own] {n + 1}/{len(mids)}  {time.monotonic() - t0:.0f}s', flush=True)
    finally:
        if fp_pool is not None:
            try:
                fp_pool.close(); fp_pool.join()
            except Exception:
                pass
        del simnet, _ts_v3, _ts_v3b, nets
        if dev == 'cuda':
            torch.cuda.empty_cache()

    sub = pd.DataFrame({'molecule_id': mids, 'smiles': [';'.join(answers.get(m) or ['CCO']) for m in mids]})
    sample_path = None
    try:
        sample_path = _own_find(roots, 'sample_submission.csv')
    except FileNotFoundError:
        pass
    if sample_path is not None and not limit:
        sample = pd.read_csv(sample_path, dtype=str)
        sub = sample[['molecule_id']].merge(sub, on='molecule_id', how='left')
        sub['smiles'] = sub.smiles.fillna('CCO')
    os.makedirs(work, exist_ok=True)
    if table:
        pd.concat(table, ignore_index=True).to_parquet(os.path.join(work, 'rank_table.parquet'), index=False)
    sub.to_csv(os.path.join(work, out_name), index=False)
    if verbose:
        nc = stats['n_cand'] or [0]
        print(f"[own] done in {time.monotonic() - t0:.0f}s (fp_workers={stats['fp_workers']}, sim_skip_lib={stats['sim_skip_lib']}, sim_ts={stats.get('sim_ts', 0)}, time_cut={stats['time_cut']}): {len(sub)} rows; candidates per molecule median {int(np.median(nc))}, max {max(nc)}; "
              f"library match >= {T}: {stats['lib_hit']}; simulator used: {stats['sim']}; no candidates: {stats['no_cand']}; simulator failed: {stats.get('sim_failed', 0)}; ranker used: {stats.get('ranked', 0)}; ranker failed: {stats.get('rank_failed', 0)}; failed: {stats['failed']}", flush=True)
        if GEN:
            print(f"[own] generator: structures added for {stats.get('gen_mols', 0)} molecules ({stats.get('gen_n', 0)} structures); a generated structure is in the top 25 for "
                  f"{stats.get('gen_top25', 0)} molecules and first for {stats.get('gen_top1', 0)}; generator failed: {stats.get('gen_failed', 0)}", flush=True)
    return sub
