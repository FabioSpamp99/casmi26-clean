# ===== BRICS / ACYCLIC MODULAR RECOMBINATION FOR CLASS 3 (de novo on-the-fly) =====
# Per ogni molecola senza match forte di libreria (libc < 0.85):
#   1. Raccoglie semi: top-20 della base + top-15 del nostro sistema + top-15 parenti spettrali nel train
#      + top-2 delle 6 molecole del test con spettro piu' simile (congeneri nello stesso estratto).
#   2. Smonta ogni seme in mattoni monovalenti [*]-R (legami BRICS + legami singoli aciclici eteroatomici/esociclici)
#      e aggiunge i 25 mattoni biosintetici NP piu' comuni (zuccheri, acidi fenolici, acetile, solfato, prenile, ecc.).
#   3. Ricombina in O(N log N) SOLO le coppie (R_i, R_j) la cui massa radicale somma entro 10 ppm alla massa neutra misurata.
#   4. Ordina i candidati NUOVI (assenti da base e own) con fragnet_xl + 0.5*z (contrastivo) e restituisce i migliori
#      insieme al confronto fisico diretto fragnet_xl(brics_1) vs fragnet_xl(base_1, base_2).

_BRICS_CAPS = [
    '[*]C', '[*]O', '[*]OC', '[*]C(=O)C', '[*]OC(=O)C', '[*]CC=C(C)C',
    '[*]C(=O)O', '[*]C(=O)OC', '[*]N', '[*]NC(=O)C', '[*]OS(=O)(=O)O',
    '[*]OC1OC(CO)C(O)C(O)C1O', '[*]C1OC(CO)C(O)C(O)C1O', '[*]OC1OC(C)C(O)C(O)C1O',
    '[*]OC1OCC(O)C(O)C1O', '[*]OC1OC(C(=O)O)C(O)C(O)C1O', '[*]OC(=O)c1cc(O)c(O)c(O)c1',
    '[*]OC(=O)C=Cc1ccc(O)c(O)c1', '[*]OC(=O)C=Cc1ccc(O)cc1', '[*]OC(=O)C=Cc1ccc(O)c(OC)c1',
    '[*]OC(=O)c1ccccc1', '[*]OC(=O)CC(=O)O', '[*]c1ccc(O)cc1', '[*]c1ccc(O)c(O)c1', '[*]c1ccccc1',
]


def _brics_gen(by, base_by, test_path, roots, SIM_NAME='fragnet_xl.pt', MODELS=('full_nce', 'full_dec'),
               PPM=10.0, MAX_CANDS=150, SIM_SPEC=6, LIB_SKIP=0.85, DEADLINE_H=8.83, USE_DREAMS=False,
               USE_POS=False, MAX_POS=60, USE_MERGED=False, W_DREAMS=1.0, USE_DB_EF=False, USE_DB=False,
               USE_DB2=False, USE_V2B=False, USE_ENT=False, W_GL=0.0, W_Z=0.5, W_ECFP=0.0, USE_SW2=False,
               SW2_PEN=0.60, USE_RAGB=False, RAGB_PEN=0.75, ANC_DB2=False, USE_LSE=False, USE_V2C=False, USE_V3=False, USE_V3CF=False, work_dir='/kaggle/working'):
    """Ritorna (mid -> dict(smiles=[...], keys=[...], b1_fs=float, db_max_fs=float, b1_dr=float, db_max_dr=float, dr_sd=float, n_fresh=int)), audit."""
    import glob, importlib.util, os, sys, time, types
    import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
    import torch.nn.functional as F
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, BRICS, Descriptors, rdFingerprintGenerator
    from scipy import sparse
    RDLogger.DisableLog('rdApp.*')
    H_MASS = 1.00782503223
    t0 = time.monotonic()
    try:
        import psutil
        born = psutil.Process(os.getpid()).create_time()
    except Exception:
        born = time.time()

    def rad_info(fm):
        dummies = [a.GetIdx() for a in fm.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            return None
        d_idx = dummies[0]
        nbrs = fm.GetAtomWithIdx(d_idx).GetNeighbors()
        if len(nbrs) != 1:
            return None
        az = nbrs[0].GetAtomicNum()
        rw = Chem.RWMol(fm)
        rw.GetAtomWithIdx(d_idx).SetIsotope(0)
        mc = rw.GetMol()
        try:
            Chem.SanitizeMol(mc)
            smi = Chem.MolToSmiles(mc, isomericSmiles=False)
            rw2 = Chem.RWMol(mc)
            rw2.GetAtomWithIdx(d_idx).SetAtomicNum(1)
            mh = rw2.GetMol()
            Chem.SanitizeMol(mh)
            return smi, float(Descriptors.ExactMolWt(mh) - H_MASS), int(az)
        except Exception:
            return None

    cap_info = [x for s in _BRICS_CAPS if (m_ := Chem.MolFromSmiles(s)) is not None and (x := rad_info(m_)) is not None]
    dec_cache = {}

    def decomp(smi):
        if smi in dec_cache:
            return dec_cache[smi]
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None or m.GetNumHeavyAtoms() > 75:
            dec_cache[smi] = ()
            return ()
        Chem.RemoveStereochemistry(m)
        cuts = set()
        try:
            for (a1, a2), _ in BRICS.FindBRICSBonds(m):
                b = m.GetBondBetweenAtoms(a1, a2)
                if b is not None:
                    cuts.add(b.GetIdx())
        except Exception:
            pass
        for b in m.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 1 or a2.GetAtomicNum() == 1:
                continue
            if a1.GetAtomicNum() in (7, 8, 16) or a2.GetAtomicNum() in (7, 8, 16) or a1.IsInRing() or a2.IsInRing():
                cuts.add(b.GetIdx())
        pcs = []
        for bidx in list(cuts)[:36]:
            try:
                fm = Chem.FragmentOnBonds(m, [bidx], addDummies=True)
                for f in Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False):
                    x = rad_info(f)
                    if x is not None:
                        pcs.append(x)
            except Exception:
                continue
        dec_cache[smi] = tuple(pcs)
        return dec_cache[smi]

    def bond_ok(z1, z2):
        p = (min(z1, z2), max(z1, z2))
        return (6 in p) or (p in {(7, 7), (8, 15), (8, 16), (7, 16), (16, 16)})

    def join_pair(m1, m2):
        try:
            rw = Chem.RWMol(Chem.CombineMols(m1, m2))
            ds = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
            if len(ds) != 2:
                return None
            n1 = rw.GetAtomWithIdx(ds[0]).GetNeighbors()[0].GetIdx()
            n2 = rw.GetAtomWithIdx(ds[1]).GetNeighbors()[0].GetIdx()
            rw.AddBond(n1, n2, Chem.BondType.SINGLE)
            for d in sorted(ds, reverse=True):
                rw.RemoveAtom(d)
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
            return mol
        except Exception:
            return None

    def pos_isomers(exact_smis, target_m, tol_m, known_set, max_out=60):
        """Sposta un sostituente monovalente esociclico (<=16 atomi pesanti) su un altro C d'anello con H disponibile."""
        res_p = {}
        for s_ in exact_smis:
            if len(res_p) >= max_out:
                break
            m_ = Chem.MolFromSmiles(s_) if s_ else None
            if m_ is None or m_.GetNumHeavyAtoms() > 75:
                continue
            Chem.RemoveStereochemistry(m_)
            if abs(Descriptors.ExactMolWt(m_) - target_m) > tol_m:
                continue
            open_sites = [a.GetIdx() for a in m_.GetAtoms() if a.IsInRing() and a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1]
            if not open_sites:
                continue
            for b_ in m_.GetBonds():
                if b_.IsInRing() or b_.GetBondType() != Chem.BondType.SINGLE:
                    continue
                a1, a2 = b_.GetBeginAtom(), b_.GetEndAtom()
                if a1.IsInRing() == a2.IsInRing():
                    continue
                ra = a1 if a1.IsInRing() else a2
                sa = a2 if a1.IsInRing() else a1
                if ra.GetAtomicNum() != 6:
                    continue
                try:
                    fm_ = Chem.FragmentOnBonds(m_, [b_.GetIdx()], addDummies=False)
                    fr_ = Chem.GetMolFrags(fm_)
                except Exception:
                    continue
                if len(fr_) != 2:
                    continue
                sub_s = fr_[0] if sa.GetIdx() in fr_[0] else fr_[1]
                if len(sub_s) > 16:
                    continue
                for st_ in open_sites:
                    if st_ == ra.GetIdx():
                        continue
                    try:
                        rw_ = Chem.RWMol(m_)
                        rw_.RemoveBond(ra.GetIdx(), sa.GetIdx())
                        rw_.AddBond(st_, sa.GetIdx(), Chem.BondType.SINGLE)
                        nm_ = rw_.GetMol()
                        Chem.SanitizeMol(nm_)
                        ik_ = Chem.MolToInchiKey(nm_)[:14]
                        if ik_ and ik_ not in known_set and ik_ not in res_p:
                            res_p[ik_] = Chem.MolToSmiles(nm_, isomericSmiles=False)
                            if len(res_p) >= max_out:
                                return res_p
                    except Exception:
                        continue
        return res_p

    _rxn_db_shift = AllChem.ReactionFromSmarts('[C;H1,H2,H3:1]-[C:2]=[C:3]>>[C:1]=[C:2]-[C:3]') if (USE_DB or USE_DB_EF or USE_DB2) else None
    _rxn_ester_flip = AllChem.ReactionFromSmarts('[#6:1]-[C:2](=[O:3])-[O:4]-[#6:5]>>[#6:1]-[O:4]-[C:2](=[O:3])-[#6:5]') if USE_DB_EF else None
    _delta_specs = None
    if USE_DB2:
        _delta_specs = [
            (+2.015650, [AllChem.ReactionFromSmarts('[C:1]=[C:2]>>[C:1]-[C:2]'), AllChem.ReactionFromSmarts('[C:1]=[O:2]>>[C:1]-[O:2]')], 8, 25),
            (-2.015650, [AllChem.ReactionFromSmarts('[C;H1,H2,H3:1]-[C;H1,H2,H3:2]>>[C:1]=[C:2]'), AllChem.ReactionFromSmarts('[C;H1,H2:1]-[O;H1:2]>>[C:1]=[O:2]')], 8, 25),
            (-18.010565, [AllChem.ReactionFromSmarts('[C;H1,H2,H3:1]-[C:2]-[O;H1:3]>>[C:1]=[C:2]')], 8, 25),
            (+18.010565, [AllChem.ReactionFromSmarts('[C:1]=[C:2]>>[C:1]-[C:2]-O')], 8, 25),
            (+15.994915, [AllChem.ReactionFromSmarts('[c;H1:1]>>[c:1]-O'), AllChem.ReactionFromSmarts('[C;H1,H2,H3:1]>>[C:1]-O')], 16, 30),
            (+14.015650, [AllChem.ReactionFromSmarts('[O,N;H1,H2:1]>>[*:1]-C'), AllChem.ReactionFromSmarts('[c,C;H1,H2:1]>>[*:1]-C')], 8, 25),
            (+162.052823, [AllChem.ReactionFromSmarts('[O;H1:1]>>[O:1]-C1OC(CO)C(O)C(O)C1O')], 8, 20),
        ]

    def rxn_exact_ops(exact_seeds, rxns_, target_mass, tol_, known_set, max_out=30, per_seed=6, check_seed_mass=True):
        if not isinstance(rxns_, (list, tuple)):
            rxns_ = [rxns_]
        per_lists = []
        for s_ in exact_seeds:
            m_ = Chem.MolFromSmiles(s_) if s_ else None
            if m_ is None or m_.GetNumHeavyAtoms() > 75:
                continue
            Chem.RemoveStereochemistry(m_)
            if check_seed_mass and abs(Descriptors.ExactMolWt(m_) - target_mass) > tol_:
                continue
            cands_, seen_s = [], set()
            for rxn_ in rxns_:
                try:
                    for prods_ in rxn_.RunReactants((m_,)):
                        pm_ = prods_[0]
                        if '.' in Chem.MolToSmiles(pm_):
                            continue
                        Chem.SanitizeMol(pm_)
                        if abs(Descriptors.ExactMolWt(pm_) - target_mass) <= tol_:
                            ik_ = Chem.MolToInchiKey(pm_)[:14]
                            if ik_ and ik_ not in known_set and ik_ not in seen_s:
                                seen_s.add(ik_)
                                cands_.append((ik_, Chem.MolToSmiles(pm_, isomericSmiles=False)))
                                if len(cands_) >= per_seed:
                                    break
                except Exception:
                    continue
                if len(cands_) >= per_seed:
                    break
            if cands_:
                per_lists.append(cands_)
        res_r = {}
        for step_ in range(per_seed):
            for lst_ in per_lists:
                if step_ < len(lst_):
                    ik_, sm_ = lst_[step_]
                    if ik_ not in res_r:
                        res_r[ik_] = sm_
                        if len(res_r) >= max_out:
                            return res_r
        return res_r

    def hcap_ops(rel_seeds, target_mass, tol_, known_set, max_out=30):
        res_h = {}
        for s_ in rel_seeds:
            m_ = Chem.MolFromSmiles(s_) if s_ else None
            if m_ is None or m_.GetNumHeavyAtoms() > 80:
                continue
            if Descriptors.ExactMolWt(m_) <= target_mass + tol_:
                continue
            for p_smi, rm_, _ in decomp(s_):
                if abs((rm_ + H_MASS) - target_mass) <= tol_:
                    pm_ = Chem.MolFromSmiles(p_smi)
                    if pm_ is None:
                        continue
                    try:
                        rw_ = Chem.RWMol(pm_)
                        ds_ = [a.GetIdx() for a in rw_.GetAtoms() if a.GetAtomicNum() == 0]
                        if len(ds_) != 1:
                            continue
                        rw_.GetAtomWithIdx(ds_[0]).SetAtomicNum(1)
                        nm_ = Chem.RemoveHs(rw_.GetMol())
                        Chem.SanitizeMol(nm_)
                        Chem.RemoveStereochemistry(nm_)
                        ik_ = Chem.MolToInchiKey(nm_)[:14]
                        if ik_ and ik_ not in known_set and ik_ not in res_h:
                            res_h[ik_] = Chem.MolToSmiles(nm_, isomericSmiles=False)
                            if len(res_h) >= max_out:
                                return res_h
                    except Exception:
                        continue
        return res_h

    cols = ['molecule_id', 'precursor_mz', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
    if 'collision_energy_ev' in pq.ParquetFile(test_path).schema_arrow.names:
        cols.append('collision_energy_ev')
    te = pd.read_parquet(test_path, columns=cols)
    te['molecule_id'] = te.molecule_id.astype(str)
    dev = 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'
    nets = _own_load([_own_find(roots, f'{n}.pt') for n in MODELS], dev)
    Q = _own_embed_queries(te, nets, dev, USE_LSE=USE_LSE)
    sim_path = _own_find(roots, SIM_NAME)
    fnet = load_fragnet(sim_path, dev)
    fnet2 = load_fragnet_v2b_beside(sim_path, dev) if USE_V2B else None
    fnet2c = load_fragnet_v2c_beside(sim_path, dev) if (USE_V2B and USE_V2C) else None
    if USE_V2B and USE_V3CF:
        fnet3 = load_fragnet_v3cf_beside(sim_path, dev)
    elif USE_V2B and USE_V3:
        fnet3 = load_fragnet_v3_beside(sim_path, dev)
    else:
        fnet3 = None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nets[0][2][0].in_features)
    ecfp_hset, ecfp_mfp = None, None
    if float(W_ECFP) > 0.0 or USE_SW2 or USE_RAGB:
        try:
            _ep = os.path.join(os.path.dirname(sim_path), 'ecfp2_train_u32.npy')
            if not os.path.exists(_ep):
                _ep = _own_find(roots, 'ecfp2_train_u32.npy')
            ecfp_hset = set(np.load(_ep).tolist())
            ecfp_mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=False)
        except Exception as _ee:
            print(f'[brics] ecfp2 table load failed: {type(_ee).__name__}: {_ee}', flush=True)
            ecfp_hset = None

    def _ecfp_seen_mol(m_):
        if m_ is None or not ecfp_hset:
            return np.nan
        nz_ = ecfp_mfp.GetSparseCountFingerprint(m_).GetNonzeroElements()
        if not nz_:
            return np.nan
        return float(sum(((k_ & 0xFFFFFFFF) in ecfp_hset) for k_ in nz_)) / len(nz_)

    def sw2_ops(seed_smis, target_mass, tol_, known_set, max_a=200, max_b=250, max_seeds=5):
        """4A_heavy + 4B_subhop 2-switch pre-filtered strictly to ECFP2_seen == 1.00."""
        out_ = {}
        if not ecfp_hset:
            return out_
        seen_raw_a, seen_raw_b = 0, 0
        for sm_ in seed_smis[:max_seeds]:
            m_ = Chem.MolFromSmiles(sm_) if sm_ else None
            if m_ is None or m_.GetNumHeavyAtoms() > 75 or abs(Descriptors.ExactMolWt(m_) - target_mass) > tol_:
                continue
            # 4A: Heavy-Heavy 2-Switch
            if seen_raw_a < max_a:
                bonds_ = []
                for b_ in m_.GetBonds():
                    if b_.GetBondType() == Chem.BondType.SINGLE and not b_.GetIsAromatic():
                        u_, v_ = b_.GetBeginAtomIdx(), b_.GetEndAtomIdx()
                        if m_.GetAtomWithIdx(u_).GetDegree() >= 2 or m_.GetAtomWithIdx(v_).GetDegree() >= 2:
                            bonds_.append((u_, v_, b_.IsInRing()))
                bonds_.sort(key=lambda t_: t_[2])
                bonds_ = bonds_[:18]
                has_r3 = any(len(rg_) <= 3 for rg_ in m_.GetRingInfo().AtomRings())
                for i_ in range(len(bonds_)):
                    if seen_raw_a >= max_a:
                        break
                    u_, v_, _ = bonds_[i_]
                    for j_ in range(i_ + 1, len(bonds_)):
                        if seen_raw_a >= max_a:
                            break
                        x_, y_, _ = bonds_[j_]
                        if len({u_, v_, x_, y_}) < 4:
                            continue
                        for a1_, b1_, a2_, b2_ in ((u_, x_, v_, y_), (u_, y_, v_, x_)):
                            if m_.GetBondBetweenAtoms(a1_, b1_) is not None or m_.GetBondBetweenAtoms(a2_, b2_) is not None:
                                continue
                            rw_ = Chem.RWMol(m_)
                            rw_.RemoveBond(u_, v_); rw_.RemoveBond(x_, y_)
                            rw_.AddBond(a1_, b1_, Chem.BondType.SINGLE); rw_.AddBond(a2_, b2_, Chem.BondType.SINGLE)
                            try:
                                nm_ = rw_.GetMol()
                                Chem.SanitizeMol(nm_)
                                if len(Chem.GetMolFrags(nm_)) != 1:
                                    continue
                                if (not has_r3) and any(len(rg_) <= 3 for rg_ in nm_.GetRingInfo().AtomRings()):
                                    continue
                                Chem.RemoveStereochemistry(nm_)
                                ik_ = Chem.MolToInchiKey(nm_)[:14]
                                if ik_ and ik_ not in known_set and ik_ not in out_:
                                    seen_raw_a += 1
                                    if _ecfp_seen_mol(nm_) >= 0.999999:
                                        out_[ik_] = Chem.MolToSmiles(nm_, isomericSmiles=False)
                                    if seen_raw_a >= max_a:
                                        break
                            except Exception:
                                continue
            # 4B: Substituent-Hop 2-Switch (u-R + x-H -> u-H + x-R)
            if seen_raw_b < max_b:
                n_at_ = m_.GetNumAtoms()
                sub_b_ = []
                for b_ in m_.GetBonds():
                    if b_.GetBondType() != Chem.BondType.SINGLE or b_.IsInRing() or b_.GetIsAromatic():
                        continue
                    u_, v_ = b_.GetBeginAtomIdx(), b_.GetEndAtomIdx()
                    rw_ = Chem.RWMol(m_); rw_.RemoveBond(u_, v_)
                    fr_ = Chem.GetMolFrags(rw_)
                    if len(fr_) != 2:
                        continue
                    f0_, f1_ = fr_
                    if len(f0_) <= 6 and len(f1_) >= 4:
                        sub_b_.append((v_, u_, set(f0_)) if u_ in f0_ else (u_, v_, set(f1_)))
                    elif len(f1_) <= 6 and len(f0_) >= 4:
                        sub_b_.append((u_, v_, set(f1_)) if v_ in f1_ else (v_, u_, set(f0_)))
                for anc_, sroot_, sset_ in sub_b_[:12]:
                    if seen_raw_b >= max_b:
                        break
                    for x_ in range(n_at_):
                        if x_ == anc_ or x_ in sset_:
                            continue
                        ax_ = m_.GetAtomWithIdx(x_)
                        if ax_.GetAtomicNum() not in (6, 7, 8) or ax_.GetTotalNumHs() < 1:
                            continue
                        rw_ = Chem.RWMol(m_)
                        rw_.RemoveBond(anc_, sroot_); rw_.AddBond(x_, sroot_, Chem.BondType.SINGLE)
                        try:
                            nm_ = rw_.GetMol()
                            Chem.SanitizeMol(nm_)
                            if abs(Descriptors.ExactMolWt(nm_) - target_mass) > tol_:
                                continue
                            Chem.RemoveStereochemistry(nm_)
                            ik_ = Chem.MolToInchiKey(nm_)[:14]
                            if ik_ and ik_ not in known_set and ik_ not in out_:
                                seen_raw_b += 1
                                if _ecfp_seen_mol(nm_) >= 0.999999:
                                    out_[ik_] = Chem.MolToSmiles(nm_, isomericSmiles=False)
                                if seen_raw_b >= max_b:
                                    break
                        except Exception:
                            continue
        return out_

    # Opzionale: pre-calcola logits dreamsfp_d2 per tutte le molecole del test (~6s su GPU!)
    dr_zby, dr_chem, dr_bits, dr_fpcache, dr_ok, dr_merged_ok = {}, None, None, {}, False, False
    if USE_DREAMS:
        try:
            def _dfind(pat):
                for rt_ in roots:
                    hs = sorted(glob.glob(os.path.join(rt_, '**', pat), recursive=True), key=len)
                    if hs:
                        return hs[0]
                raise FileNotFoundError(pat)
            ckpt_p = _dfind('dreamsfp_d2.pt')
            dmod_p = _dfind('dreams_model.py')
            bits_p = _dfind('fp_bits.npy')
            chem_p = _dfind(os.path.join('casmi26-v3-models', '**', 'casmi', 'chem.py'))
            fpnet_p = _dfind(os.path.join('casmi26-v3-models', '**', 'casmi', 'fpnet.py'))
            pname = '_brics_dreams_pkg'
            pkg = types.ModuleType(pname)
            pkg.__path__ = [os.path.dirname(chem_p), os.path.dirname(dmod_p)]
            sys.modules[pname] = pkg
            def _imp(sub, p_):
                sp = importlib.util.spec_from_file_location(f'{pname}.{sub}', p_)
                m = importlib.util.module_from_spec(sp)
                sys.modules[f'{pname}.{sub}'] = m
                sp.loader.exec_module(m)
                return m
            dr_chem = _imp('chem', chem_p)
            dr_fpnet = _imp('fpnet', fpnet_p)
            dr_model = _imp('dreams_model', dmod_p)
            dr_spec = None
            if USE_MERGED:
                try:
                    spec_p = _dfind(os.path.join('casmi26-v3-models', '**', 'casmi', 'spectra.py'))
                    dr_spec = _imp('spectra', spec_p)
                except Exception:
                    dr_spec = None
            dr_bits = np.load(bits_p)
            te_sub = te[te.groupby('molecule_id').cumcount() < 8].reset_index(drop=True)
            d_items, d_mids = [], []
            d_items_m, d_mids_m = [], []
            for mid_, grp_ in te_sub.groupby('molecule_id', sort=False):
                raw_sp = []
                for r in grp_.itertuples(index=False):
                    mz_ = np.asarray(r.ms2_mzs, np.float64)
                    it_ = np.asarray(r.ms2_normalized_intensities, np.float64)
                    pm_, pi_ = dr_fpnet.prep_peaks(mz_, it_, float(r.precursor_mz))
                    ad = str(r.adduct)
                    md_ = 1 if ad.endswith('+') else -1
                    ce_raw = getattr(r, 'collision_energy_ev', None)
                    ce_v = np.nan
                    if ce_raw is not None:
                        try:
                            arr = np.asarray(ce_raw, dtype=np.float64).ravel()
                            arr = arr[np.isfinite(arr)]
                            if len(arr):
                                ce_v = float(arr.mean())
                        except Exception:
                            ce_v = np.nan
                    d_items.append(dict(mz=pm_, it=pi_, prec=float(r.precursor_mz), adduct_ix=dr_chem.adduct_index(ad),
                                        ce=0.0 if np.isnan(ce_v) else ce_v, ce_known=0.0 if np.isnan(ce_v) else 1.0,
                                        n_merged=1, mode=float(md_)))
                    d_mids.append(str(mid_))
                    if dr_spec is not None:
                        raw_sp.append((mz_, it_, float(r.precursor_mz), ad, md_, ce_v))
                if dr_spec is not None and raw_sp:
                    for md_ in (1, -1):
                        sub_ = [x for x in raw_sp if x[4] == md_]
                        if not sub_:
                            continue
                        mm_, ii_ = dr_spec.merge_spectra([(x[0], x[1]) for x in sub_])
                        prec_ = float(np.median([x[2] for x in sub_]))
                        pm_, pi_ = dr_fpnet.prep_peaks(mm_, ii_, prec_)
                        ces_ = [x[5] for x in sub_ if np.isfinite(x[5])]
                        ads_ = [x[3] for x in sub_]
                        ad_ = max(ads_, key=ads_.count)
                        d_items_m.append(dict(mz=pm_, it=pi_, prec=prec_, adduct_ix=dr_chem.adduct_index(ad_),
                                              ce=float(np.mean(ces_)) if ces_ else 0.0, ce_known=1.0 if ces_ else 0.0,
                                              n_merged=min(len(sub_), 8), mode=float(md_)))
                        d_mids_m.append(str(mid_))
            dnet = dr_model.load_dreams_fp(ckpt_p, device=dev)
            dtype_d = dr_fpnet.autocast_dtype(dev)
            def _run_dr(its_):
                outs_ = []
                with torch.no_grad():
                    for s_ in range(0, len(its_), 64):
                        args_d = dr_fpnet.collate(its_[s_:s_ + 64], dev)
                        with torch.autocast('cuda', dtype=dtype_d, enabled=(dev == 'cuda')):
                            zd_, _ = dnet(*args_d)
                        outs_.append(zd_.float().cpu().numpy())
                return np.concatenate(outs_, axis=0) if outs_ else None
            Z_dr = _run_dr(d_items)
            Z_dr_m = _run_dr(d_items_m) if d_items_m else None
            del dnet
            if dev == 'cuda':
                torch.cuda.empty_cache()
            if Z_dr is not None:
                sp_map = {}
                for i_, m_ in enumerate(d_mids):
                    sp_map.setdefault(m_, []).append(i_)
                if Z_dr_m is not None:
                    sp_map_m = {}
                    for i_, m_ in enumerate(d_mids_m):
                        sp_map_m.setdefault(m_, []).append(i_)
                    dr_zby = {m_: (0.5 * (Z_dr[ii_].mean(0) + Z_dr_m[sp_map_m[m_]].mean(0)) if m_ in sp_map_m else Z_dr[ii_].mean(0))
                              for m_, ii_ in sp_map.items()}
                    dr_merged_ok = True
                else:
                    dr_zby = {m_: Z_dr[ii_].mean(0) for m_, ii_ in sp_map.items()}
                dr_ok = True
        except Exception as e:
            print(f'[brics] dreams init failed (fallback to fragnet+z): {type(e).__name__}: {e}', flush=True)

    # Vicini spettrali dentro il test (congeneri dello stesso estratto)
    nbr = {}
    qm = [m for m in Q if m in base_by]
    if len(qm) > 1:
        def _q_vec(v_):
            a_ = np.asarray(v_, np.float64)
            return a_.mean(0) if a_.ndim == 2 else a_
        E = np.stack([_q_vec(Q[m][0]) for m in qm])
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        C = E @ E.T
        np.fill_diagonal(C, -1.0)
        for i, m in enumerate(qm):
            nbr[m] = [qm[j] for j in np.argsort(-C[i], kind='stable')[:6]]

    # Indice parenti spettrali nel train (come guided_gen.py)
    lib_dir = os.path.dirname(_own_find(roots, 'lib_meta.parquet'))
    s_mz = np.memmap(os.path.join(lib_dir, 'mz.f32'), dtype=np.float32, mode='r')
    s_in = np.memmap(os.path.join(lib_dir, 'inten.f16'), dtype=np.float16, mode='r')
    s_off = np.load(os.path.join(lib_dir, 'offsets.npy'))
    lib = pd.read_parquet(os.path.join(lib_dir, 'lib_meta.parquet'))
    extra = pd.read_parquet(os.path.join(lib_dir, 'extra_cands.parquet'), columns=['ik14', 'smiles', 'mass'])
    ik2smi = dict(zip(extra.ik14.to_numpy(), extra.smiles.to_numpy()))
    _rag_mass, _rag_smi, _rag_rxns, _rag_fp_cache = None, None, None, {}
    _fp_zby, _fp_pfp, _fp_mass, _fp_smi, _fp_nbits = {}, None, None, None, 0
    if USE_RAGB and ecfp_hset:
        _ex_s = extra.dropna(subset=['smiles', 'mass']).sort_values('mass', kind='mergesort')
        _rag_mass = _ex_s['mass'].to_numpy(np.float64)
        _rag_smi = _ex_s['smiles'].to_numpy()
        _rag_specs = [
            (14.015650, ['[C,N,O;!H0:1]>>[*:1]C']), (-14.015650, ['[C,N,O:1]-[CH3]>>[*:1]']),
            (15.994915, ['[c,C;!H0:1]>>[*:1]O', '[#7;H0,H1;!+:1]>>[*:1]=O']),
            (-15.994915, ['[c,C:1]-[OH]>>[*:1]', '[#7:1]=O>>[*:1]']),
            (2.015650, ['[C:1]=[C:2]>>[C:1]-[C:2]', '[C:1]=[O:2]>>[C:1]-[O:2]']),
            (-2.015650, ['[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]', '[C;!H0:1]-[O;H1:2]>>[C:1]=[O:2]']),
            (18.010565, ['[C:1]=[C:2]>>[C:1]([O])-[C:2]']), (-18.010565, ['[C;!H0:1]-[C:2]-[OH]>>[C:1]=[C:2]']),
            (30.010565, ['[c,C;!H0:1]>>[*:1]OC']), (-30.010565, ['[c,C:1]-O[CH3]>>[*:1]']),
            (42.010565, ['[O,N;!H0:1]>>[*:1]C(=O)C']), (-42.010565, ['[O,N:1]-C(=O)[CH3]>>[*:1]']),
            (43.989829, ['[c,C;!H0:1]>>[*:1]C(=O)O']), (-43.989829, ['[c,C:1]-C(=O)[OH]>>[*:1]']),
        ]
        _rag_rxns = [(dm_, [AllChem.ReactionFromSmarts(s_) for s_ in smas_]) for dm_, smas_ in _rag_specs]
        # Optional zero-cost FPNet-Bayes retriever (uses precomputed analog_logits.npz + casmi26-v2-pool/pool_fp.npy)
        try:
            _alog_p = os.path.join(work_dir, 'analog_logits.npz')
            if os.path.isfile(_alog_p):
                _pfp_hits = []
                for rt_ in roots:
                    _pfp_hits.extend(glob.glob(os.path.join(rt_, '**', 'casmi26-v2-pool', 'pool_fp.npy'), recursive=True))
                if not _pfp_hits:
                    for rt_ in roots:
                        _pfp_hits.extend(glob.glob(os.path.join(rt_, '**', 'pool_fp.npy'), recursive=True))
                if _pfp_hits:
                    _pfp_p = sorted(_pfp_hits, key=len)[0]
                    _pmeta_p = os.path.join(os.path.dirname(_pfp_p), 'pool_meta.parquet')
                    if os.path.isfile(_pmeta_p):
                        _zn = np.load(_alog_p, allow_pickle=True)
                        _zks = [str(k_) for k_ in _zn['keys']]
                        _zab = np.asarray(_zn['ab'], np.float32)
                        _zf0 = np.asarray(_zn['f0'], np.float32) if ('f0' in _zn and _zn['f0'].shape == _zab.shape) else None
                        _zcomb = ((2.0 * _zab + _zf0) / 3.0) if _zf0 is not None else _zab
                        _nb_f = int(_zcomb.shape[1])
                        _pfp_arr = np.load(_pfp_p, mmap_mode='r')
                        _pm_cols = pq.ParquetFile(_pmeta_p).schema_arrow.names
                        if _pfp_arr.ndim == 2 and _pfp_arr.shape[1] * 8 >= _nb_f and 'mass' in _pm_cols:
                            _use_c = ['mass', 'smiles'] if 'smiles' in _pm_cols else (['mass', 'key'] if 'key' in _pm_cols else [])
                            if _use_c:
                                _pm_df = pd.read_parquet(_pmeta_p, columns=_use_c)
                                if len(_pm_df) == _pfp_arr.shape[0]:
                                    _pm_m = _pm_df['mass'].to_numpy(np.float64)
                                    if len(_pm_m) > 1 and bool(np.all(_pm_m[:-1] <= _pm_m[1:])):
                                        _fp_mass = _pm_m
                                        _fp_smi = _pm_df['smiles'].to_numpy() if 'smiles' in _pm_cols else np.array(
                                            [ik2smi.get(str(k_), '') for k_ in _pm_df['key'].to_numpy()], dtype=object)
                                        _fp_pfp = _pfp_arr
                                        _fp_nbits = _nb_f
                                        _fp_zby = {k_: _zcomb[i_] for i_, k_ in enumerate(_zks)}
        except Exception as _fe:
            print(f'[brics] ragb fpnet init skipped (fallback CLIP-8): {type(_fe).__name__}: {_fe}', flush=True)
            _fp_zby, _fp_pfp = {}, None

    def ragb_ops(mid_, target_mass, tol_, qv_list, known_set, top_p=8, max_out=110):
        """Sprint #4 ChanB: Union CLIP-4 + FPNet-Bayes-4 (fallback CLIP-8) on 720k pool (0 MB upload!)."""
        out_ = {}
        if _rag_mass is None or not qv_list:
            return out_
        zv_ = _fp_zby.get(str(mid_)) if (_fp_pfp is not None and _fp_zby) else None
        k_clip = max(1, top_p // 2) if zv_ is not None else top_p
        k_fp = (top_p - k_clip) if zv_ is not None else 0
        for dm_, rlist_ in _rag_rxns:
            if len(out_) >= max_out:
                break
            nm_t = target_mass - dm_
            if nm_t < 60.0:
                continue
            top_clip = []
            lo_ = int(np.searchsorted(_rag_mass, nm_t - tol_, side='left'))
            hi_ = int(np.searchsorted(_rag_mass, nm_t + tol_, side='right'))
            if hi_ > lo_:
                sl_smis = _rag_smi[lo_:hi_]
                if len(sl_smis) > 250:
                    sl_smis = sl_smis[np.linspace(0, len(sl_smis) - 1, 250, dtype=np.int64)]
                cand_s, cand_f = [], []
                for sm_ in sl_smis:
                    sm_ = str(sm_)
                    if sm_ in _rag_fp_cache:
                        fp_ = _rag_fp_cache[sm_]
                    else:
                        m_ = Chem.MolFromSmiles(sm_) if (sm_ and len(sm_) <= 220 and '.' not in sm_) else None
                        fp_ = gen.GetFingerprintAsNumPy(m_) if (m_ is not None and m_.GetNumHeavyAtoms() <= 75) else None
                        if len(_rag_fp_cache) < 250000:
                            _rag_fp_cache[sm_] = fp_
                    if fp_ is not None:
                        cand_s.append(sm_); cand_f.append(fp_)
                if cand_f:
                    if len(cand_f) > k_clip:
                        with torch.no_grad():
                            xf_ = torch.from_numpy(np.stack(cand_f)).float().to(dev)
                            sc_ = torch.zeros(len(cand_f), device=dev)
                            for (_, _, mnet_), qv_ in zip(nets, qv_list):
                                sc_ += _own_score_q(F.normalize(mnet_(xf_), dim=1), qv_)
                            sel_ = torch.topk(sc_, k=k_clip).indices.cpu().numpy()
                        top_clip = [cand_s[i_] for i_ in sel_]
                    else:
                        top_clip = cand_s
            top_fp = []
            if k_fp > 0:
                lo_f = int(np.searchsorted(_fp_mass, nm_t - tol_, side='left'))
                hi_f = int(np.searchsorted(_fp_mass, nm_t + tol_, side='right'))
                if hi_f > lo_f:
                    best_sc, best_ix = [], []
                    for bs_ in range(lo_f, hi_f, 2000):
                        be_ = min(bs_ + 2000, hi_f)
                        Fb_ = np.unpackbits(np.asarray(_fp_pfp[bs_:be_]), axis=1)[:, :_fp_nbits].astype(np.float32)
                        scb_ = Fb_ @ zv_
                        tk_ = min(k_fp * 3, len(scb_))
                        ord_b = np.argpartition(-scb_, tk_ - 1)[:tk_] if len(scb_) > tk_ else np.arange(len(scb_))
                        for j_ in ord_b:
                            best_sc.append(float(scb_[j_])); best_ix.append(bs_ + int(j_))
                    for o_ in np.argsort(-np.asarray(best_sc)):
                        sm_f = str(_fp_smi[best_ix[o_]])
                        if sm_f and sm_f != 'None' and sm_f != 'nan' and len(sm_f) <= 220 and '.' not in sm_f:
                            top_fp.append(sm_f)
                            if len(top_fp) >= k_fp:
                                break
            top_smis = list(dict.fromkeys(top_clip + top_fp))
            if not top_smis:
                continue
            for sm_p in top_smis:
                if len(out_) >= max_out:
                    break
                pm_ = Chem.MolFromSmiles(sm_p)
                if pm_ is None or pm_.GetNumHeavyAtoms() > 75:
                    continue
                for rxn_ in rlist_:
                    try:
                        prods_ = rxn_.RunReactants((pm_,))
                    except Exception:
                        continue
                    for pr_ in prods_[:12]:
                        nm_ = pr_[0]
                        try:
                            Chem.SanitizeMol(nm_)
                            if len(Chem.GetMolFrags(nm_)) != 1:
                                continue
                            if abs(Descriptors.ExactMolWt(nm_) - target_mass) > tol_:
                                continue
                            Chem.RemoveStereochemistry(nm_)
                            ik_ = Chem.MolToInchiKey(nm_)[:14]
                            if ik_ and ik_ not in known_set and ik_ not in out_ and _ecfp_seen_mol(nm_) >= 0.999999:
                                out_[ik_] = Chem.MolToSmiles(nm_, isomericSmiles=False)
                                if len(out_) >= max_out:
                                    break
                        except Exception:
                            continue
        return out_

    rs = np.random.RandomState(0)
    sub_l = lib.iloc[rs.permutation(len(lib))]
    sub_l = sub_l[sub_l.groupby(['ik14', 'pos']).cumcount() < 4].sort_values('row_id').reset_index(drop=True)
    a_code, a_name = pd.factorize(sub_l.ik14)
    a_lib = {}
    for pol in (True, False):
        kk = np.flatnonzero(sub_l.pos.to_numpy() == pol)
        rows_l, pmz_l = sub_l.row_id.to_numpy()[kk], sub_l.precursor_mz.to_numpy()[kk].astype(np.float64)
        parts = []
        for c0 in range(0, len(kk), 100_000):
            rr_ = rows_l[c0:c0 + 100_000]
            st_, ln_ = s_off[rr_], s_off[rr_ + 1] - s_off[rr_]
            tot_p = int(ln_.sum())
            if not tot_p:
                continue
            lo_p = int(st_[0])
            hi_p = int(st_[-1] + ln_[-1])
            mz_sl = np.asarray(s_mz[lo_p:hi_p])
            in_sl = np.asarray(s_in[lo_p:hi_p])
            own_ = np.repeat(np.arange(len(rr_)), ln_)
            flat = np.repeat((st_ - lo_p) - np.r_[0, np.cumsum(ln_)[:-1]], ln_) + np.arange(tot_p)
            parts.append(_own_analog_matrix(own_, mz_sl[flat], in_sl[flat], pmz_l[c0:c0 + 100_000], len(rr_)))
        if parts:
            a_lib[pol] = (sparse.vstack(parts).T.tocsr(), a_code[kk])

    def _fragnet_bhat_ent(net_, smiles_, specs_, dev_, batch_=64, max_frag_=2000):
        """Singolo passaggio GPU fattorizzato + FP16: ritorna (bhat_v1 [N], ent_sqrt [N]) preservando p_unexp."""
        import math as _m
        _log4 = _m.log(4.0)
        sp_ = []
        for it_ in specs_:
            mz_, in_, pmz_, ad_ = it_[:4]
            m_, w_ = spectrum(mz_, in_, float(pmz_))
            if len(m_):
                cv_ = cond_vector(float(pmz_), *ce_stats(it_[4]), it_[5] if len(it_) > 5 else True) if len(it_) > 4 else None
                sp_.append((m_, w_, str(ad_), cv_))
        if not sp_ or not smiles_:
            nan_ = np.full(len(smiles_), np.nan)
            return nan_, nan_.copy()
        graphs_ = _featurize_smiles_list(smiles_, max_frag_)
        def _sh(p_):
            return -(torch.where(p_ > 1e-12, p_ * torch.log(p_.clamp(min=1e-12)), torch.zeros_like(p_))).sum(1)
        S_ = len(sp_)
        npk_ = max(len(m_) for m_, *_ in sp_)
        sp_mz = torch.full((S_, npk_), 1e9, dtype=torch.float64, device=dev_)
        sp_w = torch.zeros((S_, npk_), dtype=torch.float32, device=dev_)
        sp_sh = torch.zeros((S_, NS), dtype=torch.float64, device=dev_)
        sp_pos = torch.zeros((S_,), dtype=torch.long, device=dev_)
        sp_cv = torch.zeros((S_, NC), dtype=torch.float32, device=dev_)
        for si_, (m_, w_, ad_, cv_) in enumerate(sp_):
            sp_mz[si_, :len(m_)] = torch.from_numpy(m_)
            sp_w[si_, :len(m_)] = torch.from_numpy(w_).float()
            sp_sh[si_] = torch.from_numpy(shift_vector(ad_))
            sp_pos[si_] = int(ad_.endswith('+')) + 2 * int(ad_ in METALS)
            if cv_ is not None:
                sp_cv[si_] = torch.from_numpy(np.asarray(cv_, np.float32))
        sp_o = sp_w / sp_w.sum(1, keepdim=True).clamp(min=1e-9)
        sp_ho = _sh(sp_o)
        sp_sh_clean = torch.where(torch.isinf(sp_sh), torch.zeros_like(sp_sh), sp_sh)
        sp_sh_inf = torch.isinf(sp_sh)
        use_amp = (str(dev_).startswith('cuda') and torch.cuda.is_available())
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                sp_cond = net_.cond(sp_pos)
                if net_.cemlp is not None:
                    sp_cond = sp_cond + net_.cemlp(sp_cv.to(sp_cond.dtype))
        out_b = np.full(len(smiles_), np.nan)
        out_e = np.full(len(smiles_), np.nan)
        gs_, idx_ = [], []
        def _fl():
            if not gs_:
                return
            B_ = len(gs_)
            n_ = max(len(g_['x']) for g_ in gs_)
            nb_ = max(len(g_['ea']) for g_ in gs_)
            nf_ = max(len(g_['cut']) for g_ in gs_)
            x_ = torch.zeros(B_, n_, 6, dtype=torch.long)
            amask_ = torch.zeros(B_, n_, dtype=torch.bool)
            am_ = torch.zeros(B_, n_, dtype=torch.float64)
            ea_, eb_ = torch.zeros(B_, nb_, dtype=torch.long), torch.zeros(B_, nb_, dtype=torch.long)
            ef_ = torch.zeros(B_, nb_, 2, dtype=torch.long)
            bmask_ = torch.zeros(B_, nb_, dtype=torch.bool)
            bits_ = torch.zeros(B_, nf_, n_, dtype=torch.bool)
            cut_ = torch.zeros(B_, nf_, dtype=torch.long)
            fmask_ = torch.zeros(B_, nf_, dtype=torch.bool)
            for i_, g_ in enumerate(gs_):
                a_, b__, f_ = len(g_['x']), len(g_['ea']), len(g_['cut'])
                x_[i_, :a_], amask_[i_, :a_], am_[i_, :a_] = torch.from_numpy(g_['x']), True, torch.from_numpy(g_['am'])
                ea_[i_, :b__], eb_[i_, :b__], ef_[i_, :b__], bmask_[i_, :b__] = torch.from_numpy(g_['ea']), torch.from_numpy(g_['eb']), torch.from_numpy(g_['ef']), True
                bits_[i_, :f_, :a_], cut_[i_, :f_], fmask_[i_, :f_] = torch.from_numpy(g_['bits']), torch.from_numpy(g_['cut']), True
            x_, amask_, am_ = x_.to(dev_), amask_.to(dev_), am_.to(dev_)
            ea_, eb_, ef_, bmask_ = ea_.to(dev_), eb_.to(dev_), ef_.to(dev_), bmask_.to(dev_)
            bits_, cut_, fmask_ = bits_.to(dev_), cut_.to(dev_), fmask_.to(dev_)
            with torch.no_grad():
                fmass_ = (bits_.double() * am_[:, None, :]).sum(-1)
                with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                    h_ = sum(em_(x_[..., i_]) for i_, em_ in enumerate(net_.emb)) * amask_[..., None]
                    e_ = sum(bm_(ef_[..., i_]) for i_, bm_ in enumerate(net_.bemb)) * bmask_[..., None]
                    d_ = h_.shape[-1]
                    ia_, ib_ = ea_[..., None].expand(-1, -1, d_), eb_[..., None].expand(-1, -1, d_)
                    for lin_, norm_ in zip(net_.gnn, net_.norm):
                        ma_ = (h_.gather(1, ia_) + e_) * bmask_[..., None]
                        mb_ = (h_.gather(1, ib_) + e_) * bmask_[..., None]
                        agg_ = torch.zeros_like(h_).scatter_add(1, ib_, ma_).scatter_add(1, ia_, mb_)
                        h_ = norm_(h_ + lin_(h_ + agg_)) * amask_[..., None]
                    M_ = bits_.to(h_.dtype)
                    frag_ = M_ @ h_
                    comp_ = h_.sum(1, keepdim=True) - frag_
                    eb__ = net_.bond(torch.cat([h_.gather(1, ia_) + h_.gather(1, ib_), e_], -1)) * bmask_[..., None]
                    ina_ = bits_.gather(2, ea_[:, None, :].expand(-1, nf_, -1))
                    inb_ = bits_.gather(2, eb_[:, None, :].expand(-1, nf_, -1))
                    cutv_ = ((ina_ != inb_) & bmask_[:, None, :]).to(eb__.dtype) @ eb__
                    size_ = M_.sum(-1, keepdim=True)
                    tot_ = amask_.sum(1).to(h_.dtype)[:, None, None]
                    cut_e = net_.cutemb((cut_ - 1).clamp(0, 2))
                    f1_, f2_ = frag_ / tot_, comp_ / tot_
                    f4_ = frag_ / size_.clamp(min=1)
                    s1_, s2_ = size_ / tot_, 1 - size_ / tot_
                sb_sum = torch.zeros(B_, device=dev_, dtype=torch.float32)
                se_sum = torch.zeros(B_, device=dev_, dtype=torch.float32)
                for si_ in range(S_):
                    with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                        c_ = sp_cond[si_][None, None, :] + cut_e
                        logit_ = net_.head(torch.cat([f1_, f2_, cutv_, c_, f4_, s1_, s2_], -1))
                    dead_ = ~fmask_[..., None] | sp_sh_inf[si_][None, None, :]
                    logit_ = logit_.float().masked_fill(dead_, float('-inf'))
                    p_ = torch.softmax(logit_.reshape(B_, -1), 1)
                    ion_ = (fmass_[..., None] + sp_sh_clean[si_][None, None, :]).reshape(B_, -1)
                    mz_ = sp_mz[si_].unsqueeze(0).expand(B_, -1).contiguous()
                    j_ = torch.searchsorted(mz_, ion_).clamp(max=npk_ - 1)
                    jl_ = (j_ - 1).clamp(min=0)
                    dr_, dl_ = (mz_.gather(1, j_) - ion_).abs(), (mz_.gather(1, jl_) - ion_).abs()
                    near_ = torch.where(dl_ < dr_, jl_, j_)
                    dist_ = torch.minimum(dl_, dr_)
                    hit_ = dist_ <= torch.maximum(ion_ * 10.0 * 1e-6, torch.full_like(ion_, 0.002))
                    pk_ = torch.zeros(B_, npk_, device=dev_).scatter_add(1, near_, p_ * hit_)
                    o_ = sp_o[si_][None, :]
                    sb_sum += torch.sqrt(o_ * pk_).sum(1)
                    pu_ = (1.0 - pk_.sum(1)).clamp(min=0.0)
                    hp_ = _sh(pk_) - torch.where(pu_ > 1e-12, pu_ * torch.log(pu_.clamp(min=1e-12)), torch.zeros_like(pu_))
                    mx_ = 0.5 * (o_ + pk_)
                    mu_ = 0.5 * pu_
                    hm_ = _sh(mx_) - torch.where(mu_ > 1e-12, mu_ * torch.log(mu_.clamp(min=1e-12)), torch.zeros_like(mu_))
                    se_sum += (1.0 - (2.0 * hm_ - sp_ho[si_] - hp_) / _log4).clamp(0.0, 1.0)
                out_b[idx_] = (sb_sum / S_).cpu().numpy()
                out_e[idx_] = (se_sum / S_).cpu().numpy()
            gs_.clear(); idx_.clear()
        for i_, g_ in enumerate(graphs_):
            if g_ is None:
                continue
            gs_.append(g_); idx_.append(i_)
            if len(gs_) >= batch_:
                _fl()
        _fl()
        return out_b, out_e

    audit = dict(brics_setup_s=round(time.monotonic() - t0, 1), brics_dreams=dr_ok, brics_merged=dr_merged_ok,
                 brics_w_dreams=float(W_DREAMS), brics_pos=bool(USE_POS), brics_db=bool(USE_DB or USE_DB_EF or USE_DB2),
                 brics_db2=bool(USE_DB2), brics_v2b=bool(fnet2 is not None), brics_v2c=bool(fnet2c is not None), brics_v3=bool(fnet3 is not None), brics_v3cf=bool(USE_V3CF and fnet3 is not None), brics_ent=bool(USE_ENT), brics_w_gl=float(W_GL), brics_w_z=float(W_Z),
                 brics_w_ecfp=float(W_ECFP), brics_ecfp_keys=(len(ecfp_hset) if ecfp_hset else 0), brics_sw2=bool(USE_SW2), brics_sw2_pen=float(SW2_PEN),
                 brics_ragb=bool(USE_RAGB), brics_ragb_pen=float(RAGB_PEN), brics_anc=bool(ANC_DB2), brics_lse=bool(USE_LSE),
                 brics_ragb_fpnet=bool(_fp_pfp is not None and bool(_fp_zby)), brics_ragb_fpnet_mols=0,
                 brics_db_ef=bool(USE_DB_EF), brics_done=0, brics_skipped_lib=0, brics_skipped_time=0, brics_with_props=0,
                 brics_failed=0, brics_total_scored=0, brics_pos_added=0, brics_db_ef_added=0, brics_hcap_added=0,
                 brics_delta_added=0, brics_sw2_added=0, brics_ragb_added=0, brics_gl_covered=0, brics_gl_scored=0, brics_gl_s=0.0)
    out, gl_pool = {}, {}
    _m_groups = list(te.groupby('molecule_id', sort=False))
    def _lib_key(mg_):
        d_ = by.get(mg_[0])
        if d_ is None or not len(d_['libc']):
            return 0.0
        return float(np.nan_to_num(d_['libc']).max())
    _m_groups.sort(key=_lib_key)   # vere Classe 3 (libc piu' basso) elaborate per prime!
    for mid, g in _m_groups:
        d = by.get(mid)
        if d is None or mid not in Q:
            continue
        if (time.time() - born) / 3600 > DEADLINE_H:
            audit['brics_skipped_time'] += 1
            continue
        try:
            if len(d['libc']) and float(np.nan_to_num(d['libc']).max()) >= LIB_SKIP:
                audit['brics_skipped_lib'] += 1
                continue
            mass = float(d['mass'])
            if mass > 1200.0:
                continue
            tol = mass * PPM * 1e-6
            base = base_by.get(mid, [])
            ok = np.asarray(d['ok'], bool)
            ord_own = [j for j in np.argsort(-d['score'], kind='stable') if ok[j]]
            own_top = [d['smiles'][j] for j in ord_own[:15]]
            # parenti spettrali nel train
            bestrel = {}
            for pol, (LT, codes) in a_lib.items():
                gq = g[g.adduct.astype(str).str.endswith('+') == pol].head(6)
                if not len(gq):
                    continue
                mzs = [np.asarray(r.ms2_mzs, np.float64) for r in gq.itertuples(index=False)]
                its = [np.asarray(r.ms2_normalized_intensities, np.float64) for r in gq.itertuples(index=False)]
                own_ = np.repeat(np.arange(len(mzs)), [len(m) for m in mzs])
                S = (_own_analog_matrix(own_, np.concatenate(mzs), np.concatenate(its), gq.precursor_mz.to_numpy(np.float64), len(mzs)) @ LT).toarray()
                if S.shape[1] < 2:
                    continue
                kk = min(60, S.shape[1] - 1)
                for row in S:
                    for j in np.argpartition(-row, kk)[:kk]:
                        if row[j] > bestrel.get(codes[j], 0.0):
                            bestrel[codes[j]] = float(row[j])
            rel_smis = [ik2smi[a_name[c]] for c in sorted(bestrel, key=bestrel.get, reverse=True)[:15] if a_name[c] in ik2smi]
            t_seeds = [s for o in nbr.get(mid, ()) for s in base_by.get(o, ())[:2]]
            seeds = list(dict.fromkeys(base[:20] + own_top + rel_smis + t_seeds))

            # Estrazione mattoni e ricerca binaria coppie a massa esatta
            pmap = {smi: (rm, az, 1) for smi, rm, az in cap_info}
            for s in seeds:
                for smi, rm, az in decomp(s):
                    if smi in pmap:
                        pmap[smi] = (rm, az, pmap[smi][2] + 1)
                    else:
                        pmap[smi] = (rm, az, 1)
            if len(pmap) < 2:
                continue
            items = sorted(pmap.items(), key=lambda kv: kv[1][0])
            p_smis = [kv[0] for kv in items]
            p_mass = np.array([kv[1][0] for kv in items], np.float64)
            p_az = np.array([kv[1][1] for kv in items], np.int32)
            p_freq = np.array([kv[1][2] for kv in items], np.int32)

            pairs = []
            np_ = len(p_mass)
            for i in range(np_):
                need = mass - p_mass[i]
                if need < p_mass[i] - tol:
                    break
                lo = max(int(np.searchsorted(p_mass, need - tol, side='left')), i)
                hi = int(np.searchsorted(p_mass, need + tol, side='right'))
                for j in range(lo, hi):
                    if bond_ok(int(p_az[i]), int(p_az[j])):
                        pairs.append((int(p_freq[i] + p_freq[j]), i, j))
            if not pairs and not USE_POS and not USE_DB and not USE_DB_EF and not USE_DB2:
                audit['brics_done'] += 1
                continue
            pairs.sort(reverse=True)

            # Chiavi gia' presenti nella base o nella nostra top-25
            known_k = set()
            for s in base:
                m_ = Chem.MolFromSmiles(s) if s else None
                if m_ is not None:
                    known_k.add(Chem.MolToInchiKey(m_)[:14])
            for j in ord_own[:25]:
                known_k.add(str(d['ident'][j]))

            mcache, fresh = {}, {}
            for _, i, j in pairs:
                if len(fresh) >= MAX_CANDS:
                    break
                if i not in mcache:
                    mcache[i] = Chem.MolFromSmiles(p_smis[i])
                if j not in mcache:
                    mcache[j] = Chem.MolFromSmiles(p_smis[j])
                mol = join_pair(mcache[i], mcache[j])
                if mol is None:
                    continue
                try:
                    ik = Chem.MolToInchiKey(mol)[:14]
                    if ik and ik not in known_k and ik not in fresh:
                        fresh[ik] = Chem.MolToSmiles(mol, isomericSmiles=False)
                except Exception:
                    continue
            if USE_POS:
                pos_seeds = list(dict.fromkeys(base[:8] + own_top[:4]))
                p_extra = pos_isomers(pos_seeds, mass, tol, known_k | set(fresh.keys()), max_out=MAX_POS)
                if p_extra:
                    fresh.update(p_extra)
                    audit['brics_pos_added'] += len(p_extra)
            if USE_DB or USE_DB_EF or USE_DB2:
                db_seeds = list(dict.fromkeys(base[:12] + own_top[:4]))
                d_extra = rxn_exact_ops(db_seeds, _rxn_db_shift, mass, tol, known_k | set(fresh.keys()), max_out=30, per_seed=6)
                if d_extra:
                    fresh.update(d_extra)
                    audit['brics_db_ef_added'] += len(d_extra)
            if USE_DB2:
                rt_seeds = list(dict.fromkeys(rel_smis + t_seeds))[:25]
                h_extra = hcap_ops(rt_seeds, mass, tol, known_k | set(fresh.keys()), max_out=30)
                if h_extra:
                    fresh.update(h_extra)
                    audit['brics_hcap_added'] += len(h_extra)
                for dm_, rxns_, ps_, mo_ in _delta_specs:
                    matched_ = []
                    for rs_ in rt_seeds:
                        rm_m = Chem.MolFromSmiles(rs_) if rs_ else None
                        if rm_m is not None and rm_m.GetNumHeavyAtoms() <= 75 and abs((mass - Descriptors.ExactMolWt(rm_m)) - dm_) <= tol:
                            matched_.append(rs_)
                    if matched_:
                        dl_extra = rxn_exact_ops(matched_, rxns_, mass, tol, known_k | set(fresh.keys()),
                                                 max_out=mo_, per_seed=ps_, check_seed_mass=False)
                        if dl_extra:
                            fresh.update(dl_extra)
                            audit['brics_delta_added'] += len(dl_extra)
            if USE_DB_EF:
                ef_seeds = list(dict.fromkeys(base[:15] + own_top[:4]))
                e_extra = rxn_exact_ops(ef_seeds, _rxn_ester_flip, mass, tol, known_k | set(fresh.keys()), max_out=10, per_seed=3)
                if e_extra:
                    fresh.update(e_extra)
                    audit['brics_db_ef_added'] += len(e_extra)
            sw2_ks = set()
            if USE_SW2 and ecfp_hset:
                sw2_seeds = list(dict.fromkeys(base[:5] + own_top[:3]))
                sw_extra = sw2_ops(sw2_seeds, mass, tol, known_k | set(fresh.keys()))
                if sw_extra:
                    sw2_ks = set(sw_extra.keys())
                    fresh.update(sw_extra)
                    audit['brics_sw2_added'] += len(sw_extra)
            ragb_ks = set()
            if USE_RAGB and ecfp_hset:
                if _fp_pfp is not None and str(mid) in _fp_zby:
                    audit['brics_ragb_fpnet_mols'] += 1
                rg_extra = ragb_ops(mid, mass, tol, Q[mid], known_k | set(fresh.keys()))
                if rg_extra:
                    ragb_ks = set(rg_extra.keys())
                    fresh.update(rg_extra)
                    audit['brics_ragb_added'] += len(rg_extra)
            if not fresh:
                audit['brics_done'] += 1
                continue

            f_ks = list(fresh.keys())
            f_smis = [fresh[k] for k in f_ks]
            specs = [(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
                      float(r.precursor_mz), str(r.adduct), getattr(r, 'collision_energy_ev', None), True)
                     for r in g.head(SIM_SPEC).itertuples(index=False)]
            # Score con fragnet_xl su proposte BRICS + top-2 base + top-1 own (stessa scala grezza!)
            # Gate Rank-2 (db_max_fs, b1_fs) SEMPRE su bhat_v1; ranking interno guidato da v2b_norm o ent_sqrt se attivi!
            ref_smis = list(dict.fromkeys(base[:2] + own_top[:1]))
            n_b = len(ref_smis)
            f_rank_sc = None
            f_rank_s3 = None
            if fnet2 is not None and fnet3 is not None:
                all_fs, all_v2, all_v2c, all_v3 = fragnet_v1_v2b_scores(fnet, fnet2, ref_smis + f_smis, specs, dev, net2c=fnet2c, net3=fnet3)
                f_rank_s = all_v2[n_b:]
                f_rank_sc = all_v2c[n_b:] if fnet2c is not None else None
                f_rank_s3 = all_v3[n_b:]
            elif fnet2 is not None and fnet2c is not None:
                all_fs, all_v2, all_v2c = fragnet_v1_v2b_scores(fnet, fnet2, ref_smis + f_smis, specs, dev, net2c=fnet2c)
                f_rank_s = all_v2[n_b:]
                f_rank_sc = all_v2c[n_b:]
            elif fnet2 is not None:
                all_fs, all_v2 = fragnet_v1_v2b_scores(fnet, fnet2, ref_smis + f_smis, specs, dev)
                f_rank_s = all_v2[n_b:]
            elif USE_ENT:
                all_fs, all_ent = _fragnet_bhat_ent(fnet, ref_smis + f_smis, specs, dev)
                f_rank_s = all_ent[n_b:]
            else:
                all_fs = fragnet_scores(fnet, ref_smis + f_smis, specs, dev)
                f_rank_s = all_fs[n_b:]
            db_fs = all_fs[:n_b]
            f_fs = all_fs[n_b:]
            db_max_fs = float(np.nanmax(db_fs)) if n_b and np.isfinite(db_fs).any() else 0.0
            if fnet2 is not None and fnet3 is not None:
                _e3_stk = np.vstack([all_v2, all_v2c, all_v3]) if fnet2c is not None else np.vstack([all_v2, all_v3])
                _e3_cnt = np.isfinite(_e3_stk).sum(axis=0)
                _e3_all = np.where(_e3_cnt > 0, np.nansum(_e3_stk, axis=0) / np.maximum(_e3_cnt, 1), np.nan)
                db_e3 = _e3_all[:n_b]
                f_e3 = _e3_all[n_b:]
                db_max_e3 = float(np.nanmax(db_e3)) if n_b and np.isfinite(db_e3).any() else 0.0
            else:
                f_e3 = None
                db_max_e3 = 0.0

            # Score contrastivo (z) + raw cosine (per Multi-Signal Gate) + opz. grammatica chimica locale ECFP-2 seen>=1
            fps = np.zeros((len(f_smis), nets[0][2][0].in_features), np.uint8)
            ok_f = np.zeros(len(f_smis), bool)
            ec_raw = np.full(len(f_smis), np.nan, np.float64) if (float(W_ECFP) > 0.0 and ecfp_hset) else None
            for j_, s_ in enumerate(f_smis):
                m_ = Chem.MolFromSmiles(s_)
                if m_ is not None:
                    fps[j_], ok_f[j_] = gen.GetFingerprintAsNumPy(m_), True
                    if ec_raw is not None:
                        ec_raw[j_] = 1.0 if (f_ks[j_] in sw2_ks or f_ks[j_] in ragb_ks) else _ecfp_seen_mol(m_)
            zf = np.zeros(len(f_smis), np.float64)
            f_cos = np.full(len(f_smis), np.nan, np.float64)
            db_max_cos = -1.0
            if ok_f.any():
                with torch.no_grad():
                    xf = torch.from_numpy(fps).float().to(dev)
                    cos_sum = np.zeros(len(f_smis), np.float64)
                    for (_, _, mnet), qv in zip(nets, Q[mid]):
                        sv = _own_score_q(F.normalize(mnet(xf), dim=1), qv).cpu().numpy()
                        cos_sum += sv
                        if ok_f.sum() >= 2 and sv[ok_f].std() > 1e-9:
                            sv = (sv - sv[ok_f].mean()) / (sv[ok_f].std() + 1e-9)
                        zf += sv
                    f_cos[ok_f] = cos_sum[ok_f]
                    if ref_smis:
                        rfps_, rok_ = [], []
                        for s_ in ref_smis:
                            m_ = Chem.MolFromSmiles(s_) if s_ else None
                            if m_ is not None:
                                rfps_.append(gen.GetFingerprintAsNumPy(m_))
                        if rfps_:
                            rxf_ = torch.from_numpy(np.stack(rfps_)).float().to(dev)
                            rcos_ = np.zeros(len(rfps_), np.float64)
                            for (_, _, mnet), qv in zip(nets, Q[mid]):
                                rcos_ += _own_score_q(F.normalize(mnet(rxf_), dim=1), qv).cpu().numpy()
                            if np.isfinite(rcos_).any():
                                db_max_cos = float(np.nanmax(rcos_))
            ref_m = np.array([(k_ not in sw2_ks and k_ not in ragb_ks) for k_ in f_ks], bool) if ANC_DB2 else np.ones(len(f_ks), bool)
            def _zn_br(arr_, ok_m_):
                rm_ = ok_m_ & ref_m
                if rm_.sum() >= 2 and arr_[rm_].std() > 1e-9:
                    mu_, sd_ = arr_[rm_].mean(), arr_[rm_].std() + 1e-9
                    return np.where(ok_m_, (arr_ - mu_) / sd_, -5.0)
                if ok_m_.sum() >= 2 and arr_[ok_m_].std() > 1e-9:
                    mu_, sd_ = arr_[ok_m_].mean(), arr_[ok_m_].std() + 1e-9
                    return np.where(ok_m_, (arr_ - mu_) / sd_, -5.0)
                return np.where(ok_m_, arr_, -5.0)
            ok_s = np.isfinite(f_rank_s)
            f_fs_z = _zn_br(f_rank_s, ok_s)
            if f_rank_sc is not None and f_rank_s3 is not None:
                f_fs_z = (f_fs_z + _zn_br(f_rank_sc, np.isfinite(f_rank_sc)) + _zn_br(f_rank_s3, np.isfinite(f_rank_s3))) / 3.0
            elif f_rank_s3 is not None:
                f_fs_z = 0.5 * f_fs_z + 0.5 * _zn_br(f_rank_s3, np.isfinite(f_rank_s3))
            elif f_rank_sc is not None:
                ok_sc = np.isfinite(f_rank_sc)
                f_fs_z = 0.5 * f_fs_z + 0.5 * _zn_br(f_rank_sc, ok_sc)
            zf_z = _zn_br(zf, ok_f) if (ok_f.sum() >= 2 and zf[ok_f].std() > 1e-9) else np.zeros_like(zf)
            b1_dr, db_max_dr, dr_sd = -1e9, 1e9, 1.0
            if dr_ok and mid in dr_zby:
                zm_d = dr_zby[mid]
                def _dr_sc(sl_):
                    arr_ = np.full(len(sl_), np.nan, np.float64)
                    oki_ = []
                    for j_, s_ in enumerate(sl_):
                        if s_ not in dr_fpcache:
                            rf_ = dr_chem.raw_fingerprint(s_) if s_ else None
                            dr_fpcache[s_] = rf_[dr_bits].astype(np.float32) if rf_ is not None else None
                        if dr_fpcache[s_] is not None:
                            oki_.append(j_)
                    if oki_:
                        arr_[oki_] = (np.stack([dr_fpcache[sl_[j_]] for j_ in oki_]) @ zm_d).astype(np.float64)
                    return arr_
                ref_dr = _dr_sc(ref_smis) if ref_smis else np.array([np.nan])
                if np.isfinite(ref_dr).any():
                    db_max_dr = float(np.nanmax(ref_dr))
                dr_raw = _dr_sc(f_smis)
                ok_d = np.isfinite(dr_raw)
                if ok_d.sum() >= 2 and dr_raw[ok_d].std() > 1e-9:
                    dr_sd = float(max(dr_raw[ok_d].std(), 1.0))
                    dr_z = np.where(ok_d, (dr_raw - dr_raw[ok_d].mean()) / (dr_raw[ok_d].std() + 1e-9), -5.0)
                    comb = f_fs_z + float(W_DREAMS) * dr_z + 0.35 * zf_z
                else:
                    dr_raw = None
                    comb = f_fs_z + float(W_Z) * zf_z
            else:
                dr_raw = None
                comb = f_fs_z + float(W_Z) * zf_z
            if ec_raw is not None:
                ok_e = np.isfinite(ec_raw)
                if ok_e.sum() >= 2 and ec_raw[ok_e].std() > 1e-9:
                    ec_z = _zn_br(ec_raw, ok_e)
                    comb = comb + float(W_ECFP) * ec_z
            if sw2_ks and float(SW2_PEN) > 0.0:
                is_sw = np.array([k_ in sw2_ks for k_ in f_ks], np.float64)
                comb = comb - float(SW2_PEN) * is_sw
            if ragb_ks and float(RAGB_PEN) > 0.0:
                is_rg = np.array([k_ in ragb_ks for k_ in f_ks], np.float64)
                comb = comb - float(RAGB_PEN) * is_rg
            order = np.argsort(-comb, kind='stable')
            top_i = order[:10]
            b1_fs = float(f_fs[top_i[0]]) if np.isfinite(f_fs[top_i[0]]) else -1.0
            b1_e3 = float(f_e3[top_i[0]]) if (f_e3 is not None and np.isfinite(f_e3[top_i[0]])) else -1.0
            b1_cos = float(f_cos[top_i[0]]) if np.isfinite(f_cos[top_i[0]]) else np.nan
            if dr_raw is not None and np.isfinite(dr_raw[top_i[0]]):
                b1_dr = float(dr_raw[top_i[0]])
            out[mid] = dict(smiles=[f_smis[i] for i in top_i], keys=[f_ks[i] for i in top_i],
                            b1_fs=b1_fs, db_max_fs=db_max_fs, b1_e3=b1_e3, db_max_e3=db_max_e3,
                            b1_cos=b1_cos, db_max_cos=db_max_cos,
                            b1_dr=b1_dr, db_max_dr=db_max_dr, dr_sd=dr_sd,
                            n_fresh=len(fresh))
            if float(W_GL) > 0.0 and len(order) >= 2:
                t15_ = order[:15]
                ec15_ = np.array([ec_raw[i] for i in t15_], np.float64) if ec_raw is not None else None
                fe3_15_ = np.array([f_e3[i] for i in t15_], np.float64) if f_e3 is not None else None
                fcos_15_ = np.array([f_cos[i] for i in t15_], np.float64)
                gl_pool[mid] = ([f_smis[i] for i in t15_], [f_ks[i] for i in t15_],
                                np.array([comb[i] for i in t15_], np.float64),
                                np.array([f_fs[i] for i in t15_], np.float64), specs, ec15_, fe3_15_, fcos_15_)
            audit['brics_done'] += 1
            audit['brics_with_props'] += 1
            audit['brics_total_scored'] += len(fresh)
        except Exception as e:
            audit['brics_failed'] += 1
            if audit['brics_failed'] <= 5:
                print(f'[brics] {mid}: {type(e).__name__}: {e}', flush=True)

    del fnet, nets
    if fnet2 is not None:
        del fnet2
    if fnet2c is not None:
        del fnet2c
    if fnet3 is not None:
        del fnet3
    if dev == 'cuda':
        torch.cuda.empty_cache()

    # Opzionale: reranking ortogonale GLACIER H1N1 (solo POS: [M+H]+ o proxy [M+NH4]+/[M-H2O+H]+; MAI NEG o [M+Na]+)
    if float(W_GL) > 0.0 and gl_pool and (time.time() - born) / 3600 < (DEADLINE_H + 0.03):
        t_gl0 = time.monotonic()
        try:
            _gl_hits = []
            for rt_ in roots:
                _gl_hits.extend(glob.glob(os.path.join(rt_, '**', 'gl_runner.py'), recursive=True))
            _gl_hits = sorted([p for p in _gl_hits if 'glacier' in p.lower()], key=len)
            if _gl_hits:
                _gl_pkg = os.path.dirname(_gl_hits[0])
                _gl_sp = importlib.util.spec_from_file_location('_brics_gl_fuse', os.path.join(_gl_pkg, 'gl_fuse.py'))
                _gl_fuse = importlib.util.module_from_spec(_gl_sp)
                _gl_sp.loader.exec_module(_gl_fuse)
                _PR, _NH4, _H2O, _CUT = 1.007276, 18.033823, 18.010565, 1.5
                _gl_items = []
                for mid_, (sm15_, _k15, _c15, _f15, sps_, _ec15, _fe3, _fcos) in gl_pool.items():
                    real_h, prox = [], []
                    for sp_ in sps_:
                        mz_, in_, pmz_, ad_ = np.asarray(sp_[0], float), np.asarray(sp_[1], float), float(sp_[2]), str(sp_[3])
                        ce_raw = sp_[4] if len(sp_) > 4 else None
                        ce_v = None
                        if ce_raw is not None:
                            try:
                                _ca = np.asarray(ce_raw, float).ravel()
                                _ca = _ca[np.isfinite(_ca)]
                                if len(_ca):
                                    ce_v = float(_ca.mean())
                            except Exception:
                                ce_v = None
                        if ad_ == '[M+H]+':
                            real_h.append(dict(mz=mz_.tolist(), it=in_.tolist(), prec=pmz_, adduct='[M+H]+', mode='positive', ce=ce_v))
                        elif ad_ == '[M+NH4]+':
                            M_ = pmz_ - _NH4
                            k_ = (mz_ < (M_ + _PR - _CUT)) & (in_ > 0)
                            if k_.any():
                                prox.append(dict(mz=mz_[k_].tolist(), it=in_[k_].tolist(), prec=M_ + _PR, adduct='[M+H]+', mode='positive', ce=ce_v))
                        elif ad_ == '[M-H2O+H]+':
                            M_ = pmz_ + _H2O - _PR
                            k_ = (mz_ < (pmz_ - _CUT)) & (in_ > 0)
                            if k_.any():
                                prox.append(dict(mz=mz_[k_].tolist(), it=in_[k_].tolist(), prec=M_ + _PR, adduct='[M+H]+', mode='positive', ce=ce_v))
                    h1_ = real_h if real_h else prox
                    if h1_:
                        _gl_items.append(dict(mid=mid_, cands=sm15_, spectra=h1_))
                audit['brics_gl_covered'] = len(_gl_items)
                if _gl_items:
                    _ice_site = os.path.join(work_dir, 'ice_site')
                    _use_site = _ice_site if os.path.exists(os.path.join(_ice_site, '.ice_site_ok')) else 'none'
                    _ex_args = () if _use_site != 'none' else ('--any-rdkit',)
                    _rem_s = (DEADLINE_H + 0.06) * 3600.0 - (time.time() - born) - 60.0
                    if _rem_s < 90.0:
                        audit['brics_gl_skipped_time'] = True
                        _gl_out = {}
                    else:
                        _gl_out = _gl_fuse.run_gl(_gl_pkg, _gl_items, workdir=os.path.join(work_dir, '_brics_gl_work'),
                                                  device=dev, budget_s=min(900.0, _rem_s), site=_use_site, extra_args=_ex_args)
                    _n_sc = 0
                    for mid_, (sm15_, k15_, c15_, f15_, _, ec15_, fe3_15_, fcos_15_) in gl_pool.items():
                        gm_ = _gl_out.get(mid_) if isinstance(_gl_out, dict) else None
                        if not isinstance(gm_, dict):
                            continue
                        gv_ = np.array([gm_.get(s_) if gm_.get(s_) is not None else np.nan for s_ in sm15_], np.float64)
                        if np.isfinite(gv_).sum() >= 2 and np.nanstd(gv_) > 1e-9:
                            gz_ = np.where(np.isfinite(gv_), (gv_ - np.nanmean(gv_)) / (np.nanstd(gv_) + 1e-9), 0.0)
                            okc_ = np.isfinite(c15_)
                            cz_ = np.where(okc_, (c15_ - c15_[okc_].mean()) / (c15_[okc_].std() + 1e-9), -5.0) if (okc_.sum() >= 2 and c15_[okc_].std() > 1e-9) else np.zeros_like(c15_)
                            sc_g = cz_ + float(W_GL) * gz_
                            if ec15_ is not None and float(W_ECFP) > 0.0:
                                oke_ = np.isfinite(ec15_)
                                if oke_.sum() >= 2 and ec15_[oke_].std() > 1e-9:
                                    sc_g = sc_g + float(W_ECFP) * np.where(oke_, (ec15_ - ec15_[oke_].mean()) / (ec15_[oke_].std() + 1e-9), -5.0)
                            ord_g = np.argsort(-sc_g, kind='stable')
                            t10_ = ord_g[:10]
                            out[mid_]['smiles'] = [sm15_[i] for i in t10_]
                            out[mid_]['keys'] = [k15_[i] for i in t10_]
                            out[mid_]['b1_fs'] = float(f15_[t10_[0]]) if np.isfinite(f15_[t10_[0]]) else -1.0
                            if fe3_15_ is not None:
                                out[mid_]['b1_e3'] = float(fe3_15_[t10_[0]]) if np.isfinite(fe3_15_[t10_[0]]) else -1.0
                            out[mid_]['b1_cos'] = float(fcos_15_[t10_[0]]) if np.isfinite(fcos_15_[t10_[0]]) else np.nan
                            _n_sc += 1
                    audit['brics_gl_scored'] = _n_sc
        except Exception as e:
            audit['brics_gl_error'] = f'{type(e).__name__}: {e}'
        audit['brics_gl_s'] = round(time.monotonic() - t_gl0, 1)

    audit['brics_s'] = round(time.monotonic() - t0, 1)
    return out, audit
