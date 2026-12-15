# Adapted from Ertugrul Ozer's OZ517 cell 14. Clean-v2 honors TP_USE in commit mode.
# ── Stage 6c: N-1c D-L1 (train.parquet Anchors + Edit-Mass Plausibility + 2-Step, Ranks 2-25) ──
_DL1_EDITS = (
    2.01565, 14.01565, 15.0109, 15.99491, 18.01056, 28.0313, 30.01056, 31.98983,
    33.96103, 42.01056, 43.98983, 68.0626, 79.95681, 86.00039, 104.02621, 132.04226,
    146.03678, 146.05791, 152.01096, 162.03169, 162.05282, 176.03209, 176.04734,
)
_DL1_ADDUCTS = ("[M+H]+", "[M-H]-")


def _dl1_timecheck(deadline):
    import time
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("N1C D-L1 time budget exhausted")


def _dl1_memcheck(where, min_free_gb=2.0):
    try:
        import psutil
        free = psutil.virtual_memory().available / (2 ** 30)
    except Exception:
        return
    if free < min_free_gb:
        raise MemoryError(f"N1C D-L1 memory guard: {free:.2f} GiB available at {where}")


def _dl1_edit_plausible(delta, prec_a, prec_b):
    tol = max(0.01, 10e-6 * max(float(prec_a), float(prec_b)))
    d = abs(float(delta))
    return d <= tol or any(abs(d - e) <= tol for e in _DL1_EDITS)


def _dl1_build_spectra(test, allowed, deadline=None):
    import numpy as np
    import pandas as pd
    req = {"molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"}
    if not req.issubset(test.columns):
        raise ValueError("missing spectrum columns")
    tbl = test.copy()
    tbl["_dl1_id"] = tbl["molecule_id"].astype(str)
    tbl = tbl[tbl["_dl1_id"].isin(allowed) & tbl["adduct"].isin(_DL1_ADDUCTS)]
    spectra = {}
    for (mid, adduct), group in tbl.groupby(["_dl1_id", "adduct"], sort=False):
        _dl1_timecheck(deadline)
        prec = float(np.median(pd.to_numeric(group["precursor_mz"], errors="coerce")))
        if not np.isfinite(prec):
            continue
        mzs, ints = [], []
        for mz_arr, int_arr in zip(group["ms2_mzs"], group["ms2_normalized_intensities"]):
            mz = np.asarray(mz_arr, dtype=float)
            it = np.asarray(int_arr, dtype=float)
            if len(mz) == 0 or len(mz) != len(it):
                continue
            if not (np.all(np.isfinite(mz)) and np.all(np.isfinite(it)) and np.all(it >= 0)):
                continue
            mx = float(it.max())
            if mx > 0:
                it = it / mx
            mzs.append(mz)
            ints.append(it)
        if not mzs:
            continue
        mz_all = np.concatenate(mzs)
        it_all = np.concatenate(ints)
        keep = mz_all < prec - 1.5
        mz_all, it_all = mz_all[keep], it_all[keep]
        if not len(mz_all):
            continue
        bins = np.round(mz_all, 2)
        uniq, inv = np.unique(bins, return_inverse=True)
        w = np.zeros(len(uniq))
        np.maximum.at(w, inv, it_all)
        top = np.argsort(-w)[:120]
        u, w = uniq[top], np.sqrt(w[top])
        ord_i = np.argsort(u)
        norm = float(np.linalg.norm(w))
        spectra.setdefault(mid, {})[str(adduct)] = (u[ord_i], (w / max(norm, 1e-12))[ord_i], prec)
    return spectra


def _dl1_mcos(left, right, deadline=None):
    import numpy as np
    ma, ia, pa = left
    mb, ib, pb = right
    shift = pa - pb
    if abs(shift) > 200.0:
        return 0.0, 0
    cand = []
    for off in (0.0, shift):
        _dl1_timecheck(deadline)
        target = ma - off
        los = np.searchsorted(mb, target - 0.0101, "left")
        his = np.searchsorted(mb, target + 0.0101, "right")
        for i in range(len(ma)):
            for j in range(los[i], his[i]):
                cand.append((float(ia[i] * ib[j]), i, j))
    if not cand:
        return 0.0, 0
    cand.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += v
        n += 1
    return s, n


def _dl1_build_graph(spectra, deadline=None, tau=0.6):
    keys = sorted(spectra)
    adj = {k: [] for k in keys}
    deltas = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            _dl1_timecheck(deadline)
            a, b = keys[i], keys[j]
            best_c, best_ad = None, None
            for ad in sorted(set(spectra[a]).intersection(spectra[b])):
                c, m = _dl1_mcos(spectra[a][ad], spectra[b][ad], deadline)
                if m >= 6 and c >= tau and (best_c is None or c > best_c):
                    best_c, best_ad = c, ad
            if best_c is not None:
                adj[a].append((b, best_c))
                adj[b].append((a, best_c))
                pa, pb = spectra[a][best_ad][2], spectra[b][best_ad][2]
                deltas[(a, b)] = (abs(pa - pb), pa, pb)
    return {k: v for k, v in adj.items() if v}, deltas


def _dl1_lib_finish(m, w, g, gprec, n_groups):
    import numpy as np
    sel = m < gprec[g] - 1.5
    m, w, g = m[sel], w[sel], g[sel]
    b = np.rint(np.round(m, 2) * 100).astype(np.int64)
    comb = g.astype(np.int64) * 10_000_000 + b
    order = np.lexsort((-w, comb))
    comb_s, w_s = comb[order], w[order]
    first = np.ones(len(comb_s), dtype=bool)
    first[1:] = comb_s[1:] != comb_s[:-1]
    ucomb, umax = comb_s[first], w_s[first]
    ug, ub = ucomb // 10_000_000, ucomb % 10_000_000
    order = np.lexsort((ub, -umax, ug))
    ug, ub, umax = ug[order], ub[order], umax[order]
    start = np.ones(len(ug), dtype=bool)
    start[1:] = ug[1:] != ug[:-1]
    pos = np.arange(len(ug)) - np.maximum.accumulate(np.where(start, np.arange(len(ug)), 0))
    top = pos < 120
    ug, ub, amp = ug[top], ub[top], np.sqrt(umax[top])
    norm = np.sqrt(np.bincount(ug, weights=amp * amp, minlength=n_groups))
    amp = amp / np.maximum(norm[ug], 1e-12)
    return ug, ub, amp


def _dl1_load_library(path, deadline=None, rows_per_group=8, batch_rows=65536):
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    adducts = pa.array(list(_DL1_ADDUCTS))
    _dl1_memcheck("library start")
    light = pq.read_table(path, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz"], use_threads=False)
    _dl1_timecheck(deadline)
    light = light.filter(pc.is_in(light.column("adduct"), value_set=adducts))
    ik = np.asarray(light.column("inchikey14").to_pylist(), dtype=object)
    ad = np.asarray(light.column("adduct").to_pylist(), dtype=object)
    smi = light.column("normalized_smiles")
    prec_row = light.column("precursor_mz").to_numpy(zero_copy_only=False).astype(float)
    ok = np.array([isinstance(x, str) and len(x) > 0 for x in ik])
    key = pd.Series(ik).astype(str) + "|" + pd.Series(ad).astype(str)
    codes, _ = pd.factorize(key, sort=False)
    codes = np.where(ok, codes, -1)
    del key
    rank = pd.Series(codes).groupby(codes).cumcount().to_numpy()
    candidate = (codes >= 0) & (rank < rows_per_group) & np.isfinite(prec_row)
    n_groups = int(codes.max()) + 1 if len(codes) else 0
    last = np.full(n_groups, -1, dtype=np.int64)
    np.maximum.at(last, codes[candidate], np.flatnonzero(candidate))
    gprec = np.full(n_groups, np.nan)
    _dl1_timecheck(deadline)
    pend = dict(m=[], w=[], g=[], pr=[], pg=[])
    pieces = []
    read = 0
    source = pq.ParquetFile(path)
    for batch in source.iter_batches(batch_size=batch_rows, use_threads=False,
                                     columns=["adduct", "ms2_mzs", "ms2_normalized_intensities"]):
        _dl1_timecheck(deadline)
        _dl1_memcheck("library peaks")
        table = pa.Table.from_batches([batch])
        table = table.filter(pc.is_in(table.column("adduct"), value_set=adducts))
        lo, hi = read, read + table.num_rows
        read = hi
        if hi > lo:
            mz_col = table.column("ms2_mzs").combine_chunks()
            it_col = table.column("ms2_normalized_intensities").combine_chunks()
            n_mz = pc.fill_null(pc.list_value_length(mz_col), 0).to_numpy().astype(np.int64)
            n_it = pc.fill_null(pc.list_value_length(it_col), 0).to_numpy().astype(np.int64)
            flat_mz = pc.list_flatten(mz_col).to_numpy(zero_copy_only=False).astype(float)
            flat_it = pc.list_flatten(it_col).to_numpy(zero_copy_only=False).astype(float)
            row_of_peak = np.repeat(np.arange(len(n_mz)), n_mz)
            if len(flat_mz) != len(flat_it) or np.any(n_mz != n_it):
                raise ValueError("library peak arrays misaligned")
            bad = np.zeros(len(n_mz), dtype=bool)
            badpk = ~np.isfinite(flat_mz) | ~np.isfinite(flat_it) | (flat_it < 0)
            bad |= np.bincount(row_of_peak[badpk], minlength=len(n_mz)) > 0
            nonempty = n_mz > 0
            starts = (np.cumsum(n_mz) - n_mz)[nonempty]
            rowmax = np.zeros(len(n_mz))
            if len(starts):
                rowmax[nonempty] = np.maximum.reduceat(flat_it, starts)
            keep_row = candidate[lo:hi] & ~bad
            pk = keep_row[row_of_peak]
            m, w, r = flat_mz[pk], flat_it[pk], row_of_peak[pk]
            w = w / np.maximum(rowmax[r], 1e-9)
            pend["m"].append(m)
            pend["w"].append(w)
            pend["g"].append(codes[lo:hi][r])
            pend["pr"].append(prec_row[lo:hi][keep_row])
            pend["pg"].append(codes[lo:hi][keep_row])
            del mz_col, it_col, flat_mz, flat_it, row_of_peak, badpk, m, w, r
        del table, batch
        if not pend["pg"]:
            continue
        arrays = {k: np.concatenate(v) for k, v in pend.items()}
        done_rows = last[arrays["pg"]] < hi
        if done_rows.any():
            prec_g = pd.Series(arrays["pr"][done_rows]).groupby(arrays["pg"][done_rows]).median()
            gprec[prec_g.index.to_numpy()] = prec_g.to_numpy()
        done_peaks = last[arrays["g"]] < hi
        if done_peaks.any():
            pieces.append(_dl1_lib_finish(arrays["m"][done_peaks], arrays["w"][done_peaks],
                                          arrays["g"][done_peaks], gprec, n_groups))
        for k, mask in (("m", done_peaks), ("w", done_peaks), ("g", done_peaks), ("pr", done_rows), ("pg", done_rows)):
            pend[k] = [arrays[k][~mask]] if (~mask).any() else []
        del arrays
    if read != len(codes) or any(pend.values()):
        raise ValueError("library batches did not cover every row")
    _dl1_timecheck(deadline)
    if pieces:
        ug = np.concatenate([p[0] for p in pieces])
        ub = np.concatenate([p[1] for p in pieces])
        amp = np.concatenate([p[2] for p in pieces])
    else:
        ug, ub, amp = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    del pieces
    order = np.lexsort((ub, ug))
    ug, ub, amp = ug[order], ub[order], amp[order]
    counts = np.bincount(ug, minlength=n_groups)
    present = np.flatnonzero(counts > 0)
    first_row = pd.Series(np.arange(len(codes))[codes >= 0]).groupby(codes[codes >= 0]).min()
    frow = np.full(n_groups, -1, dtype=np.int64)
    frow[first_row.index.to_numpy()] = first_row.to_numpy()
    smiles_first = smi.take(pa.array(frow[present])).to_pylist()
    library, structures = {}, {}
    for adduct in _DL1_ADDUCTS:
        mask = np.array([ad[frow[x]] == adduct for x in present], dtype=bool)
        groups = present[mask]
        sizes = counts[groups]
        ptr = np.concatenate([[0], np.cumsum(sizes)])
        take = np.isin(ug, groups)
        library[adduct] = dict(ptr=ptr, bins=ub[take], amp=amp[take], prec=gprec[groups],
                               ik=np.asarray([ik[frow[x]] for x in groups], dtype=object))
    for x, s in zip(present, smiles_first):
        name = ik[frow[x]]
        if name not in structures and isinstance(s, str) and s:
            structures[name] = s
    return library, structures


def _dl1_library_edges(spectra, library, deadline=None, tau=0.6, top_m=100, min_matches=6, k=5):
    import numpy as np
    from scipy import sparse
    raw = []
    for adduct in _DL1_ADDUCTS:
        lib = library[adduct]
        n = len(lib["prec"])
        queries = sorted(mid for mid in spectra if adduct in spectra[mid])
        if not n or not queries:
            continue
        sizes = np.diff(lib["ptr"])
        lrow = np.repeat(np.arange(n), sizes)
        lfrag = lib["bins"]
        lnl = np.rint((np.repeat(lib["prec"], sizes) - lfrag / 100.0) * 100).astype(np.int64)
        qb = [np.rint(np.asarray(spectra[q][adduct][0]) * 100).astype(np.int64) for q in queries]
        qn = [np.rint((spectra[q][adduct][2] - np.asarray(spectra[q][adduct][0])) * 100).astype(np.int64) for q in queries]
        width = int(max(lfrag.max(initial=0), lnl.max(initial=0),
                        max((x.max(initial=0) for x in qb), default=0),
                        max((x.max(initial=0) for x in qn), default=0))) + 4
        lnl = np.clip(lnl, 0, width - 1)
        LF = sparse.csr_matrix((lib["amp"], (lrow, lfrag)), shape=(n, width)).T.tocsr()
        LN = sparse.csr_matrix((lib["amp"], (lrow, lnl)), shape=(n, width)).T.tocsr()
        for start in range(0, len(queries), 64):
            _dl1_timecheck(deadline)
            block = queries[start:start + 64]
            rf, cf, vf, rn, cn, vn = [], [], [], [], [], []
            for idx_k, q in enumerate(block):
                a = np.asarray(spectra[q][adduct][1])
                for off in (-1, 0, 1):
                    rf.append(np.full(len(a), idx_k)); cf.append(qb[start + idx_k] + off); vf.append(a)
                for off in (-2, -1, 0, 1, 2):
                    rn.append(np.full(len(a), idx_k)); cn.append(np.clip(qn[start + idx_k] + off, 0, width - 1)); vn.append(a)
            QF = sparse.csr_matrix((np.concatenate(vf), (np.concatenate(rf), np.clip(np.concatenate(cf), 0, width - 1))), shape=(len(block), width))
            QN = sparse.csr_matrix((np.concatenate(vn), (np.concatenate(rn), np.concatenate(cn))), shape=(len(block), width))
            S = (QF @ LF + QN @ LN).toarray()
            for idx_k, q in enumerate(block):
                row = S[idx_k]
                cand_idx = np.flatnonzero(row >= tau - 1e-9)
                if len(cand_idx) > top_m:
                    cand_idx = cand_idx[np.lexsort((cand_idx, -row[cand_idx]))[:top_m]]
                qspec = spectra[q][adduct]
                for j in sorted(int(x) for x in cand_idx):
                    _dl1_timecheck(deadline)
                    lspec = (lib["bins"][lib["ptr"][j]:lib["ptr"][j + 1]] / 100.0,
                             lib["amp"][lib["ptr"][j]:lib["ptr"][j + 1]], float(lib["prec"][j]))
                    cosine, matches = _dl1_mcos(qspec, lspec, deadline)
                    if matches >= min_matches and cosine >= tau:
                        raw.append((q, str(lib["ik"][j]), adduct, float(cosine), float(qspec[2]), float(lib["prec"][j])))
    best = {}
    for q, ik, adduct, cosine, qprec, lprec in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        old = best.get((q, ik))
        if old is None or cosine > old[0]:
            best[(q, ik)] = (cosine, abs(qprec - lprec), qprec, lprec)
    per = {}
    for (q, ik), val in best.items():
        per.setdefault(q, []).append((ik,) + val)
    return {q: sorted(v, key=lambda e: (-e[1], e[0]))[:k] for q, v in per.items()}, len(raw)


def _dl1_network_scores(lists, graph, deadline=None, evidence_lists=None, lib_edges=None, structures=None, deltas=None):
    import numpy as np
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}
    ev = lists if evidence_lists is None else evidence_lists
    lib_edges = lib_edges or {}

    def fp(s):
        if s not in fps:
            m = Chem.MolFromSmiles(s)
            fps[s] = gen.GetFingerprint(m) if m is not None else None
        return fps[s]

    result = {}
    for mid, cands in lists.items():
        _dl1_timecheck(deadline)
        if (not graph.get(mid) and not lib_edges.get(mid)) or len(cands) < 2:
            continue
        scores = np.zeros(len(cands), dtype=float)
        terms = []
        for nbr, cos in graph.get(mid, []):
            top = ev.get(nbr, [])[:5]
            rec = 1.0 / np.arange(1, len(top) + 1)
            if len(top):
                rec /= rec.sum()
            w = cos ** 4
            delta, pa, pb = deltas[(min(mid, nbr), max(mid, nbr))]
            w *= (1.0 if _dl1_edit_plausible(delta, pa, pb) else 0.5)
            terms.append((w, [(fp(s), float(rw)) for s, rw in zip(top, rec)]))
        for ik, cos, delta, qp, lp in lib_edges.get(mid, []):
            w = (cos ** 4) * (1.0 if _dl1_edit_plausible(delta, qp, lp) else 0.5)
            terms.append((w, [(fp(structures[ik]), 1.0)]))
        for w, evidence in terms:
            for i, s in enumerate(cands):
                _dl1_timecheck(deadline)
                cf = fp(s)
                if cf is not None:
                    scores[i] += w * sum(rw * DataStructs.TanimotoSimilarity(cf, of)
                                         for of, rw in evidence if of is not None)
        result[mid] = scores
    return result


def _dl1_rerank(lists, scores, lam=0.35):
    import numpy as np
    out = {}
    for mid, cands in lists.items():
        s = scores.get(mid)
        if s is None or len(cands) < 2 or np.ptp(s) <= 1e-12:
            out[mid] = list(cands)
            continue
        base = -np.log(np.arange(1, len(cands) + 1, dtype=float))
        base = (base - base.mean()) / max(float(base.std()), 1e-12)
        net = (s - s.mean()) / max(float(s.std()), 1e-12)
        comb = base + float(lam) * net
        order = sorted(range(len(cands)), key=lambda i: (-comb[i], i))
        out[mid] = [cands[i] for i in order]
    return out


def _dl1_lock_rank1(base_lists, arm_lists):
    out = {}
    for mid, cands in arm_lists.items():
        cands = list(cands)
        if sorted(base_lists[mid]) != sorted(cands):
            raise ValueError("dl1: candidate permutation check failed")
        lead = base_lists[mid][0]
        at = cands.index(lead)
        out[mid] = [lead] + cands[:at] + cands[at + 1:]
    return out


def _n1c_dl1_stage(work=None, inp=None):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    import pandas as pd

    work = Path(str(work or globals().get("ROOT", "/kaggle/working")))
    inp = Path(str(inp or globals().get("INPUT", "/kaggle/input")))
    audit = dict(status="init", enabled=bool(globals().get("ENABLE_N1C_DL1", True)))

    if not globals().get("ENABLE_N1C_DL1", True):
        audit["status"] = "disabled"
        print("[n1c-dl1] disabled by ENABLE_N1C_DL1=False; preserving v26/v27 baseline.")
        return audit
    if not globals().get("PIPELINE_DONE") and not globals().get("IS_RERUN") and globals().get("COMMIT_MODE") == "fast":
        audit["status"] = "fast commit: skipped"
        print("[n1c-dl1] Fast commit: skipping D-L1 stage.")
        return audit
    session_elapsed = time.time() - float(globals().get("SESSION_START", time.time()))
    if session_elapsed > float(globals().get("N1C_DL1_SESSION_S", 8.2 * 3600)):
        audit["status"] = f"skipped: session guard ({session_elapsed:.0f}s)"
        print("[n1c-dl1]", audit["status"])
        return audit

    target = work / "submission.csv"
    if not target.exists():
        audit["status"] = "skipped: submission.csv absent"
        return audit

    started = time.monotonic()
    deadline = started + float(globals().get("N1C_DL1_BUDGET_S", 1800.0))
    lam = float(globals().get("N1C_DL1_LAM", 0.35))
    lib_k = int(globals().get("N1C_DL1_LIB_K", 5))
    try:
        before = target.read_bytes()
        sub = pd.read_csv(io.BytesIO(before), dtype=str, keep_default_na=False)
        lists = {str(m): [x for x in str(s).split(";") if x] for m, s in zip(sub["molecule_id"], sub["smiles"])}
        test_files = sorted(
            (p for p in inp.rglob("test.parquet") if "sample_submission" not in p.as_posix().split("/")),
            key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))),
        )
        train_files = sorted(
            (p for p in inp.rglob("train.parquet") if "sample_submission" not in p.as_posix().split("/")),
            key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))),
        )
        if not test_files or not train_files:
            raise FileNotFoundError("test.parquet or train.parquet absent")
        test_df = pd.read_parquet(TP_USE if 'TP_USE' in globals() else test_files[0])
        spectra = _dl1_build_spectra(test_df, set(lists), deadline)
        graph, deltas = _dl1_build_graph(spectra, deadline, tau=0.6)
        library, structures = _dl1_load_library(train_files[0], deadline)
        _dl1_memcheck("library edges")
        lib_edges, raw_count = _dl1_library_edges(spectra, library, deadline, tau=0.6, top_m=100, min_matches=6, k=lib_k)
        s1 = _dl1_network_scores(lists, graph, deadline, None, lib_edges, structures, deltas)
        step1 = _dl1_rerank(lists, s1, lam=lam)
        s2 = _dl1_network_scores(lists, graph, deadline, step1, lib_edges, structures, deltas)
        step2 = _dl1_rerank(lists, s2, lam=lam)
        output = _dl1_lock_rank1(lists, step2)
        changed = sum(output[m] != lists[m] for m in lists)
        if changed:
            buf = io.StringIO(newline="")
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(["molecule_id", "smiles"])
            w.writerows((m, ";".join(output[m])) for m in lists)
            after = buf.getvalue().encode("utf-8")
            (work / "submission_pre_n1c_dl1.csv").write_bytes(before)
            tmp = target.with_name("submission.csv.dl1_" + uuid.uuid4().hex)
            tmp.write_bytes(after)
            os.replace(tmp, target)
        audit.update(
            status="applied",
            with_spectra=len(spectra),
            with_neighbours=len(graph),
            with_library_anchors=len(lib_edges),
            raw_library_edges=raw_count,
            changed_lists=changed,
            top1_changed=sum(output[m][0] != lists[m][0] for m in lists),
        )
    except Exception as exc:
        audit.update(status="failed closed: original bytes kept", exception=repr(exc)[:400])
    audit["elapsed_s"] = round(time.monotonic() - started, 2)
    try:
        (work / "n1c_dl1_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass
    print("[n1c-dl1]", audit, flush=True)
    return audit


if "PIPELINE_DONE" in globals():
    _N1C_DL1_AUDIT = _n1c_dl1_stage()
