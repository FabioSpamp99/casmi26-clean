"""Frammentatore combinatorio: quali picchi di uno spettro si spiegano rompendo i legami di un candidato.

Idea (MetFrag / MAGMa): un frammento e' un pezzo connesso della molecola ottenuto tagliando 1, 2 o 3 legami.
La sua massa e' la somma delle masse dei suoi atomi (ognuno con i propri idrogeni). Lo ione osservato sta a
massa del pezzo + carica (protone in piu' o in meno) + j idrogeni, con j piccolo: gli idrogeni si spostano
durante la rottura. Un picco e' "spiegato" se un pezzo cade entro la tolleranza.

Non c'e' nulla di imparato: e' un controllo fisico che parte dalla STRUTTURA, a differenza dei nostri
modelli a impronte. Usa le masse esatte dei picchi (parti per milione), che i modelli a caselle perdono.
"""
import numpy as np
from numba import njit

H, PROTON = 1.00782503, 1.00727646
MASS = {1: 1.00782503, 5: 11.00930536, 6: 12.0, 7: 14.00307401, 8: 15.99491462, 9: 18.99840316, 14: 27.97692653,
        15: 30.97376200, 16: 31.97207117, 17: 34.96885268, 33: 74.92159457, 34: 79.91652130, 35: 78.91833710, 53: 126.90447300}
METAL = {"[M+Na]+": 22.98921800, "[M+K]+": 38.96315800}
MAX_ATOMS, MAX_BONDS_3 = 64, 44   # oltre 64 atomi pesanti niente maschere a 64 bit; oltre 44 legami niente tagli tripli


@njit(cache=True, nogil=True)
def _components(n, a, b, cut, mass, out_mask, out_mass, out_cut, pos, ncut):
    """Componenti connesse dopo aver tolto i legami marcati in `cut`; le scrive a partire da `pos`."""
    seen = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    nb = len(a)
    for s in range(n):
        if seen[s]:
            continue
        mask, m, top = np.uint64(0), 0.0, 0
        stack[0] = s
        seen[s] = True
        top = 1
        while top:
            top -= 1
            u = stack[top]
            mask |= np.uint64(1) << np.uint64(u)
            m += mass[u]
            for e in range(nb):
                if cut[e]:
                    continue
                v = -1
                if a[e] == u:
                    v = b[e]
                elif b[e] == u:
                    v = a[e]
                if v >= 0 and not seen[v]:
                    seen[v] = True
                    stack[top] = v
                    top += 1
        if pos >= len(out_mask):                          # sicurezza: mai scrivere oltre la capienza
            return pos
        out_mask[pos], out_mass[pos], out_cut[pos] = mask, m, ncut
        pos += 1
    return pos


@njit(cache=True, nogil=True)
def _enumerate(n, a, b, mass, triples):
    nb = len(a)
    cap = (nb + nb * (nb - 1) // 2) * 3 + (nb * (nb - 1) * (nb - 2) // 6 * 4 if triples else 0) + 4
    out_mask, out_mass, out_cut = np.empty(cap, np.uint64), np.empty(cap, np.float64), np.empty(cap, np.int8)
    cut = np.zeros(nb, np.bool_)
    pos = 0
    for i in range(nb):
        cut[i] = True
        pos = _components(n, a, b, cut, mass, out_mask, out_mass, out_cut, pos, 1)
        for j in range(i + 1, nb):
            cut[j] = True
            pos = _components(n, a, b, cut, mass, out_mask, out_mass, out_cut, pos, 2)
            if triples:
                for k in range(j + 1, nb):
                    cut[k] = True
                    pos = _components(n, a, b, cut, mass, out_mask, out_mass, out_cut, pos, 3)
                    cut[k] = False
            cut[j] = False
        cut[i] = False
    return out_mask[:pos], out_mass[:pos], out_cut[:pos]


def _multi(mol):
    """Vero se la molecola ha piu' pezzi staccati (sali, miscele). Va esclusa: ogni taglio produrrebbe piu'
    componenti di quelle previste dalla capienza di _enumerate, che scriverebbe fuori dal proprio spazio."""
    from rdkit import Chem
    return len(Chem.GetMolFrags(mol)) > 1


def fragments(mol):
    """(masse ordinate, tagli minimi) dei pezzi connessi distinti di una molecola RDKit; None se non trattabile."""
    n = mol.GetNumAtoms()
    if n < 2 or n > MAX_ATOMS or _multi(mol):
        return None
    try:
        mass = np.array([MASS[x.GetAtomicNum()] + x.GetTotalNumHs() * H for x in mol.GetAtoms()])
    except KeyError:
        return None
    a = np.array([x.GetBeginAtomIdx() for x in mol.GetBonds()], np.int32)
    b = np.array([x.GetEndAtomIdx() for x in mol.GetBonds()], np.int32)
    if len(a) < 1:
        return None
    mask, fm, cut = _enumerate(n, a, b, mass, len(a) <= MAX_BONDS_3)
    order = np.lexsort((cut, mask))
    mask, fm, cut = mask[order], fm[order], cut[order]
    first = np.r_[True, mask[1:] != mask[:-1]]          # per ogni pezzo distinto, il numero minimo di tagli
    full = np.uint64((1 << n) - 1) if n < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    first &= mask != full
    fm, cut = fm[first], cut[first]
    order = np.argsort(fm, kind="stable")
    return fm[order], cut[order]


def fragment_masks(mol, max_frag=4000, seed=0):
    """Pezzi connessi distinti ottenuti con 1, 2 o 3 tagli, come maschere di atomi: (maschere uint64, tagli minimi).

    Serve al simulatore imparato (casmi/fragnet.py), che ha bisogno di sapere QUALI atomi stanno nel pezzo.
    Se i pezzi sono piu' di max_frag si tengono prima quelli con meno tagli.
    """
    n = mol.GetNumAtoms()
    if n < 2 or n > MAX_ATOMS or _multi(mol) or any(x.GetAtomicNum() not in MASS for x in mol.GetAtoms()):
        return None
    a = np.array([x.GetBeginAtomIdx() for x in mol.GetBonds()], np.int32)
    b = np.array([x.GetEndAtomIdx() for x in mol.GetBonds()], np.int32)
    if len(a) < 1:
        return None
    mass = np.ones(n)
    mask, _, cut = _enumerate(n, a, b, mass, len(a) <= 70)
    order = np.lexsort((cut, mask))
    mask, cut = mask[order], cut[order]
    first = np.r_[True, mask[1:] != mask[:-1]]
    full = np.uint64((1 << n) - 1) if n < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    first &= mask != full
    mask, cut = mask[first], cut[first]
    if len(mask) > max_frag:                             # si tengono prima i pezzi con meno tagli
        prio = cut + np.random.default_rng(seed).random(len(cut))
        keep = np.sort(np.argsort(prio)[:max_frag])
        mask, cut = mask[keep], cut[keep]
    return mask, cut


def shifts(adduct):
    """Spostamenti (massa da aggiungere al pezzo neutro, numero di idrogeni spostati) per la polarita' dell'addotto."""
    base = PROTON if adduct.endswith("+") else -PROTON
    out = [(base + j * H, abs(j)) for j in (-2, -1, 0, 1, 2)]
    if adduct in METAL:                                  # il metallo puo' restare attaccato al frammento
        out += [(METAL[adduct] + j * H, abs(j)) for j in (-1, 0)]
    return out


def explain(fm, cut, mz, adduct, ppm=10.0, floor=0.002):
    """Per ogni picco: (tagli, idrogeni spostati) della spiegazione migliore, oppure (0, 0) se nessun pezzo lo spiega."""
    mz = np.asarray(mz, np.float64)
    best_c = np.zeros(len(mz), np.int8)
    best_j = np.zeros(len(mz), np.int8)
    tol = np.maximum(mz * ppm * 1e-6, floor)
    for s, j in shifts(adduct):
        t = mz - s
        lo, hi = np.searchsorted(fm, t - tol), np.searchsorted(fm, t + tol)
        for p in np.nonzero(hi > lo)[0]:
            c = int(cut[lo[p]:hi[p]].min())
            if best_c[p] == 0 or (c, j) < (int(best_c[p]), int(best_j[p])):
                best_c[p], best_j[p] = c, j
    return best_c, best_j


NFEAT = 8


def features(fm, cut, spectra):
    """Media sugli spettri di una molecola di 8 numeri che riassumono quanto il candidato spiega lo spettro.

    spectra: lista di (mz, intensita', precursore, addotto). I picchi vicini al precursore sono esclusi.
    """
    out = np.zeros(NFEAT)
    n = 0
    for mz, inten, pmz, adduct in spectra:
        mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
        k = (mz < pmz - 1.5) & (inten > 0)
        if k.sum() == 0:
            continue
        mz, inten = mz[k], inten[k]
        if len(mz) > 60:
            top = np.argsort(-inten)[:60]
            mz, inten = mz[top], inten[top]
        c, j = explain(fm, cut, mz, adduct)
        w, ok = np.sqrt(inten), c > 0
        ws, is_ = w.sum(), inten.sum()
        pen = np.where(ok, 0.5 ** (c - 1.0) * 0.8 ** j, 0.0)
        out += [(w * ok).sum() / ws, (w * (c == 1)).sum() / ws, (w * ((c > 0) & (c <= 2))).sum() / ws, (w * pen).sum() / ws,
                (inten * ok).sum() / is_, (inten * pen).sum() / is_, ok.mean(), float(ok[np.argmax(inten)])]
        n += 1
    return out / max(n, 1)


"""Simulatore di spettri "a frammenti": una rete a grafo impara quali pezzi della molecola diventano picchi.

Idea (ICEBERG, FraGNNet): il frammentatore (casmi/frag.py) elenca i pezzi connessi ottenuti tagliando 1-3
legami. La rete legge la molecola come grafo, calcola un vettore per atomo, e per ogni pezzo prevede quanto
e' probabile che compaia come picco, per ogni spostamento di idrogeni. Le probabilita' sommano a 1 su tutti
i (pezzo, spostamento): quella spesa su masse dove non c'e' un picco e' persa.

  addestramento  massimizza la probabilita' messa sui picchi osservati, in proporzione alla loro intensita'
  punteggio      somiglianza (coefficiente di Bhattacharyya) tra spettro previsto e spettro osservato

Il vincolo fisico (un picco solo dove c'e' un pezzo reale, a massa esatta) vale anche per molecole mai viste.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ELEM = {z: i for i, z in enumerate(sorted(MASS))}
JS = (-2, -1, 0, 1, 2)
METALS = {"[M+Na]+": 22.98921800, "[M+K]+": 38.96315800}
NS = 2 * len(JS)               # 5 spostamenti con protone + 5 con il metallo trattenuto (solo addotti Na/K)
MAX_PEAKS = 60
BOND = {1.0: 0, 2.0: 1, 3.0: 2, 1.5: 3}
NC = 7                         # numeri che descrivono le condizioni di misura (energia di collisione, strumento)


def ce_stats(ce):
    """(media, ampiezza, piu' energie fuse) di una lista di energie di collisione in eV; media nan se manca."""
    try:
        v = np.asarray(ce, np.float64).ravel()
        v = v[np.isfinite(v) & (v > 0)]
    except (TypeError, ValueError):
        v = np.zeros(0)
    if len(v) == 0:
        return np.nan, 0.0, 0.0
    return float(v.mean()), float(v.max() - v.min()), float(len(v) > 1)


def cond_vector(pmz, ce_mean, ce_spread, ce_multi, tims):
    """Condizioni di misura come NC numeri. L'energia conta in rapporto alla massa: uno ione piu' pesante si rompe meno."""
    has = bool(np.isfinite(ce_mean)) and ce_mean > 0
    e = min(float(ce_mean), 200.0) if has else 0.0
    return np.array([float(has), np.log1p(e) / 5, min(e / max(pmz, 50.0) * 5, 3.0), float(ce_multi) if has else 0.0,
                     np.log1p(min(float(ce_spread), 200.0)) / 5 if has else 0.0, float(tims), min(pmz, 1500.0) / 1000], np.float32)


def featurize(mol, max_frag=4000):
    """Grafo + pezzi di una molecola RDKit; None se non trattabile (piu' di 64 atomi pesanti, elementi rari)."""
    fr = fragment_masks(mol, max_frag)
    if fr is None:
        return None
    mask, cut = fr
    atoms = list(mol.GetAtoms())
    x = np.array([[ELEM[a.GetAtomicNum()], min(a.GetDegree(), 5), min(a.GetTotalNumHs(), 4), min(max(a.GetFormalCharge(), -2), 2) + 2,
                   int(a.GetIsAromatic()), int(a.IsInRing())] for a in atoms], np.int64)
    am = np.array([MASS[a.GetAtomicNum()] + a.GetTotalNumHs() * H for a in atoms])
    bonds = list(mol.GetBonds())
    ea = np.array([b.GetBeginAtomIdx() for b in bonds], np.int64)
    eb = np.array([b.GetEndAtomIdx() for b in bonds], np.int64)
    ef = np.array([[BOND.get(b.GetBondTypeAsDouble(), 0), int(b.IsInRing())] for b in bonds], np.int64)
    bits = ((mask[:, None] >> np.arange(len(atoms), dtype=np.uint64)[None]) & np.uint64(1)).astype(np.bool_)
    return dict(x=x, am=am, ea=ea, eb=eb, ef=ef, bits=bits, cut=cut.astype(np.int64))


def spectrum(mz, inten, pmz):
    """Picchi usati: sotto il precursore, i MAX_PEAKS piu' intensi, ordinati per massa; peso = radice dell'intensita'."""
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    k = (mz < pmz - 1.5) & (inten > 0)
    mz, inten = mz[k], inten[k]
    if len(mz) > MAX_PEAKS:
        top = np.argsort(-inten)[:MAX_PEAKS]
        mz, inten = mz[top], inten[top]
    o = np.argsort(mz)
    return mz[o], np.sqrt(inten[o])


def shift_vector(adduct):
    """Masse da aggiungere al pezzo neutro per i NS canali; inf dove il canale non esiste per questo addotto."""
    base = PROTON if adduct.endswith("+") else -PROTON
    out = [base + j * H for j in JS]
    out += [METALS[adduct] + j * H for j in JS] if adduct in METALS else [np.inf] * len(JS)
    return np.array(out)


def collate(items):
    """items: lista di (grafo, mz, peso, addotto[, condizioni]). Tutto riempito alla dimensione massima del gruppo."""
    B = len(items)
    n = max(len(g["x"]) for g, *_ in items)
    nb = max(len(g["ea"]) for g, *_ in items)
    nf = max(len(g["cut"]) for g, *_ in items)
    npk = max(max(len(it[1]) for it in items), 1)
    x = torch.zeros(B, n, 6, dtype=torch.long)
    amask = torch.zeros(B, n, dtype=torch.bool)
    am = torch.zeros(B, n, dtype=torch.float64)
    ea, eb = torch.zeros(B, nb, dtype=torch.long), torch.zeros(B, nb, dtype=torch.long)
    ef = torch.zeros(B, nb, 2, dtype=torch.long)
    bmask = torch.zeros(B, nb, dtype=torch.bool)
    bits = torch.zeros(B, nf, n, dtype=torch.bool)
    cut = torch.zeros(B, nf, dtype=torch.long)
    fmask = torch.zeros(B, nf, dtype=torch.bool)
    mz = torch.full((B, npk), 1e9, dtype=torch.float64)
    w = torch.zeros(B, npk)
    sh = torch.zeros(B, NS, dtype=torch.float64)
    pos = torch.zeros(B, dtype=torch.long)
    cv = torch.zeros(B, NC)
    for i, it in enumerate(items):
        g, m, ww, adduct = it[:4]
        if len(it) > 4 and it[4] is not None:
            cv[i] = torch.from_numpy(np.asarray(it[4], np.float32))
        a, b_, f = len(g["x"]), len(g["ea"]), len(g["cut"])
        x[i, :a], amask[i, :a], am[i, :a] = torch.from_numpy(g["x"]), True, torch.from_numpy(g["am"])
        ea[i, :b_], eb[i, :b_], ef[i, :b_], bmask[i, :b_] = torch.from_numpy(g["ea"]), torch.from_numpy(g["eb"]), torch.from_numpy(g["ef"]), True
        bits[i, :f, :a], cut[i, :f], fmask[i, :f] = torch.from_numpy(g["bits"]), torch.from_numpy(g["cut"]), True
        mz[i, :len(m)], w[i, :len(m)] = torch.from_numpy(m), torch.from_numpy(ww).float()
        sh[i] = torch.from_numpy(shift_vector(adduct))
        pos[i] = int(adduct.endswith("+")) + 2 * int(adduct in METALS)
    return dict(x=x, amask=amask, am=am, ea=ea, eb=eb, ef=ef, bmask=bmask, bits=bits, cut=cut, fmask=fmask, mz=mz, w=w, sh=sh, pos=pos, cv=cv)


class FragNet(nn.Module):
    def __init__(self, d=128, layers=4, ce=False):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, ce=ce)
        self.cemlp = nn.Sequential(nn.Linear(NC, d), nn.GELU(), nn.Linear(d, d)) if ce else None
        self.emb = nn.ModuleList([nn.Embedding(k, d) for k in (len(ELEM), 6, 5, 5, 2, 2)])
        self.bemb = nn.ModuleList([nn.Embedding(k, d) for k in (4, 2)])
        self.gnn = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.bond = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.cond = nn.Embedding(4, d)
        self.cutemb = nn.Embedding(3, d)
        self.head = nn.Sequential(nn.Linear(5 * d + 2, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, NS))

    def forward(self, b):
        """Logit [B, pezzi, NS]; -inf dove il pezzo o il canale non esistono."""
        h = sum(e(b["x"][..., i]) for i, e in enumerate(self.emb)) * b["amask"][..., None]
        e = sum(m(b["ef"][..., i]) for i, m in enumerate(self.bemb)) * b["bmask"][..., None]
        d = h.shape[-1]
        ia, ib = b["ea"][..., None].expand(-1, -1, d), b["eb"][..., None].expand(-1, -1, d)
        for lin, norm in zip(self.gnn, self.norm):
            ma = (h.gather(1, ia) + e) * b["bmask"][..., None]        # messaggio da a verso b
            mb = (h.gather(1, ib) + e) * b["bmask"][..., None]
            agg = torch.zeros_like(h).scatter_add(1, ib, ma).scatter_add(1, ia, mb)
            h = norm(h + lin(h + agg)) * b["amask"][..., None]
        M = b["bits"].float()
        frag = M @ h
        comp = h.sum(1, keepdim=True) - frag
        eb_ = self.bond(torch.cat([h.gather(1, ia) + h.gather(1, ib), e], -1)) * b["bmask"][..., None]
        ina = b["bits"].gather(2, b["ea"][:, None, :].expand(-1, M.shape[1], -1))
        inb = b["bits"].gather(2, b["eb"][:, None, :].expand(-1, M.shape[1], -1))
        cutv = ((ina != inb) & b["bmask"][:, None, :]).float() @ eb_
        size = M.sum(-1, keepdim=True)
        tot = b["amask"].sum(1).float()[:, None, None]
        cond = self.cond(b["pos"])
        if self.cemlp is not None:
            cond = cond + self.cemlp(b["cv"].to(cond.dtype))
        c = (cond[:, None, :] + self.cutemb((b["cut"] - 1).clamp(0, 2))).expand(-1, M.shape[1], -1)
        logit = self.head(torch.cat([frag / tot, comp / tot, cutv, c, frag / size.clamp(min=1), size / tot, 1 - size / tot], -1))
        dead = ~b["fmask"][..., None] | torch.isinf(b["sh"])[:, None, :]
        return logit.masked_fill(dead, float("-inf"))


def save_fragnet(net, path):
    torch.save(dict(cfg=net.cfg, state=net.state_dict()), path)


def load_fragnet(path, dev="cpu"):
    """Carica un modello salvato; i file vecchi (solo pesi) sono la rete piccola senza energia di collisione."""
    ck = torch.load(path, map_location=dev)
    cfg = ck["cfg"] if "cfg" in ck else dict(d=128, layers=4, ce=False)
    net = FragNet(**cfg).to(dev)
    net.load_state_dict(ck["state"] if "cfg" in ck else ck)
    return net.eval()


def peak_probs(logit, b, ppm=10.0, floor=0.002):
    """Probabilita' prevista su ogni picco osservato [B, picchi]: somma dei (pezzo, canale) che cadono sul picco."""
    B, nf, _ = logit.shape
    p = torch.softmax(logit.reshape(B, -1).float(), 1)
    fmass = (b["bits"].double() * b["am"][:, None, :]).sum(-1)
    sh = torch.where(torch.isinf(b["sh"]), torch.zeros_like(b["sh"]), b["sh"])
    ion = (fmass[..., None] + sh[:, None, :]).reshape(B, -1)
    mz = b["mz"]
    j = torch.searchsorted(mz, ion).clamp(max=mz.shape[1] - 1)
    jl = (j - 1).clamp(min=0)
    dr, dl = (mz.gather(1, j) - ion).abs(), (mz.gather(1, jl) - ion).abs()
    near = torch.where(dl < dr, jl, j)
    dist = torch.minimum(dl, dr)
    hit = dist <= torch.maximum(ion * ppm * 1e-6, torch.full_like(ion, floor))
    return torch.zeros(B, mz.shape[1], device=p.device).scatter_add(1, near, p * hit)


def loss_and_score(logit, b):
    """(perdita per esempio, punteggio per esempio). Il punteggio conta anche i picchi che il candidato non spiega."""
    pk = peak_probs(logit, b)
    w = b["w"]
    ok = (pk > 1e-12) & (w > 0)                                   # picchi spiegabili da questa molecola
    t = w * ok
    t = t / t.sum(1, keepdim=True).clamp(min=1e-9)
    loss = -(t * torch.log(pk.clamp(min=1e-12))).sum(1)
    o = w / w.sum(1, keepdim=True).clamp(min=1e-9)
    score = torch.sqrt(o * pk).sum(1)
    return loss, score


def _featurize_smiles_list(smiles, max_frag=2000):
    """Featurizza una lista di SMILES usando thread paralleli (Numba _enumerate rilascia il GIL con nogil=True)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from rdkit import Chem
    def _one(s):
        mol = Chem.MolFromSmiles(s) if s else None
        return featurize(mol, max_frag) if mol is not None else None
    nw = min(4, os.cpu_count() or 1)
    if nw <= 1 or len(smiles) < 32:
        return [_one(s) for s in smiles]
    with ThreadPoolExecutor(max_workers=nw) as ex:
        return list(ex.map(_one, smiles))


def fragnet_scores(net, smiles, specs, dev, batch=48, max_frag=2000):
    """Punteggio del simulatore per ogni candidato: media sugli spettri della somiglianza previsto/osservato.

    smiles: candidati; specs: lista di (mz, intensita', precursore, addotto[, energie di collisione in eV, timsTOF])
    della molecola incognita.
    Ritorna un array con nan per i candidati non trattabili (piu' di 64 atomi pesanti, elementi rari).
    """
    sp = []
    for it in specs:
        mz, inten, pmz, adduct = it[:4]
        m, w = spectrum(mz, inten, float(pmz))
        if len(m):
            cv = cond_vector(float(pmz), *ce_stats(it[4]), it[5] if len(it) > 5 else True) if len(it) > 4 else None
            sp.append((m, w, str(adduct), cv))
    if not sp or not smiles:
        return np.full(len(smiles), np.nan)
    graphs = _featurize_smiles_list(smiles, max_frag)
    if not (hasattr(net, "emb") and hasattr(net, "gnn") and hasattr(net, "head")):
        tot, cnt = np.zeros(len(smiles)), np.zeros(len(smiles))
        items, owner = [], []
        def _flush_gen():
            if not items:
                return
            b = {k: v.to(dev) for k, v in collate(items).items()}
            with torch.no_grad():
                _, s = loss_and_score(net(b), b)
            np.add.at(tot, owner, s.float().cpu().numpy())
            np.add.at(cnt, owner, 1)
            items.clear(); owner.clear()
        for i, g in enumerate(graphs):
            if g is None:
                continue
            for m, w, adduct, cv in sp:
                items.append((g, m, w, adduct, cv))
                owner.append(i)
            if len(items) >= batch:
                _flush_gen()
        _flush_gen()
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

    # Percorso fattorizzato: il grafo della molecola (GNN + pooling frammenti + fmass) si calcola UNA volta per candidato,
    # con autocast FP16 su CUDA Tensor Core e masse/softmax esatti in FP64/FP32.
    S = len(sp)
    npk = max(len(m) for m, *_ in sp)
    sp_mz = torch.full((S, npk), 1e9, dtype=torch.float64, device=dev)
    sp_w = torch.zeros((S, npk), dtype=torch.float32, device=dev)
    sp_sh = torch.zeros((S, NS), dtype=torch.float64, device=dev)
    sp_pos = torch.zeros((S,), dtype=torch.long, device=dev)
    sp_cv = torch.zeros((S, NC), dtype=torch.float32, device=dev)
    for si, (m, w, adduct, cv) in enumerate(sp):
        sp_mz[si, :len(m)] = torch.from_numpy(m)
        sp_w[si, :len(m)] = torch.from_numpy(w).float()
        sp_sh[si] = torch.from_numpy(shift_vector(adduct))
        sp_pos[si] = int(adduct.endswith("+")) + 2 * int(adduct in METALS)
        if cv is not None:
            sp_cv[si] = torch.from_numpy(np.asarray(cv, np.float32))
    sp_o = sp_w / sp_w.sum(1, keepdim=True).clamp(min=1e-9)
    sp_sh_clean = torch.where(torch.isinf(sp_sh), torch.zeros_like(sp_sh), sp_sh)
    sp_sh_inf = torch.isinf(sp_sh)
    use_amp = (str(dev).startswith("cuda") and torch.cuda.is_available())
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            sp_cond = net.cond(sp_pos)
            if net.cemlp is not None:
                sp_cond = sp_cond + net.cemlp(sp_cv.to(sp_cond.dtype))

    out = np.full(len(smiles), np.nan)
    mol_batch = max(batch, 64)
    gs, idx = [], []

    def _flush_fast():
        if not gs:
            return
        B = len(gs)
        n = max(len(g["x"]) for g in gs)
        nb = max(len(g["ea"]) for g in gs)
        nf = max(len(g["cut"]) for g in gs)
        x = torch.zeros(B, n, 6, dtype=torch.long)
        amask = torch.zeros(B, n, dtype=torch.bool)
        am = torch.zeros(B, n, dtype=torch.float64)
        ea, eb = torch.zeros(B, nb, dtype=torch.long), torch.zeros(B, nb, dtype=torch.long)
        ef = torch.zeros(B, nb, 2, dtype=torch.long)
        bmask = torch.zeros(B, nb, dtype=torch.bool)
        bits = torch.zeros(B, nf, n, dtype=torch.bool)
        cut = torch.zeros(B, nf, dtype=torch.long)
        fmask = torch.zeros(B, nf, dtype=torch.bool)
        for i, g in enumerate(gs):
            a, b_, f = len(g["x"]), len(g["ea"]), len(g["cut"])
            x[i, :a], amask[i, :a], am[i, :a] = torch.from_numpy(g["x"]), True, torch.from_numpy(g["am"])
            ea[i, :b_], eb[i, :b_], ef[i, :b_], bmask[i, :b_] = torch.from_numpy(g["ea"]), torch.from_numpy(g["eb"]), torch.from_numpy(g["ef"]), True
            bits[i, :f, :a], cut[i, :f], fmask[i, :f] = torch.from_numpy(g["bits"]), torch.from_numpy(g["cut"]), True
        x, amask, am = x.to(dev), amask.to(dev), am.to(dev)
        ea, eb, ef, bmask = ea.to(dev), eb.to(dev), ef.to(dev), bmask.to(dev)
        bits, cut, fmask = bits.to(dev), cut.to(dev), fmask.to(dev)
        with torch.no_grad():
            fmass = (bits.double() * am[:, None, :]).sum(-1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                h = sum(e(x[..., i]) for i, e in enumerate(net.emb)) * amask[..., None]
                e = sum(m(ef[..., i]) for i, m in enumerate(net.bemb)) * bmask[..., None]
                d = h.shape[-1]
                ia, ib = ea[..., None].expand(-1, -1, d), eb[..., None].expand(-1, -1, d)
                for lin, norm in zip(net.gnn, net.norm):
                    ma = (h.gather(1, ia) + e) * bmask[..., None]
                    mb = (h.gather(1, ib) + e) * bmask[..., None]
                    agg = torch.zeros_like(h).scatter_add(1, ib, ma).scatter_add(1, ia, mb)
                    h = norm(h + lin(h + agg)) * amask[..., None]
                M = bits.to(h.dtype)
                frag = M @ h
                comp = h.sum(1, keepdim=True) - frag
                eb_ = net.bond(torch.cat([h.gather(1, ia) + h.gather(1, ib), e], -1)) * bmask[..., None]
                ina = bits.gather(2, ea[:, None, :].expand(-1, nf, -1))
                inb = bits.gather(2, eb[:, None, :].expand(-1, nf, -1))
                cutv = ((ina != inb) & bmask[:, None, :]).to(eb_.dtype) @ eb_
                size = M.sum(-1, keepdim=True)
                tot = amask.sum(1).to(h.dtype)[:, None, None]
                cut_e = net.cutemb((cut - 1).clamp(0, 2))
                f1, f2 = frag / tot, comp / tot
                f4 = frag / size.clamp(min=1)
                s1, s2 = size / tot, 1 - size / tot
            sc_sum = torch.zeros(B, device=dev, dtype=torch.float32)
            for si in range(S):
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    c = sp_cond[si][None, None, :] + cut_e
                    logit = net.head(torch.cat([f1, f2, cutv, c, f4, s1, s2], -1))
                dead = ~fmask[..., None] | sp_sh_inf[si][None, None, :]
                logit = logit.float().masked_fill(dead, float("-inf"))
                p = torch.softmax(logit.reshape(B, -1), 1)
                ion = (fmass[..., None] + sp_sh_clean[si][None, None, :]).reshape(B, -1)
                mz = sp_mz[si].unsqueeze(0).expand(B, -1).contiguous()
                j = torch.searchsorted(mz, ion).clamp(max=npk - 1)
                jl = (j - 1).clamp(min=0)
                dr, dl = (mz.gather(1, j) - ion).abs(), (mz.gather(1, jl) - ion).abs()
                near = torch.where(dl < dr, jl, j)
                dist = torch.minimum(dl, dr)
                hit = dist <= torch.maximum(ion * 10.0 * 1e-6, torch.full_like(ion, 0.002))
                pk = torch.zeros(B, npk, device=dev).scatter_add(1, near, p * hit)
                sc_sum += torch.sqrt(sp_o[si][None, :] * pk).sum(1)
            out[idx] = (sc_sum / S).cpu().numpy()
        gs.clear(); idx.clear()

    for i, g in enumerate(graphs):
        if g is None:
            continue
        gs.append(g); idx.append(i)
        if len(gs) >= mol_batch:
            _flush_fast()
    _flush_fast()
    return out


# ===== STANDALONE FRAGNET V2B / V2C / V3 RANKER (Turbo nf-sorted, shared fragment_masks, T4 FP16-safe) =====
# NON sovrascrive load_fragnet/fragnet_scores: il gate Rank-2/Rank-1 resta 100% su fragnet_xl v1!
# Condivide fragment_masks(mol) UNA SOLA VOLTA tra v1, v2b, v2c e v3 + ordina per nf prima del batch GPU (100% lossless!).

_JS_V2 = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
_NS_V2 = 2 * len(_JS_V2)
_MAX_PEAKS_V2 = 80
_ADDUCT_LIST_V2 = [
    "[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
]
_ADDUCT_IDX_V2 = {a: i for i, a in enumerate(_ADDUCT_LIST_V2)}
_N_ADD_V2 = len(_ADDUCT_LIST_V2) + 2
_HALOGENS_V3 = {9, 17, 35, 53}


def _adduct_id_v2(adduct):
    s = str(adduct)
    if s in _ADDUCT_IDX_V2:
        return _ADDUCT_IDX_V2[s]
    return 10 if s.endswith("+") else 11


def _spectrum_v2(mz, inten, pmz):
    mz, inten = np.asarray(mz, np.float64), np.asarray(inten, np.float64)
    k = (mz < pmz - 1.5) & (inten > 0)
    mz, inten = mz[k], inten[k]
    if len(mz) > _MAX_PEAKS_V2:
        top = np.argsort(-inten)[:_MAX_PEAKS_V2]
        mz, inten = mz[top], inten[top]
    o = np.argsort(mz)
    return mz[o], np.sqrt(inten[o])


def _shift_vector_v2(adduct):
    base = PROTON if str(adduct).endswith("+") else -PROTON
    out = [base + j * H for j in _JS_V2]
    out += [METALS[adduct] + j * H for j in _JS_V2] if adduct in METALS else [np.inf] * len(_JS_V2)
    return np.array(out)


def _ring_size_bkt_v3(sz):
    if sz <= 0: return 0
    if sz <= 3: return 1
    if sz == 4: return 2
    if sz == 5: return 3
    if sz == 6: return 4
    return 5


def _bond_pair_v3(z1, z2):
    a, b = (z1, z2) if z1 <= z2 else (z2, z1)
    if a == 6 and b == 6: return 0
    if a == 6 and b == 8: return 1
    if a == 6 and b == 7: return 2
    if a == 6 and b == 16: return 3
    if a == 6 and b in _HALOGENS_V3: return 4
    if a == 6 or b == 6: return 5
    return 6


def _featurize_v3_mol(mol, max_frag=2000):
    from rdkit.Chem import HybridizationType
    fr = fragment_masks(mol, max_frag)
    if fr is None:
        return None
    mask, cut = fr
    atoms = list(mol.GetAtoms())
    bonds = list(mol.GetBonds())
    na, nb = len(atoms), len(bonds)
    ri = mol.GetRingInfo()
    a_mr, a_rc = [0] * na, [0] * na
    for ring in ri.AtomRings():
        rl = len(ring)
        for idx in ring:
            a_rc[idx] += 1
            if a_mr[idx] == 0 or rl < a_mr[idx]:
                a_mr[idx] = rl
    b_mr = [0] * nb
    for ring in ri.BondRings():
        rl = len(ring)
        for idx in ring:
            if b_mr[idx] == 0 or rl < b_mr[idx]:
                b_mr[idx] = rl
    x = np.empty((na, 10), dtype=np.int64)
    am = np.empty(na, dtype=np.float64)
    for i, a in enumerate(atoms):
        z = a.GetAtomicNum()
        hy = a.GetHybridization()
        hb = 1 if hy == HybridizationType.SP else (2 if hy == HybridizationType.SP2 else (3 if hy == HybridizationType.SP3 else 0))
        nh = sum(1 for nba in a.GetNeighbors() if nba.GetAtomicNum() not in (1, 6))
        x[i, 0] = ELEM[z]
        x[i, 1] = min(a.GetDegree(), 5)
        x[i, 2] = min(a.GetTotalNumHs(), 4)
        x[i, 3] = min(max(a.GetFormalCharge(), -2), 2) + 2
        x[i, 4] = int(a.GetIsAromatic())
        x[i, 5] = int(a.IsInRing())
        x[i, 6] = _ring_size_bkt_v3(a_mr[i])
        x[i, 7] = min(a_rc[i], 2)
        x[i, 8] = hb
        x[i, 9] = min(nh, 3)
        am[i] = MASS[z] + a.GetTotalNumHs() * H
    ea = np.empty(nb, dtype=np.int64)
    eb = np.empty(nb, dtype=np.int64)
    ef = np.empty((nb, 5), dtype=np.int64)
    for i, b in enumerate(bonds):
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ea[i], eb[i] = u, v
        ef[i, 0] = BOND.get(b.GetBondTypeAsDouble(), 0)
        ef[i, 1] = int(b.IsInRing())
        ef[i, 2] = int(b.GetIsConjugated())
        ef[i, 3] = _ring_size_bkt_v3(b_mr[i])
        ef[i, 4] = _bond_pair_v3(atoms[u].GetAtomicNum(), atoms[v].GetAtomicNum())
    bits = ((mask[:, None] >> np.arange(na, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.bool_)
    return dict(x=x, am=am, ea=ea, eb=eb, ef=ef, bits=bits, cut=cut.astype(np.int64))


def _featurize_v3_smiles_list(smiles, max_frag=2000):
    from rdkit import Chem
    import concurrent.futures as _cf, os as _os
    uniq = list(dict.fromkeys(smiles))
    def _one(s):
        if not s:
            return None
        m = Chem.MolFromSmiles(s)
        return _featurize_v3_mol(m, max_frag) if m is not None else None
    nw = min(4, _os.cpu_count() or 1)
    if nw >= 2 and len(uniq) >= 8:
        with _cf.ThreadPoolExecutor(max_workers=nw) as ex:
            vals = list(ex.map(_one, uniq))
    else:
        vals = [_one(s) for s in uniq]
    mp = dict(zip(uniq, vals))
    return [mp[s] for s in smiles]


def _collate_v2(items):
    B = len(items)
    n = max(len(g["x"]) for g, *_ in items)
    nb = max(len(g["ea"]) for g, *_ in items)
    nf = max(len(g["cut"]) for g, *_ in items)
    npk = max(max(len(it[1]) for it in items), 1)
    x = torch.zeros(B, n, 6, dtype=torch.long)
    amask = torch.zeros(B, n, dtype=torch.bool)
    am = torch.zeros(B, n, dtype=torch.float64)
    ea, eb = torch.zeros(B, nb, dtype=torch.long), torch.zeros(B, nb, dtype=torch.long)
    ef = torch.zeros(B, nb, 2, dtype=torch.long)
    bmask = torch.zeros(B, nb, dtype=torch.bool)
    bits = torch.zeros(B, nf, n, dtype=torch.bool)
    cut = torch.zeros(B, nf, dtype=torch.long)
    fmask = torch.zeros(B, nf, dtype=torch.bool)
    mz = torch.full((B, npk), 1e9, dtype=torch.float64)
    w = torch.zeros(B, npk)
    sh = torch.zeros(B, _NS_V2, dtype=torch.float64)
    aid = torch.zeros(B, dtype=torch.long)
    cv = torch.zeros(B, NC)
    for i, it in enumerate(items):
        g, m, ww, adduct = it[:4]
        if len(it) > 4 and it[4] is not None:
            cv[i] = torch.from_numpy(np.asarray(it[4], np.float32))
        a, b_, f = len(g["x"]), len(g["ea"]), len(g["cut"])
        x[i, :a], amask[i, :a], am[i, :a] = torch.from_numpy(g["x"][:, :6]), True, torch.from_numpy(g["am"])
        ea[i, :b_], eb[i, :b_], ef[i, :b_], bmask[i, :b_] = torch.from_numpy(g["ea"]), torch.from_numpy(g["eb"]), torch.from_numpy(g["ef"][:, :2]), True
        bits[i, :f, :a], cut[i, :f], fmask[i, :f] = torch.from_numpy(g["bits"]), torch.from_numpy(g["cut"]), True
        mz[i, :len(m)], w[i, :len(m)] = torch.from_numpy(m), torch.from_numpy(ww).float()
        sh[i] = torch.from_numpy(_shift_vector_v2(adduct))
        aid[i] = _adduct_id_v2(adduct)
    return dict(x=x, amask=amask, am=am, ea=ea, eb=eb, ef=ef, bmask=bmask, bits=bits, cut=cut, fmask=fmask, mz=mz, w=w, sh=sh, aid=aid, cv=cv)


def _collate_v3(items):
    B = len(items)
    n = max(len(g["x"]) for g, *_ in items)
    nb = max(len(g["ea"]) for g, *_ in items)
    nf = max(len(g["cut"]) for g, *_ in items)
    npk = max(max(len(it[1]) for it in items), 1)
    x = torch.zeros(B, n, 10, dtype=torch.long)
    amask = torch.zeros(B, n, dtype=torch.bool)
    am = torch.zeros(B, n, dtype=torch.float64)
    ea, eb = torch.zeros(B, nb, dtype=torch.long), torch.zeros(B, nb, dtype=torch.long)
    ef = torch.zeros(B, nb, 5, dtype=torch.long)
    bmask = torch.zeros(B, nb, dtype=torch.bool)
    bits = torch.zeros(B, nf, n, dtype=torch.bool)
    cut = torch.zeros(B, nf, dtype=torch.long)
    fmask = torch.zeros(B, nf, dtype=torch.bool)
    mz = torch.full((B, npk), 1e9, dtype=torch.float64)
    w = torch.zeros(B, npk)
    sh = torch.zeros(B, _NS_V2, dtype=torch.float64)
    aid = torch.zeros(B, dtype=torch.long)
    cv = torch.zeros(B, NC)
    for i, it in enumerate(items):
        g, m, ww, adduct = it[:4]
        if len(it) > 4 and it[4] is not None:
            cv[i] = torch.from_numpy(np.asarray(it[4], np.float32))
        a, b_, f = len(g["x"]), len(g["ea"]), len(g["cut"])
        x[i, :a], amask[i, :a], am[i, :a] = torch.from_numpy(g["x"]), True, torch.from_numpy(g["am"])
        ea[i, :b_], eb[i, :b_], ef[i, :b_], bmask[i, :b_] = torch.from_numpy(g["ea"]), torch.from_numpy(g["eb"]), torch.from_numpy(g["ef"]), True
        bits[i, :f, :a], cut[i, :f], fmask[i, :f] = torch.from_numpy(g["bits"]), torch.from_numpy(g["cut"]), True
        mz[i, :len(m)], w[i, :len(m)] = torch.from_numpy(m), torch.from_numpy(ww).float()
        sh[i] = torch.from_numpy(_shift_vector_v2(adduct))
        aid[i] = _adduct_id_v2(adduct)
    return dict(x=x, amask=amask, am=am, ea=ea, eb=eb, ef=ef, bmask=bmask, bits=bits, cut=cut, fmask=fmask, mz=mz, w=w, sh=sh, aid=aid, cv=cv)


class _FragNetV2B(nn.Module):
    def __init__(self, d=256, layers=6, ce=True):
        super().__init__()
        self.cfg = dict(v=2, d=d, layers=layers, ce=ce, ns=_NS_V2, max_peaks=_MAX_PEAKS_V2)
        self.cemlp = nn.Sequential(nn.Linear(NC, d), nn.GELU(), nn.Linear(d, d)) if ce else None
        self.emb = nn.ModuleList([nn.Embedding(k, d) for k in (len(ELEM), 6, 5, 5, 2, 2)])
        self.bemb = nn.ModuleList([nn.Embedding(k, d) for k in (4, 2)])
        self.gnn = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cond_gnn = nn.Linear(d, d)
        self.bond = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.add_emb = nn.Embedding(_N_ADD_V2, d)
        self.cutemb = nn.Embedding(3, d)
        self.head = nn.Sequential(nn.Linear(5 * d + 2, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, _NS_V2))
        self.os_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        cond = self.add_emb(b["aid"])
        if self.cemlp is not None:
            cond = cond + self.cemlp(b["cv"].to(cond.dtype))
        c_gnn = self.cond_gnn(cond)[:, None, :]
        h = (sum(e(b["x"][..., i]) for i, e in enumerate(self.emb)) + c_gnn) * b["amask"][..., None]
        e = sum(m(b["ef"][..., i]) for i, m in enumerate(self.bemb)) * b["bmask"][..., None]
        d = h.shape[-1]
        ia, ib = b["ea"][..., None].expand(-1, -1, d), b["eb"][..., None].expand(-1, -1, d)
        for lin, norm in zip(self.gnn, self.norm):
            ma = (h.gather(1, ia) + e) * b["bmask"][..., None]
            mb = (h.gather(1, ib) + e) * b["bmask"][..., None]
            agg = torch.zeros_like(h).scatter_add(1, ib, ma).scatter_add(1, ia, mb)
            h = norm(h + lin(h + agg)) * b["amask"][..., None]
        M = b["bits"].to(h.dtype)
        frag = M @ h
        comp = h.sum(1, keepdim=True) - frag
        eb_ = self.bond(torch.cat([h.gather(1, ia) + h.gather(1, ib), e], -1)) * b["bmask"][..., None]
        ina = b["bits"].gather(2, b["ea"][:, None, :].expand(-1, M.shape[1], -1))
        inb = b["bits"].gather(2, b["eb"][:, None, :].expand(-1, M.shape[1], -1))
        cutv = ((ina != inb) & b["bmask"][:, None, :]).to(h.dtype) @ eb_
        size = M.sum(-1, keepdim=True)
        tot = b["amask"].sum(1).to(h.dtype)[:, None, None].clamp(min=1.0)
        c = (cond[:, None, :] + self.cutemb((b["cut"] - 1).clamp(0, 2))).expand(-1, M.shape[1], -1)
        logit = self.head(torch.cat([frag / tot, comp / tot, cutv, c, frag / size.clamp(min=1), size / tot, 1 - size / tot], -1))
        dead = ~b["fmask"][..., None] | torch.isinf(b["sh"])[:, None, :]
        logit = logit.masked_fill(dead, float("-inf"))
        mol_pool = h.sum(1) / tot[:, 0, :]
        os_logit = self.os_head(torch.cat([mol_pool, cond], -1))
        return logit, os_logit


class _EdgeGatedLayerV3(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm_h = nn.LayerNorm(d)
        self.norm_e = nn.LayerNorm(d)
        self.film_h = nn.Linear(d, 2 * d)
        self.edge_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.gate_proj = nn.Linear(d, d)
        self.node_mlp = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, e, cond, ia, ib, amask_f, bmask_f):
        gb = self.film_h(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        h_in = self.norm_h(h) * (1.0 + gamma[:, None, :]) + beta[:, None, :]
        e_in = self.norm_e(e)
        ha, hb = h_in.gather(1, ia), h_in.gather(1, ib)
        e_new = (e + self.edge_mlp(torch.cat([ha + hb, (ha - hb).abs(), e_in], dim=-1))) * bmask_f
        gate = torch.sigmoid(self.gate_proj(e_new))
        ma = (gate * (ha + e_new)) * bmask_f
        mb = (gate * (hb + e_new)) * bmask_f
        agg = torch.zeros_like(h).scatter_add(1, ib, ma).scatter_add(1, ia, mb)
        h_new = (h + self.node_mlp(torch.cat([h_in, agg], dim=-1))) * amask_f
        return h_new, e_new


class _FragNetV3(nn.Module):
    def __init__(self, d=288, layers=8, ce=True, inten_pow=0.5):
        super().__init__()
        self.cfg = dict(v=3, d=d, layers=layers, ce=ce, ns=_NS_V2, max_peaks=_MAX_PEAKS_V2, inten_pow=float(inten_pow))
        self.cemlp = nn.Sequential(nn.Linear(NC, d), nn.GELU(), nn.Linear(d, d)) if ce else None
        self.add_emb = nn.Embedding(_N_ADD_V2, d)
        self.emb = nn.ModuleList([nn.Embedding(k, d) for k in (len(ELEM), 6, 5, 5, 2, 2, 6, 3, 4, 4)])
        self.bemb = nn.ModuleList([nn.Embedding(k, d) for k in (4, 2, 2, 6, 7)])
        self.cond_gnn = nn.Linear(d, d)
        self.blocks = nn.ModuleList([_EdgeGatedLayerV3(d) for _ in range(layers)])
        self.final_norm_h = nn.LayerNorm(d)
        self.final_norm_e = nn.LayerNorm(d)
        self.site_score = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.bond = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.cutemb = nn.Embedding(3, d)
        self.head = nn.Sequential(
            nn.Linear(8 * d + 4, 2 * d), nn.LayerNorm(2 * d), nn.GELU(),
            nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, _NS_V2),
        )
        self.os_head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        cond = self.add_emb(b["aid"])
        if self.cemlp is not None:
            cond = cond + self.cemlp(b["cv"].to(cond.dtype))
        amask_f = b["amask"][..., None].to(cond.dtype)
        bmask_f = b["bmask"][..., None].to(cond.dtype)
        h = (sum(e(b["x"][..., i]) for i, e in enumerate(self.emb)) + self.cond_gnn(cond)[:, None, :]) * amask_f
        e = sum(m(b["ef"][..., i]) for i, m in enumerate(self.bemb)) * bmask_f
        d = h.shape[-1]
        ia = b["ea"][..., None].expand(-1, -1, d)
        ib = b["eb"][..., None].expand(-1, -1, d)
        for blk in self.blocks:
            h, e = blk(h, e, cond, ia, ib, amask_f, bmask_f)
        h = self.final_norm_h(h) * amask_f
        e = self.final_norm_e(e) * bmask_f
        M = b["bits"].to(h.dtype)
        frag = M @ h
        comp = h.sum(1, keepdim=True) - frag
        size = M.sum(-1, keepdim=True)
        tot = amask_f.sum(1, keepdim=True).clamp(min=1.0)
        # Shift-invariant FP16-safe ionization-site attention pooling (identical math, zero FP16 overflow!)
        ss = self.site_score(h).float().clamp(-4.0, 4.0)
        ss_m = ss.masked_fill(~b["amask"][..., None], -1e4).max(dim=1, keepdim=True).values
        alpha32 = torch.exp(ss - ss_m) * b["amask"][..., None].float()
        M32 = b["bits"].float()
        frag_attn = ((M32 @ (h.float() * alpha32)) / (M32 @ alpha32).clamp(min=1e-4)).to(h.dtype)
        ha, hb = h.gather(1, ia), h.gather(1, ib)
        eb_ = self.bond(torch.cat([ha + hb, (ha - hb).abs(), e], dim=-1)) * bmask_f
        nf = M.shape[1]
        ina = b["bits"].gather(2, b["ea"][:, None, :].expand(-1, nf, -1))
        inb = b["bits"].gather(2, b["eb"][:, None, :].expand(-1, nf, -1))
        bm2 = b["bmask"][:, None, :]
        cut_ab = (ina & (~inb) & bm2).to(h.dtype)
        cut_ba = ((~ina) & inb & bm2).to(h.dtype)
        cut_any = cut_ab + cut_ba
        cutv = cut_any @ eb_
        bnd_in = cut_ab @ ha + cut_ba @ hb
        bnd_out = cut_ab @ hb + cut_ba @ ha
        b_ring = (b["ef"][..., 1] > 0).to(h.dtype)[..., None] * bmask_f
        b_exo = (1.0 - (b["ef"][..., 1] > 0).to(h.dtype))[..., None] * bmask_f
        n_ring_cuts = (cut_any @ b_ring) / 3.0
        n_exo_cuts = (cut_any @ b_exo) / 3.0
        c = (cond[:, None, :] + self.cutemb((b["cut"] - 1).clamp(0, 2))).expand(-1, nf, -1)
        feat = torch.cat([
            frag / tot, comp / tot, frag / size.clamp(min=1.0), frag_attn,
            cutv, bnd_in, bnd_out, c, size / tot, 1.0 - size / tot, n_ring_cuts, n_exo_cuts,
        ], dim=-1)
        logit = self.head(feat)
        dead = (~b["fmask"][..., None]) | torch.isinf(b["sh"])[:, None, :]
        logit = logit.masked_fill(dead, float("-inf"))
        mol_mean = h.sum(1) / tot[:, 0, :]
        mol_attn = ((h.float() * alpha32).sum(1) / alpha32.sum(1).clamp(min=1e-4)).to(h.dtype)
        os_logit = self.os_head(torch.cat([mol_mean, mol_attn, cond], dim=-1))
        return logit, os_logit


def _score_v2b_norm(out, b, ppm=10.0, floor=0.002, w_override=None):
    logit, os_logit = out
    B = logit.shape[0]
    flat = torch.cat([logit.reshape(B, -1).float(), os_logit.float()], dim=1)
    probs = torch.softmax(flat, dim=1)
    p, p_os = probs[:, :-1], probs[:, -1]
    fmass = (b["bits"].double() * b["am"][:, None, :]).sum(-1)
    sh = torch.where(torch.isinf(b["sh"]), torch.zeros_like(b["sh"]), b["sh"])
    ion = (fmass[..., None] + sh[:, None, :]).reshape(B, -1)
    mz = b["mz"]
    j = torch.searchsorted(mz, ion).clamp(max=mz.shape[1] - 1)
    jl = (j - 1).clamp(min=0)
    dr, dl = (mz.gather(1, j) - ion).abs(), (mz.gather(1, jl) - ion).abs()
    near = torch.where(dl < dr, jl, j)
    dist = torch.minimum(dl, dr)
    hit = dist <= torch.maximum(ion * ppm * 1e-6, torch.full_like(ion, floor))
    pk = torch.zeros(B, mz.shape[1], device=p.device).scatter_add(1, near, p * hit)
    w_u = b["w"] if w_override is None else w_override
    o = w_u / w_u.sum(1, keepdim=True).clamp(min=1e-9)
    s = torch.sqrt((o * pk).clamp(min=0.0)).sum(1)
    return s / torch.sqrt((1.0 - p_os).clamp(min=0.05))


def load_fragnet_v2b_beside(v1_path, dev="cpu"):
    import os as _os
    p2 = _os.path.join(_os.path.dirname(str(v1_path)), "fragnet_xl_v2b.pt")
    if not _os.path.exists(p2):
        raise FileNotFoundError(f"fragnet_xl_v2b.pt not found beside {v1_path}")
    ck2 = torch.load(p2, map_location=dev)
    cfg2 = ck2["cfg"]
    net2 = _FragNetV2B(d=cfg2["d"], layers=cfg2["layers"], ce=cfg2.get("ce", True)).to(dev)
    net2.load_state_dict(ck2["state"])
    net2.eval()
    print(f"[brics_v2b] loaded {p2}", flush=True)
    return net2


def load_fragnet_v2c_beside(v1_path, dev="cpu"):
    import os as _os
    p2 = _os.path.join(_os.path.dirname(str(v1_path)), "fragnet_xl_v2c.pt")
    if not _os.path.exists(p2):
        raise FileNotFoundError(f"fragnet_xl_v2c.pt not found beside {v1_path}")
    ck2 = torch.load(p2, map_location=dev)
    cfg2 = ck2["cfg"]
    net2 = _FragNetV2B(d=cfg2["d"], layers=cfg2["layers"], ce=cfg2.get("ce", True)).to(dev)
    net2.load_state_dict(ck2["state"])
    net2.eval()
    print(f"[brics_v2c] loaded {p2} (d={cfg2['d']}, L={cfg2['layers']})", flush=True)
    return net2


def load_fragnet_v3_beside(v1_path, dev="cpu"):
    import os as _os
    p3 = _os.path.join(_os.path.dirname(str(v1_path)), "fragnet_xl_v3.pt")
    if not _os.path.exists(p3):
        raise FileNotFoundError(f"fragnet_xl_v3.pt not found beside {v1_path}")
    ck3 = torch.load(p3, map_location=dev)
    cfg3 = ck3["cfg"]
    net3 = _FragNetV3(d=cfg3["d"], layers=cfg3["layers"], ce=cfg3.get("ce", True), inten_pow=cfg3.get("inten_pow", 0.5)).to(dev)
    net3.load_state_dict(ck3["state"])
    net3.eval()
    print(f"[brics_v3] loaded {p3} (d={cfg3['d']}, L={cfg3['layers']}, ipow={net3.cfg['inten_pow']})", flush=True)
    return net3


def load_fragnet_v3b_beside(v1_path, dev="cpu"):
    import os as _os
    p3 = _os.path.join(_os.path.dirname(str(v1_path)), "fragnet_xl_v3b.pt")
    if not _os.path.exists(p3):
        raise FileNotFoundError(f"fragnet_xl_v3b.pt not found beside {v1_path}")
    ck3 = torch.load(p3, map_location=dev)
    cfg3 = ck3["cfg"]
    net3 = _FragNetV3(d=cfg3["d"], layers=cfg3["layers"], ce=cfg3.get("ce", True), inten_pow=cfg3.get("inten_pow", 0.4)).to(dev)
    net3.load_state_dict(ck3["state"])
    net3.eval()
    print(f"[brics_v3b] loaded {p3} (d={cfg3['d']}, L={cfg3['layers']}, ipow={net3.cfg['inten_pow']})", flush=True)
    return net3


def load_fragnet_v3cf_beside(v1_path, dev="cpu"):
    import os as _os
    p3 = _os.path.join(_os.path.dirname(str(v1_path)), "fragnet_xl_v3_cf.pt")
    if not _os.path.exists(p3):
        raise FileNotFoundError(f"fragnet_xl_v3_cf.pt not found beside {v1_path}")
    ck3 = torch.load(p3, map_location=dev)
    cfg3 = ck3["cfg"]
    net3 = _FragNetV3(d=cfg3["d"], layers=cfg3["layers"], ce=cfg3.get("ce", True), inten_pow=cfg3.get("inten_pow", 0.5)).to(dev)
    net3.load_state_dict(ck3["state"])
    net3.eval()
    print(f"[brics_v3cf] loaded {p3} (d={cfg3['d']}, L={cfg3['layers']}, ipow={net3.cfg['inten_pow']})", flush=True)
    return net3


def fragnet_v3_pair_scores(net3, net3b, smiles, specs, dev, batch=96, max_frag=2000):
    """Score smiles with FragNet v3 (ipow=0.50) and optional v3b (ipow=0.40) sharing 1x featurize_v3 + collate."""
    sp2 = []
    for it in specs:
        mz, inten, pmz, adduct = it[:4]
        m2, w2 = _spectrum_v2(mz, inten, float(pmz))
        if len(m2):
            cv = cond_vector(float(pmz), *ce_stats(it[4]), it[5] if len(it) > 5 else True) if len(it) > 4 else None
            sp2.append((m2, w2, str(adduct), cv))
    n = len(smiles)
    if not sp2 or not n:
        nan = np.full(n, np.nan)
        return (nan, nan.copy()) if net3b is not None else (nan, None)
    graphs = _featurize_v3_smiles_list(smiles, max_frag)
    tot3 = np.zeros(n)
    tot3b = np.zeros(n) if net3b is not None else None
    cnt = np.zeros(n)
    items, owner = [], []
    use_amp = (str(dev).startswith("cuda") and torch.cuda.is_available())
    pow3 = 2.0 * float(net3.cfg.get("inten_pow", 0.5)) if net3 is not None else 1.0
    pow3b = 2.0 * float(net3b.cfg.get("inten_pow", 0.4)) if net3b is not None else 0.8

    def flush():
        if not items:
            return
        b3 = {k: v.to(dev) for k, v in _collate_v3(items).items()}
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out3 = net3(b3) if net3 is not None else None
                out3b = net3b(b3) if net3b is not None else None
            if out3 is not None:
                w3 = None if abs(pow3 - 1.0) < 1e-4 else torch.pow(b3["w"].clamp(min=0.0), pow3)
                s3 = _score_v2b_norm(out3, b3, w_override=w3)
                np.add.at(tot3, owner, s3.float().cpu().numpy())
            if out3b is not None:
                w3b = None if abs(pow3b - 1.0) < 1e-4 else torch.pow(b3["w"].clamp(min=0.0), pow3b)
                s3b = _score_v2b_norm(out3b, b3, w_override=w3b)
                np.add.at(tot3b, owner, s3b.float().cpu().numpy())
        np.add.at(cnt, owner, 1)
        items.clear()
        owner.clear()

    valid_i = [i for i, g in enumerate(graphs) if g is not None]
    valid_i.sort(key=lambda i: len(graphs[i]["cut"]))
    for i in valid_i:
        g = graphs[i]
        for p2 in sp2:
            items.append((g, *p2))
            owner.append(i)
        if len(items) >= batch:
            flush()
    flush()
    ok = cnt > 0
    r3 = np.where(ok, tot3 / np.maximum(cnt, 1), np.nan)
    r3b = np.where(ok, tot3b / np.maximum(cnt, 1), np.nan) if net3b is not None else None
    return r3, r3b


def _slice_g_v1(g):
    return dict(x=g["x"][:, :6], am=g["am"], ea=g["ea"], eb=g["eb"], ef=g["ef"][:, :2], bits=g["bits"], cut=g["cut"])


def fragnet_v1_v2b_scores(net1, net2, smiles, specs, dev, batch=96, max_frag=2000, net2c=None, net3=None):
    sp1, sp2 = [], []
    for it in specs:
        mz, inten, pmz, adduct = it[:4]
        m1, w1 = spectrum(mz, inten, float(pmz))
        m2, w2 = _spectrum_v2(mz, inten, float(pmz))
        if len(m1) and len(m2):
            cv = cond_vector(float(pmz), *ce_stats(it[4]), it[5] if len(it) > 5 else True) if len(it) > 4 else None
            sp1.append((m1, w1, str(adduct), cv))
            sp2.append((m2, w2, str(adduct), cv))
    if not sp1 or not smiles:
        nan = np.full(len(smiles), np.nan)
        if net3 is not None:
            return nan, nan.copy(), nan.copy(), nan.copy()
        return (nan, nan.copy(), nan.copy()) if net2c is not None else (nan, nan.copy())
    graphs = _featurize_v3_smiles_list(smiles, max_frag) if net3 is not None else _featurize_smiles_list(smiles, max_frag)
    tot1, tot2, cnt = np.zeros(len(smiles)), np.zeros(len(smiles)), np.zeros(len(smiles))
    tot2c = np.zeros(len(smiles)) if net2c is not None else None
    tot3 = np.zeros(len(smiles)) if net3 is not None else None
    items1, items2, owner = [], [], []
    use_amp = (str(dev).startswith("cuda") and torch.cuda.is_available())

    def flush():
        if not items1:
            return
        b1 = {k: v.to(dev) for k, v in collate(items1).items()}
        if net3 is not None:
            b3 = {k: v.to(dev) for k, v in _collate_v3(items2).items()}
            b2 = dict(b3, x=b3["x"][..., :6], ef=b3["ef"][..., :2])
        else:
            b3 = None
            b2 = {k: v.to(dev) for k, v in _collate_v2(items2).items()}
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out1 = net1(b1)
                out2 = net2(b2)
                out2c = net2c(b2) if net2c is not None else None
                out3 = net3(b3) if net3 is not None else None
            _, s1 = loss_and_score(out1.float(), b1)
            s2 = _score_v2b_norm(out2, b2)
            s2c = _score_v2b_norm(out2c, b2) if out2c is not None else None
            s3 = _score_v2b_norm(out3, b3) if out3 is not None else None
        np.add.at(tot1, owner, s1.float().cpu().numpy())
        np.add.at(tot2, owner, s2.float().cpu().numpy())
        if s2c is not None:
            np.add.at(tot2c, owner, s2c.float().cpu().numpy())
        if s3 is not None:
            np.add.at(tot3, owner, s3.float().cpu().numpy())
        np.add.at(cnt, owner, 1)
        items1.clear()
        items2.clear()
        owner.clear()

    # 100% lossless Turbo: sort candidates by fragment count nf so padded GPU FLOPs drop ~2x!
    valid_i = [i for i, g in enumerate(graphs) if g is not None]
    valid_i.sort(key=lambda i: len(graphs[i]["cut"]))
    for i in valid_i:
        g = graphs[i]
        g1 = _slice_g_v1(g) if net3 is not None else g
        for p1, p2 in zip(sp1, sp2):
            items1.append((g1, *p1))
            items2.append((g, *p2))
            owner.append(i)
        if len(items1) >= batch:
            flush()
    flush()
    ok = cnt > 0
    r1 = np.where(ok, tot1 / np.maximum(cnt, 1), np.nan)
    r2 = np.where(ok, tot2 / np.maximum(cnt, 1), np.nan)
    if net3 is not None:
        r2c = np.where(ok, tot2c / np.maximum(cnt, 1), np.nan) if net2c is not None else np.full(len(smiles), np.nan)
        r3 = np.where(ok, tot3 / np.maximum(cnt, 1), np.nan)
        return r1, r2, r2c, r3
    if net2c is not None:
        r2c = np.where(ok, tot2c / np.maximum(cnt, 1), np.nan)
        return r1, r2, r2c
    return r1, r2


def fragnet_v2b_only_scores(net2, smiles, specs, dev, batch=96, max_frag=2000):
    net2c, w_c, net3, w_3 = None, 0.0, None, 0.0
    if isinstance(net2, dict):
        net2, net2c, w_c, net3, w_3 = net2["b"], net2.get("c"), float(net2.get("wc", 0.0)), net2.get("v3"), float(net2.get("w3", 0.0))
    elif isinstance(net2, tuple):
        net2, net2c, w_c = net2
    sp2 = []
    for it in specs:
        mz, inten, pmz, adduct = it[:4]
        m2, w2 = _spectrum_v2(mz, inten, float(pmz))
        if len(m2):
            cv = cond_vector(float(pmz), *ce_stats(it[4]), it[5] if len(it) > 5 else True) if len(it) > 4 else None
            sp2.append((m2, w2, str(adduct), cv))
    if not sp2 or not smiles:
        return np.full(len(smiles), np.nan)
    graphs = _featurize_v3_smiles_list(smiles, max_frag) if net3 is not None else _featurize_smiles_list(smiles, max_frag)
    tot2, cnt = np.zeros(len(smiles)), np.zeros(len(smiles))
    tot2c = np.zeros(len(smiles)) if net2c is not None else None
    tot3 = np.zeros(len(smiles)) if net3 is not None else None
    items2, owner = [], []
    use_amp = (str(dev).startswith("cuda") and torch.cuda.is_available())

    def flush():
        if not items2:
            return
        if net3 is not None:
            b3 = {k: v.to(dev) for k, v in _collate_v3(items2).items()}
            b2 = dict(b3, x=b3["x"][..., :6], ef=b3["ef"][..., :2])
        else:
            b3 = None
            b2 = {k: v.to(dev) for k, v in _collate_v2(items2).items()}
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out2 = net2(b2)
                out2c = net2c(b2) if net2c is not None else None
                out3 = net3(b3) if net3 is not None else None
            s2 = _score_v2b_norm(out2, b2)
            s2c = _score_v2b_norm(out2c, b2) if out2c is not None else None
            s3 = _score_v2b_norm(out3, b3) if out3 is not None else None
        np.add.at(tot2, owner, s2.float().cpu().numpy())
        if s2c is not None:
            np.add.at(tot2c, owner, s2c.float().cpu().numpy())
        if s3 is not None:
            np.add.at(tot3, owner, s3.float().cpu().numpy())
        np.add.at(cnt, owner, 1)
        items2.clear()
        owner.clear()

    # 100% lossless Turbo: sort candidates by nf before batching!
    valid_i = [i for i, g in enumerate(graphs) if g is not None]
    valid_i.sort(key=lambda i: len(graphs[i]["cut"]))
    for i in valid_i:
        g = graphs[i]
        for p2 in sp2:
            items2.append((g, *p2))
            owner.append(i)
        if len(items2) >= batch:
            flush()
    flush()
    ok = cnt > 0
    r2 = np.where(ok, tot2 / np.maximum(cnt, 1), np.nan)
    if (net2c is None or w_c <= 0.0) and (net3 is None or w_3 <= 0.0):
        return r2
    def _zn(a):
        g = np.isfinite(a)
        if g.sum() < 2 or a[g].std() < 1e-9:
            return np.where(g, 0.0, np.nan)
        return np.where(g, (a - a[g].mean()) / (a[g].std() + 1e-9), np.nan)
    wb = max(0.0, 1.0 - (w_c if net2c is not None else 0.0) - (w_3 if net3 is not None else 0.0))
    res = wb * _zn(r2)
    if net2c is not None and w_c > 0.0:
        res = res + w_c * _zn(np.where(ok, tot2c / np.maximum(cnt, 1), np.nan))
    if net3 is not None and w_3 > 0.0:
        res = res + w_3 * _zn(np.where(ok, tot3 / np.maximum(cnt, 1), np.nan))
    return res
