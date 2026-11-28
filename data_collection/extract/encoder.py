"""encoder.py — STAGE B (torch env): 4-branch module-encoder + two losses (BCE / BCE+SupCon).

Branches per frame: obstacle-set (attention) + planning-trajectory profile (MLP) + aux (control/status) (MLP)
-> frame embedding z_t -> K=5 look-back concat -> head. Compares flat(HistGBT) vs enc-BCE vs enc-SupCon on
the common test: AUC_all, AUC_bnd (flat-uncertain frames), recall@FPR{.05,.01}, FPR@recall .95.

Run (TORCH env, standalone): .venvs/torch/bin/python scenario_gen/experiment/encoder.py
"""
import os, sys, pickle
import numpy as np
CACHE = "/data/d/mingfeicheng/github/DriveBoundary/Drivora/results/_eval_cache"
K, DT, MAXOBS, NEG_STRIDE = 5, 0.2, 12, 6
SEEDS = [0, 1, 2]
SAMPLERS = ["v3", "uniform", "avfuzzer"]


def assemble(scs, neg_stride=None):
    ns = NEG_STRIDE if neg_stride is None else neg_stride   # neg_stride=1 -> keep ALL windows (no sub-sampling)
    D_obs = scs[0]["obs"][0].shape[1] if scs[0]["obs"] else 14
    D_plan = scs[0]["plan"][0].shape[0] * scs[0]["plan"][0].shape[1]
    D_aux = scs[0]["aux"].shape[1]
    OB, MK, PL, AX, Y, G = [], [], [], [], [], []
    for si, s in enumerate(scs):
        obs, plan, aux, st, y = s["obs"], s["plan"], s["aux"], s["sim_t"], s["y"]; n = len(aux)
        sel = [i for i in range(n) if y[i] == 1 or i % ns == 0]
        for i in sel:
            ob_k, mk_k, pl_k, ax_k = [], [], [], []
            for off in range(K):
                tgt = st[i] - off * DT; j = i
                while j > 0 and st[j] > tgt: j -= 1
                om = obs[j]; pad = np.zeros((MAXOBS, D_obs), np.float32); msk = np.zeros(MAXOBS, np.float32)
                if len(om):
                    om = om[np.argsort(om[:, 3])][:MAXOBS]        # keep smallest surface_gap (most relevant)
                    pad[:len(om)] = om; msk[:len(om)] = 1.0
                ob_k.append(pad); mk_k.append(msk)
                pl_k.append(plan[j].reshape(-1).astype(np.float32)); ax_k.append(aux[j].astype(np.float32))
            OB.append(ob_k); MK.append(mk_k); PL.append(pl_k); AX.append(ax_k); Y.append(int(y[i])); G.append(si)
    return (np.array(OB, np.float32), np.array(MK, np.float32), np.array(PL, np.float32),
            np.array(AX, np.float32), np.array(Y, np.int64), np.array(G, np.int64))


def flat_feats(OB, MK, PL, AX):
    last_o, last_m = OB[:, -1], MK[:, -1][..., None]
    big = np.where(last_m > 0, last_o, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        agg = np.concatenate([np.nan_to_num(np.nanmin(big, 1)), np.nan_to_num(np.nanmax(big, 1)),
                              np.nan_to_num(np.nanmean(big, 1)), MK[:, -1].sum(1, keepdims=True)], 1)
    return np.concatenate([agg, PL[:, -1], AX[:, -1], PL[:, -1] - PL[:, 0], AX[:, -1] - AX[:, 0]], 1)


def make_model(D_obs, D_plan, D_aux):
    import torch, torch.nn as nn
    class Enc(nn.Module):
        def __init__(self):
            super().__init__(); h = 32
            self.obs = nn.Sequential(nn.Linear(D_obs, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
            self.q = nn.Parameter(torch.randn(h) * 0.1); self.kv = nn.Linear(h, 2 * h)
            self.plan = nn.Sequential(nn.Linear(D_plan, h), nn.ReLU())
            self.aux = nn.Sequential(nn.Linear(D_aux, 16), nn.ReLU())
            self.frame = nn.Sequential(nn.Linear(h + h + 16, 48), nn.ReLU())
            self.proj = nn.Sequential(nn.Linear(48, 32))                  # SupCon projection
            self.head = nn.Sequential(nn.Linear(48 * K, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
        def frame_emb(self, o, m, p, a):
            e = self.obs(o); kv = self.kv(e); kk, vv = kv.chunk(2, -1)
            sc = (kk * self.q).sum(-1) / (kk.shape[-1] ** 0.5)
            sc = sc.masked_fill(m < 0.5, -1e9); att = torch.softmax(sc, -1).unsqueeze(-1)
            has = (m.sum(1, keepdim=True) > 0).float()
            Eobs = (att * vv).sum(1) * has
            return self.frame(torch.cat([Eobs, self.plan(p), self.aux(a)], -1))
        def forward(self, OB, MK, PL, AX, want_emb=False):
            zs = [self.frame_emb(OB[:, k], MK[:, k], PL[:, k], AX[:, k]) for k in range(K)]
            logit = self.head(torch.cat(zs, -1)).squeeze(-1)
            if want_emb:
                import torch.nn.functional as F
                return logit, F.normalize(self.proj(zs[-1]), dim=-1)         # project last-frame emb
            return logit
    return Enc()


def supcon(emb, y, tau=0.1):
    import torch
    sim = emb @ emb.t() / tau
    sim = sim - sim.max(1, keepdim=True).values.detach()
    N = emb.shape[0]; eye = torch.eye(N, device=emb.device)
    exp = torch.exp(sim) * (1 - eye)
    logp = sim - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    same = (y[:, None] == y[None, :]).float() * (1 - eye)
    cnt = same.sum(1)
    loss = -(same * logp).sum(1) / cnt.clamp(min=1)
    return loss[cnt > 0].mean() if (cnt > 0).any() else torch.tensor(0.0)


def train(tr, va, dims, loss_mode, seed, epochs=30, lam=0.2):
    import torch
    torch.manual_seed(seed)
    OBt, MKt, PLt, AXt, yt = tr; OBv, MKv, PLv, AXv, yv = va
    m = make_model(*dims)
    w = float((len(yt) - yt.sum()) / max(yt.sum(), 1))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w))
    from sklearn.metrics import roc_auc_score
    def bat(OB, MK, PL, AX, y, bs=512, sh=True):
        idx = np.random.permutation(len(y)) if sh else np.arange(len(y))
        for i in range(0, len(y), bs):
            b = idx[i:i+bs]
            yield (torch.tensor(OB[b]), torch.tensor(MK[b]), torch.tensor(PL[b]), torch.tensor(AX[b]),
                   torch.tensor(y[b], dtype=torch.float32))
    best, bst, bad = -1, None, 0
    for ep in range(epochs):
        m.train()
        for OB, MK, PL, AX, y in bat(OBt, MKt, PLt, AXt, yt):
            opt.zero_grad()
            if loss_mode == "supcon":
                logit, emb = m(OB, MK, PL, AX, want_emb=True)
                l = bce(logit, y) + lam * supcon(emb, y.long())
            else:
                l = bce(m(OB, MK, PL, AX), y)
            l.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = [torch.sigmoid(m(OB, MK, PL, AX)).numpy() for OB, MK, PL, AX, _ in bat(OBv, MKv, PLv, AXv, yv, sh=False)]
        if not pv: break
        pv = np.concatenate(pv); auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else .5
        if auc > best: best, bst, bad = auc, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6: break
    if bst: m.load_state_dict(bst)
    return m


def predict(m, OB, MK, PL, AX):
    import torch
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(OB), 1024):
            out.append(torch.sigmoid(m(torch.tensor(OB[i:i+1024]), torch.tensor(MK[i:i+1024]),
                                       torch.tensor(PL[i:i+1024]), torch.tensor(AX[i:i+1024]))).numpy())
    return np.concatenate(out)


def metrics(y, s, bnd):
    from sklearn.metrics import roc_auc_score
    def rec_at_fpr(f):
        neg = s[y == 0]
        if neg.size == 0 or (y == 1).sum() == 0: return float("nan")
        thr = np.quantile(neg, 1 - f); return float((s[y == 1] >= thr).mean())
    def fpr_at_rec(r):
        pos = s[y == 1]
        if pos.size == 0 or (y == 0).sum() == 0: return float("nan")
        thr = np.quantile(pos, 1 - r); return float((s[y == 0] >= thr).mean())
    return dict(auc=roc_auc_score(y, s), auc_bnd=roc_auc_score(y[bnd], s[bnd]) if len(np.unique(y[bnd])) > 1 else float('nan'),
                rec05=rec_at_fpr(.05), rec01=rec_at_fpr(.01), fpr95=fpr_at_rec(.95))


def main():
    scen = sys.argv[1] if len(sys.argv) > 1 else "cutin"
    print(f"########## encoder — {scen} ##########")
    pools = {nm: pickle.load(open(f"{CACHE}/struct_{scen}_{nm}.pkl", "rb")) for nm in SAMPLERS}
    data = {nm: assemble(scs) for nm, scs in pools.items()}
    for nm in SAMPLERS:
        OB, MK, PL, AX, y, g = data[nm]
        print(f"{nm}: {len(np.unique(g))} scen, {len(y)} frames, pos {y.mean():.1%}")
    D_obs = data["v3"][0].shape[-1]; D_plan = data["v3"][2].shape[-1]; D_aux = data["v3"][3].shape[-1]
    dims = (D_obs, D_plan, D_aux)
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.RandomState(123); trm, tem = {}, {}
    for nm in SAMPLERS:
        g = data[nm][5]; sc = np.unique(g); rng.shuffle(sc); nt = int(.25*len(sc)); tes = set(sc[:nt])
        tem[nm] = np.array([x in tes for x in g]); trm[nm] = ~tem[nm]
    def cat(mm, c): return np.concatenate([data[nm][c][mm[nm]] for nm in SAMPLERS])
    OBtr, MKtr, PLtr, AXtr, ytr = cat(trm,0), cat(trm,1), cat(trm,2), cat(trm,3), cat(trm,4)
    OBte, MKte, PLte, AXte, yte = cat(tem,0), cat(tem,1), cat(tem,2), cat(tem,3), cat(tem,4)
    flat = HistGradientBoostingClassifier(random_state=0).fit(flat_feats(OBtr,MKtr,PLtr,AXtr), ytr)
    pf = flat.predict_proba(flat_feats(OBte,MKte,PLte,AXte))[:,1]
    bnd = (pf > 0.3) & (pf < 0.7)
    print(f"\ncommon test={len(yte)} frames, pos {yte.mean():.1%} | boundary={int(bnd.sum())} (pos {yte[bnd].mean():.1%})")
    fm = metrics(yte, pf, bnd)
    hdr = f"{'model':<14}{'AUC':>7}{'AUC_bnd':>9}{'rec@FPR.05':>12}{'rec@FPR.01':>12}{'FPR@rec.95':>12}"
    print("\n" + hdr)
    print(f"{'flat(HistGBT)':<14}{fm['auc']:>7.3f}{fm['auc_bnd']:>9.3f}{fm['rec05']:>12.3f}{fm['rec01']:>12.3f}{fm['fpr95']:>12.3f}")
    for mode in ["bce", "supcon"]:
        R = []
        for sd in SEEDS:
            r = np.random.RandomState(sd); idx = r.permutation(len(ytr)); nv = int(.15*len(ytr))
            tr = (OBtr[idx[nv:]], MKtr[idx[nv:]], PLtr[idx[nv:]], AXtr[idx[nv:]], ytr[idx[nv:]])
            va = (OBtr[idx[:nv]], MKtr[idx[:nv]], PLtr[idx[:nv]], AXtr[idx[:nv]], ytr[idx[:nv]])
            mdl = train(tr, va, dims, mode, sd)
            p = predict(mdl, OBte, MKte, PLte, AXte); R.append(metrics(yte, p, bnd))
        agg = {k: np.mean([r[k] for r in R]) for k in R[0]}; sd_ = {k: np.std([r[k] for r in R]) for k in R[0]}
        name = "enc-BCE" if mode == "bce" else "enc-SupCon"
        print(f"{name:<14}{agg['auc']:>7.3f}{agg['auc_bnd']:>9.3f}{agg['rec05']:>12.3f}{agg['rec01']:>12.3f}{agg['fpr95']:>12.3f}"
              f"   (bnd±{sd_['auc_bnd']:.3f})")


if __name__ == "__main__":
    main()
