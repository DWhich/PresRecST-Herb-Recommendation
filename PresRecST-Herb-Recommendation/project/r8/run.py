"""R8 prediction and paired evaluation. Use prepare.py first, with the same --work."""
from model import Data, options, np, csv, json, rows, rank5, unit, sigmoid
from prior import priors, excess
from lexical import lex_features
from topics import encode_topics
from scipy.sparse import csr_matrix
from hashlib import sha256

# F1 blend, mid blend, lexical shift, marginal shift, burst, semantic tilt, topic mass
RECIPES = {
    'R8_A': (.15, .28, .30, .080, 1.20, .20, .00),
    'R8_B': (.32, .16, .32, .080, 1.00, .25, .22),
    'R8_C': (.40, .10, .00, .120, 1.30, .00, .00),
}

def posterior(d, tr, va):
    """Refit the joint EM routing step on fit-side labels only for each OOF block."""
    regime = d.regime[tr]
    prior = np.bincount(regime) / len(tr)
    n_sym = d.X.shape[1]
    seen = d.X[tr].sum(axis=0) > 0
    by_sym = np.full((5,n_sym), .5)
    by_len = np.full((5,6), .5)
    lengths = np.minimum(d.L.astype(int), 6) - 1
    for i in range(5):
        ix = tr[regime == i]
        by_sym[i] += d.X[ix].sum(axis=0)
        by_len[i] += np.bincount(lengths[ix], minlength=6)
    ll = d.X[:,seen] @ np.log(unit(by_sym)[:,seen]).T + np.log(unit(by_len))[:,lengths].T
    def project(mat, pi):
        z = mat + np.log(pi)
        return unit(np.exp(z-z.max(1,keepdims=True)))
    pi = prior.copy()
    for _ in range(300):
        pi = .90 * project(ll[d.n:], pi).mean(0) + .10 * prior
    p = project(ll[va],pi)
    return .55 * (p[:,3] + p[:,4]) + .45 * sigmoid(np.log(d.r[va]) / .75)

def reroute(d):
    route = d.p.copy()
    for tr, va in d.folds():
        if va[0] < d.n:
            route[va] = posterior(d,tr,va)
    wh = np.clip(.36+.48*route[:,None],0,.85)
    wf = np.clip(.20-.18*route[:,None],0,.70)
    wm = np.maximum(1-wh-wf,0)
    ref = (wf*d.read('v2_f1')+wm*d.read('v2_mid')+wh*d.read('v2_hi')) / (wf+wm+wh)
    assert np.allclose(ref[d.n:],d.r6[d.n:],rtol=1.e-6,atol=1.e-9)
    return route,ref

def standardized(x):
    return np.clip(x / np.maximum(x[:,:200].std(1,keepdims=True),1.e-6),-2.6,2.6)

class Calibrator:
    def __init__(self,d):
        self.d = d
        self.lex = lex_features(d)
        v = priors(d)
        self.shift = (.50*standardized(v['mix'])+.30*standardized(v['indirect'])
                      + .20*standardized(v['robust']))
        # Estimate local and global over-representation within each training fold.
        x = csr_matrix(d.X)
        self.burst = np.zeros_like(d.r6)
        for tr,va in d.folds():
            y = d.Y[tr]
            z = excess(y)
            g = z.sum(0)/(y.sum(0)+20)
            s = (x[tr].T@z+10*g[None,:])/(x[tr].T@y+10)
            self.burst[va] = .93*g + .07*(x[va]@s)/d.L[va,None]
        self.unchanged = d.single & (d.count >= np.where(d.bin==5,.015,.012)*d.n)
        self.unshifted = .64*d.read('v3_f1')+.36*d.read('v2_f1')
        self.mid = d.read('v3_mid')
        self.u = np.clip(1.-1.17/d.r,0,1)[:,None]
        q,h,names = encode_topics(d)
        q = q**2.2
        self.proto = unit(q)@h
        self.gate = self.u*np.minimum(q.max(1,keepdims=True),1.)
        print('Topics',len(names),'protected test rows',self.unchanged[d.n:].sum())

    def score(self, cfg, route, base):
        classic,mid,lex,shift,burst,semantic,mass = cfg
        d = self.d
        drift = np.clip(.58*np.log(np.maximum(d.r,.01))+.9*(route-.48),0.,1.)
        w = classic*(1-drift[:,None])
        p = (1.-w-mid)*base + w*self.unshifted + mid*self.mid
        adj = (lex*self.lex+shift*self.shift)[d.bin]-burst*self.burst
        p *= np.exp((1-self.u)**1.55*adj)
        if semantic:
            p *= np.exp(semantic*self.gate*np.log(.25+90*self.proto))
        if mass:
            amt = mass*self.gate**1.65
            p = (1.-amt)*unit(p)+amt*self.proto
        p[self.unchanged] = base[self.unchanged]
        if not np.isfinite(p).all():
            raise ValueError('Non-finite scores')
        return p

def export(d, out, name, top, ref):
    path = out/(name+'.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['user_id','item_ids'])
        for (uid,_),t in zip(d.test,top,strict=True):
            writer.writerow([uid,json.dumps(t.tolist(),separators=(',',':'))])
    with path.open(encoding='utf-8-sig',newline='') as fp:
        rd = csv.reader(fp)
        assert next(rd)==['user_id','item_ids']
        all_rows = list(rd)
    assert len(all_rows)==len(set(k for k,v in all_rows))==len(d.test)==6753
    for (uid,t),(expect,_),arr in zip(all_rows,d.test,top,strict=True):
        v = json.loads(t)
        assert uid==expect and len(v)==len(set(v))==5 and v==arr.tolist()
        assert all(type(j) is int and 0<=j<len(d.herb) for j in v)
    diff = (np.sort(top)!=np.sort(ref)).any(1)
    overlap = np.array([len(set(a)&set(b)) for a,b in zip(top,ref)])
    return dict(rows=len(top), changed=int(diff.sum()), mean_overlap=float(overlap.mean()),
                sha256=sha256(path.read_bytes()).hexdigest())

def metrics(d, score, ref):
    df = score-ref
    masks = {'single':d.single[:d.n], 'multiple':~d.single[:d.n], 'new_query':d.count[:d.n]==0,
             'new_formula':~d.dup, 'shifted':d.r[:d.n]>=1.5, 'modern_marker':d.mod}
    return dict(f1=float(np.mean(score)),delta=float(df.mean()),
                fold_delta=[float(df[d.fold==f].mean()) for f in range(5)],
                shift_weighted_delta=float(np.average(df,weights=d.weight)),
                joint_em_delta=float(np.average(df,weights=d.emw)),
                slices={k:dict(n=int(mask.sum()),f1=float(score[mask].mean()),
                               delta=float(df[mask].mean())) for k,mask in masks.items()})

def main():
    a = options()
    d = Data(a)
    a.out.mkdir(exist_ok=True,parents=True)
    original = rows(a.root/'result/submission_r6_B_pure_presrecst_s1.csv')
    ref_top = np.array([json.loads(v) for k,v in original])
    assert [k for k,v in original]==[k for k,v in d.test]
    assert np.array_equal(rank5(d.r6[d.n:]),ref_top)
    model = Calibrator(d)
    route,base = reroute(d)
    ref_f1 = d.f1(base)
    report = dict(r6_source_oof=float(d.base.mean()),r6_fold_router=metrics(d,ref_f1,ref_f1),
                  test_label_access=False,protected_rows=int(model.unchanged[d.n:].sum()))
    for name,cfg in RECIPES.items():
        p = model.score(cfg,route,base)
        top = rank5(p[d.n:])
        guard = model.unchanged[d.n:]
        assert np.array_equal(top[guard],ref_top[guard])
        record = export(d,a.out,name,top,ref_top)
        record['params'] = cfg
        record['fold_router'] = metrics(d,d.f1(p),ref_f1)
        del p
        old = model.score(cfg,d.p,d.r6)
        assert np.array_equal(rank5(old[d.n:]),top)
        record['source_router'] = metrics(d,d.f1(old),d.base)
        del old
        report[name] = record
        print(name,record['changed'],record['fold_router'],flush=True)
    path = a.out/'validation.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(path)

if __name__=='__main__':
    main()
