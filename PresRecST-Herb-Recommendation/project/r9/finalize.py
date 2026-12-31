"""Regenerate recommendations, validate the submission and save paired diagnostics."""
from engine import opt, Signals, Data, metrics, export, np, json, rank5, rows
from collections import Counter

def save(d,b,p,name,params):
    out=opt.out
    out.mkdir(exist_ok=True,parents=True)
    assert p.shape==(len(d.q),len(d.herb)) and np.isfinite(p).all()
    top=rank5(p[d.n:])
    report=export(d,out,name,top,b.ref)
    f1=d.f1(p)
    report.update({
        'recipe':params,
        'ref_oof':float(b.f0.mean()),
        'ref_platform':0.1961506505034304,
        'paired':metrics(d,f1,b.f0),
        'kept_anchor_rows':int(b.keep[d.n:].sum()),
        'changed_anchor_rows':int((b.keep[d.n:]&(np.sort(top)!=np.sort(b.ref)).any(1)).sum()),
    })
    if not report['changed_anchor_rows']:
        assert np.array_equal(top[b.keep[d.n:]],b.ref[b.keep[d.n:]])
    delta=f1-b.f0
    for key,m in [('shift_modern',(d.r[:d.n]>=1.5)&d.mod),('low_shift',d.r[:d.n]<1.5)]:
        report['paired']['slices'][key]={'n':int(m.sum()),'delta':float(delta[m].mean()),'f1':float(f1[m].mean())}
    ch=(np.sort(top)!=np.sort(b.ref)).any(1)
    report['changed_shifted']=int((ch&(d.r[d.n:]>=1.5)).sum())
    report['oof_wins']=int((delta>0).sum())
    report['oof_losses']=int((delta<0).sum())
    (out/(name+'.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(name,report,flush=True)
    swaps=Counter((s,tuple(set(a)-set(b)),tuple(set(b)-set(a))) for s,a,b in zip(d.q[d.n:],b.ref,top) if set(a)!=set(b))
    print(' | '.join(''.join(d.sym[i] for i in q)+str(n)+':'+','.join(d.herb[j] for j in a)+'>'+','.join(d.herb[j] for j in a2) for (q,a,a2),n in swaps.most_common(18)))
