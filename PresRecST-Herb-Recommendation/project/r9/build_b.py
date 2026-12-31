"""Last candidate, evaluated against the confirmed R9_A reference and R8_B."""
from engine import *
from build_a import predict
from residual import support,enhance_chapter
from selection import prior,change

def run():
    d=Data(opt)
    b=Signals(d)
    a=predict(d,b,.75)
    top_a=rank5(a[d.n:])
    ref=rows(d.root/'r9/output/R9_A.csv')
    assert [u for u,_ in ref]==[u for u,_ in d.test]
    assert np.array_equal(top_a,np.array([json.loads(v) for _,v in ref]))
    ref_f1=d.f1(a)
    beta=[.43,1.8,.25,.10]
    coef=[.16,2.35]
    boost=enhance_chapter(d,b,support(d,b),*beta)
    # The two adjustments are computed independently from unlabeled symptoms and fit-side labels.
    p=a*boost
    lexical_metrics=metrics(d,d.f1(p),ref_f1)
    del boost
    p*=change(d,b,prior(d,b),*coef)
    assert np.isfinite(p).all() and p.shape==a.shape
    top=rank5(p[d.n:])
    f1=d.f1(p)
    opt.out.mkdir(exist_ok=True,parents=True)
    summary=export(d,opt.out,'R9_B',top,top_a)
    changed=(np.sort(top)!=np.sort(top_a)).any(1)
    anchor=b.keep[d.n:]
    masks={'shifted_modern':(d.r[:d.n]>=1.5)&d.mod, 'ordinary':d.r[:d.n]<1.5}
    summary.update(ref='R9_A',ref_platform=.19648200715604885,
        params={'chapter':beta,'style':coef},ref_oof=float(ref_f1.mean()),
        paired=metrics(d,f1,ref_f1),R8_B=metrics(d,f1,b.f0),
        lexical_only=lexical_metrics, changed_anchor=int((anchor&changed).sum()),
        changed_high_shift=int(((d.r[d.n:]>=1.5)&changed).sum()),
        test_anchor_groups=sorted({'+'.join(d.sym[i] for i in q) for q,ok in zip(d.q[d.n:],anchor&changed) if ok}))
    for k,m in masks.items():
        summary['paired']['slices'][k]=dict(n=int(m.sum()),f1=float(f1[m].mean()),delta=float((f1-ref_f1)[m].mean()))
    path=opt.out/'R9_B.json'
    path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    print(summary['paired'],summary['changed'],summary['changed_anchor'],summary['test_anchor_groups'],summary['sha256'])
    from collections import Counter
    swaps=Counter((s,tuple(set(old)-set(new)),tuple(set(new)-set(old))) for s,old,new in zip(d.q[d.n:],top_a,top) if set(old)!=set(new))
    print(' | '.join(''.join(d.sym[i] for i in q)+str(n)+':'+','.join(d.herb[j] for j in old)+'>'+','.join(d.herb[j] for j in new) for (q,old,new),n in swaps.most_common(18)))
if __name__=='__main__':run()
