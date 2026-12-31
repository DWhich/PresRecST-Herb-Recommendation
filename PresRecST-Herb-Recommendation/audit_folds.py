"""Regenerate per-fold F1@5 and inspect the final five-herb sets.
Example: python audit_folds.py --work <run>/work --out <fresh-directory>
Run after run_final.py. Reads archived submission for a consistency check.
"""
import sys, csv, json
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base/"project"/"r9"),str(base/"project"/"r8")]
if "--out" not in sys.argv or "--work" not in sys.argv:
    raise SystemExit(__doc__)
from engine import Data, Signals, np, opt, rank5, rows
from build_a import predict
from residual import support,enhance_chapter
from selection import prior,change

def save(name,header,records):
    with (opt.out/name).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(header)
        w.writerows(records)
def run():
    opt.out.mkdir(parents=True,exist_ok=False)
    d=Data(opt)
    b=Signals(d)
    P=predict(d,b,.75)
    P*=enhance_chapter(d,b,support(d,b),.43,1.8,.25,.10)
    P*=change(d,b,prior(d,b),.16,2.35)
    f=d.f1(P)
    top=rank5(P[d.n:])
    raw=rows(base/"results/original/R9_B.csv")
    assert [x[0] for x in raw]==[x[0] for x in d.test]
    assert np.array_equal(top,[json.loads(x[1]) for x in raw])
    assert np.isfinite(P).all()
    print("score matrix:",P.shape,"verified submission rows:",len(top))
    stats=[]
    def add(k,mask):
        i=np.flatnonzero(mask)
        vals=[k,len(i),int(d.single[i].sum()),int((~d.single[i]).sum()),float(f[i].mean())]
        stats.append(vals)
        print(*vals)
    for i in range(5):
        add("第%d折"%(i+1),d.fold==i)
    add("全部",np.ones(d.n,bool))
    add("单症",d.single[:d.n])
    add("多症",~d.single[:d.n])
    add("高偏移",d.r[:d.n]>=1.5)
    add("训练侧未见症状组合",d.count[:d.n]==0)
    report=json.loads((base/"results/original/R9_B.json").read_text(encoding="utf8"))
    assert np.isclose(f.mean(),report["paired"]["f1"],rtol=0,atol=1e-12)
    save("folds.csv",["验证分组","记录数","单症数","多症数","本地F1@5"],stats)
    save("oof_scores.csv",["user_id","验证折","症状数","实际药味数","命中数","F1@5"],
        ((i,int(d.fold[i]+1),int(d.L[i]),int(d.size[i]),int(round(f[i]/d.cf[i])),float(f[i]))for i in range(d.n)))
    pred=[["、".join(d.sym[j] for j in d.q[int(u)]),*[d.herb[k] for k in hs]] for (u,_),hs in zip(d.test,top)]
    save("test_readable.csv",["user_id","症状","药物1","药物2","药物3","药物4","药物5"],
        ([u,*z]for (u,_),z in zip(d.test,pred)))
    combos=Counter(tuple(sorted(hs)) for hs in top)
    herbs=Counter(int(h) for hs in top for h in hs)
    save("herb_counts.csv",["item_id","药名","入选条数","入选占比"],([i,d.herb[i],n,n/len(top)]for i,n in herbs.most_common()))
    print("Distinct Top5 sets:",len(combos),"distinct herbs:",len(herbs))
    print("All checks passed. Test labels were not used.")
if __name__=="__main__":run()
