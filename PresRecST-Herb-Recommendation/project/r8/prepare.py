"""Rebuild R6_B and a compact bank of PresRecST scores from existing raw caches."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='3'
import argparse, sys, json, csv
from pathlib import Path
import numpy as np

def prepare(root, work):
    sys.path.insert(0, str(root))
    from presrecst_lab.r6_finalize import (PS_POOL_SPECS, load_competition_data,
        compute_presc_joint_em_posteriors, calibrate_scores, _row_norm)
    from presrecst_lab.r7_finalize import R7_V3_SPECS
    data=load_competition_data()
    ids=data['train_ids']+data['test_ids']
    n=len(data['train_ids'])
    h=data['num_herbs']
    q=[tuple(data['features'][i]) for i in ids]
    one=np.array([len(x)==1 for x in q])[:,None]
    lab=root/'presrecst_lab'
    work.mkdir(parents=True,exist_ok=True)
    jem=compute_presc_joint_em_posteriors(data,reg_alpha=.10)
    p=np.r_[jem['p_mod_tr'],jem['p_mod_ts']][:,None]
    print('Regimes',jem['pi_tr'],jem['pi_em'],flush=True)
    np.savez(work/'posterior.npz',**jem)
    def branch(specs, reg, fam, full):
        weights={}
        for k,v in fam.items():
            rows=sorted(r for r in specs if r[2]==reg and r[3]==k)
            if not rows: continue
            total=sum(r[-1] for r in rows)
            for name,mode,_,_,rw in rows:
                weights[name,mode]=v*rw/total
        ws=sum(weights.values())
        a=np.zeros((len(q),h),np.float64)
        g=np.zeros_like(a)
        for (name,mode),w in weights.items():
            def read(d):
                return calibrate_scores(np.load(lab/d/(name+'.npy'),mmap_mode='r'),mode=mode)
            for i in range(2):
                if i==0:
                    sl=slice(0,n)
                    arr=read('cache_block')
                else:
                    sl=slice(n,None)
                    arr=read('cache_test_block')
                    d='cache_test_full100'
                    if full>.5 and (lab/(d+'_ms')/(name+'.npy')).exists(): d+='_ms'
                    if (lab/d/(name+'.npy')).exists():
                        arr=(1-full)*arr+full*read(d)
                a[sl]+=(w/ws)*arr
                g[sl]+=(w/ws)*np.log(np.maximum(arr,1e-7))
        np.exp(g,out=g)
        g/=np.maximum(g.sum(1,keepdims=True),1e-12)
        return _row_norm(.75*a.astype('f')+.25*g.astype('f'))
    # Average each family separately so large families do not dominate the vote.
    r6=[({'ps_pure_attn':1},.32,.20),({'ps_pure':.50,'ps_pure_orth':.50},.24,.14),
        ({'pk':1},.24,.22),({'ps_attn':.35,'ps_mlp':.35,'ps_dcn':.20,'ps_moe':.10},.20,.44)]
    def pool(specs, groups, reg, weight, name):
        out=np.zeros((len(ids),h),np.float32)
        for fam,u,v in groups:
            key=work/(name+'_'+reg+'_'+next(iter(fam))+'.npy')
            if not key.exists():
                part=key.with_suffix('.part.npy')
                np.save(part,branch(specs,reg,fam,weight))
                part.replace(key)
            out+=np.where(one,np.float32(u),np.float32(v))*np.load(key,mmap_mode='r')
        np.save(work/(name+'_'+reg+'.npy'),out)
        print(name,reg,'done',flush=True)
        return out
    f,m,b=[pool(PS_POOL_SPECS,r6,reg,.5,'v2') for reg in ['f1','mid','hi']]
    wh=np.clip(.36+.48*p,0,.85)
    wf=np.clip(.20-.18*p,0,.70)
    wm=np.maximum(1.-wh-wf,0)
    out=(wf*f+wm*m+wh*b)/(wf+wm+wh)
    np.save(work/'r6.npy',out)
    top=np.argsort(-out,kind='stable')[:,:5]
    with open(root/'result/submission_r6_B_pure_presrecst_s1.csv',encoding='utf-8-sig') as fp:
        ref={int(r['user_id']):json.loads(r['item_ids']) for r in csv.DictReader(fp)}
    exact=sum(ref[u]==t.tolist() for u,t in zip(ids[n:],top[n:]))
    oof=np.mean([2*len(set(t)&set(data['labels'][u]))/(5+len(data['labels'][u])) for u,t in zip(ids[:n],top[:n])])
    print('R6_B: exact',exact,'/',len(ref),'OOF',oof,flush=True)
    if exact!=len(ref) or abs(oof-.2300772224686963)>.00001: raise ValueError('R6_B mismatch')
    del f,m,b,out
    # As in r7_finalize.load_r7_pool, an optional V3 model needs both caches.
    v3=[r for r in R7_V3_SPECS if all((lab/d/(r[0]+'.npy')).exists()
                                      for d in ('cache_block','cache_test_block'))]
    print('V3 caches present',len(v3),'of',len(R7_V3_SPECS))
    for reg in ['mid','f1']:
        fam=['v3_pk','v3_pattn','v3_hdcn','v3_pmlp','v3_dual']
        fam=[k for k in fam if any(r[2]==reg and r[3]==k for r in v3)]
        pool(v3,[({k:1},1/len(fam),1/len(fam)) for k in fam],reg,.60,'v3')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--work',type=Path,default=Path(__file__).resolve().parent/'cache')
    a=ap.parse_args()
    prepare(a.root.resolve(),a.work)
