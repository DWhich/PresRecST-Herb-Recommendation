"""R9 source-conditioned PresRecST fusion. Requires the sibling r8 directory."""
import sys
from pathlib import Path
import argparse

def args():
    a=argparse.ArgumentParser()
    here=Path(__file__).resolve().parent
    a.add_argument('--root',type=Path,default=here.parent)
    a.add_argument('--work',type=Path)
    a.add_argument('--out',type=Path,default=here/'output')
    a.add_argument('--study',action='store_true')
    opt=a.parse_args()
    if opt.work is None:opt.work=opt.root/'r8'/'cache'
    return opt

opt=args()
sys.path.insert(0,str(opt.root/'r8'))
from model import Data, np, unit, rank5, rows, json, sigmoid
from run import Calibrator, reroute, RECIPES, metrics, export
from topics import encode_topics

def bank(d):
    """Fit the fold-local R8 router once. The cache is optional."""
    tag=d.work/'r9_precomputed'
    tag.mkdir(exist_ok=True)
    names=['b','pre','prealt','lex','shift','burst','keep','gate','proto','route']
    if not all((tag/(k+'.npy')).exists() for k in names):
        c=Calibrator(d)
        route,base=reroute(d)
        b=c.score(RECIPES['R8_B'],route,base)
        pre=unit(c.score((.32,.16,.32,.08,1,.25,0.),route,base))
        alt=unit(c.score((.68,.12,.32,.08,1,.25,0.),route,base))
        for k,v in zip(names,[b,pre,alt,c.lex,c.shift,c.burst,c.unchanged,c.gate,c.proto,route]):
            np.save(tag/(k+'.npy'),v)
    return {k:np.load(tag/(k+'.npy'),mmap_mode='r') for k in names}

def style(d):
    # Estimate the style of an item from OTHER items and symptoms in the same record.
    # Using the strong modern and classical markers already defined in the project.
    out=[]
    for tr,va in d.folds():
        y=d.Y[tr]
        z=np.log(np.clip(d.r[tr],.4,7))
        z-=z.mean()
        a=(d.mod[tr].astype('f')-d.anc[tr].astype('f'))
        a-=a.mean()
        h=y.T@(1.4*z+a)/(y.sum(0)+20)
        ctx=((y@h)[:,None]-h[None,:])/np.sqrt(np.maximum(d.size[tr,None]-1,1))
        score=(y*ctx).sum(0)/(y.sum(0)+30)
        r=.56*score+.44*(y.T@z)/(y.sum(0)+20)
        r-=np.average(r,weights=y.sum(0))
        out.append(np.clip(r/(np.std(r[:200])+1.e-6),-2.25,2.25))
    return np.array(out,dtype='f')

class Signals:
    def __init__(self,d,k=None):
        self.d=d
        b=bank(d)
        self.ref=rank5(b['b'][d.n:])
        source=rows(d.root/'r8'/'output'/'R8_B.csv')
        assert [u for u,_ in source]==[u for u,_ in d.test]
        assert np.array_equal(self.ref,np.array([json.loads(v) for _,v in source]))
        self.f0=d.f1(b['b'])
        self.keep=b['keep']
        self.u=np.clip(1.-1.17/d.r[:,None],0,1)
        self.gate=b['gate']
        self.anc=(1-self.u)**1.55
        self.route=b['route'][:,None]
        self.compact=k is not None
        shapes,items,names=encode_topics(d)
        specific=unit(shapes**4.0)@unit(items**1.35)
        if self.compact:
            ids=np.argpartition(-(b['b']+.40*specific),k,axis=1)[:,:k]
            self.ids=ids
            self.labels=np.take_along_axis(d.Y,ids[:d.n],axis=1)
        def take(x):return np.take_along_axis(x,self.ids,axis=1) if self.compact else x
        self.refp=take(b['b'])
        self.pre=take(b['pre'])
        self.alt=take(b['prealt'])
        self.proto=take(b['proto'])
        self.specific=take(specific)
        self.lex=take(b['lex'][d.bin])
        self.burst=take(b['burst'])
        self.shift=take(b['shift'][d.bin])
        self.style=take(style(d)[d.bin])
        print('R8_B verified',len(self.ref),'OOF',self.f0.mean(),flush=True)

    def score(self,classic=.0,lex=0.,shift=0.,burst=0.,semantic=0.,mass=.22,era=0.,specific=0.,
              power=1.65,protect=True):
        p=self.pre+classic*(self.alt-self.pre)
        delta=self.anc*(lex*self.lex+shift*self.shift-burst*self.burst)
        delta+=self.gate*(era*self.style+semantic*np.log(.25+90*self.proto))
        adjusted=p*np.exp(delta)
        if self.compact:
            # Retain the original tail mass during rapid ablations.
            p=adjusted/np.maximum(1.+(adjusted-p).sum(1,keepdims=True),1.e-8)
        else:
            p=unit(adjusted)
        proto=(1-specific)*self.proto+specific*self.specific
        amt=mass*self.gate**power
        p=(1-amt)*p+amt*proto
        if protect:p[self.keep]=self.refp[self.keep]
        return p

    def check(self,p,label,detail=False):
        n=self.d.n
        d=self.d
        t=np.argpartition(-p,4,axis=1)[:,:5]
        item=np.take_along_axis(self.ids,t,1) if self.compact else t
        y=self.labels if self.compact else d.Y
        f=d.cf*np.take_along_axis(y,t[:n],axis=1).sum(1)
        df=f-self.f0
        dt=(np.sort(item[n:])!=np.sort(self.ref)).any(1)
        vals=[df.mean(),np.average(df,weights=d.weight),np.average(df,weights=d.emw)]
        for m in (~d.dup,d.r[:n]>=1.5,(d.r[:n]>=1.5)&d.mod,d.mod,d.single[:n],~d.single[:n]):vals.append(df[m].mean())
        folds=[df[d.fold==i].mean()*10000 for i in range(5)]
        print(f'{label:15s}',*(f'{x*1e4:5.1f}' for x in vals),''.join(f'{x:4.0f}' for x in folds),dt.sum(),flush=True)
        if detail:
            from collections import Counter
            changes=Counter((s,tuple(set(a)-set(b)),tuple(set(b)-set(a))) for s,a,b in zip(d.q[n:],self.ref,item[n:]) if set(a)!=set(b))
            print(' | '.join(''.join(d.sym[i] for i in q)+str(n)+':'+','.join(d.herb[j] for j in a)+'>'+','.join(d.herb[j] for j in b) for (q,a,b),n in changes.most_common(14)))

def experiment():
    d=Data(opt)
    b=Signals(d,55)
    print('name             mean   TW   JEM  newY  high  hi_mod   mod   1s   multi    folds test')
    for key,vals in [('classic',[.35,.7,1.,1.4]),('lex',[.07,.15,.24]),('shift',[.04,.09]),
                     ('burst',[.5,-.5]),('semantic',[.08,.18]),('mass',[.30,.41,.54]),
                     ('specific',[.5,1.]),('era',[.06,.12,.22])]:
        for v in vals:b.check(b.score(**{key:v}),key+str(v))
    for i,params in enumerate([(.6,.04,.025,.12,.04,.40,.05,.36),(.75,.08,.03,0.,.08,.45,.08,.4),
                               (.4,.04,.02,.0,.02,.35,.04,.3),(.5,.08,.04,.0,.0,.52,.08,.55)]):
        b.check(b.score(*params),f'try{i}',True)

if __name__=='__main__':experiment()
