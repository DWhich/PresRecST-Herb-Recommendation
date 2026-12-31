from engine import *
from build_a import predict
from scipy.sparse import csr_matrix

def support(d,b):
    # Estimate out-of-block symptom enrichment with a pseudocount, no labels on va.
    X=csr_matrix(d.X)
    ratio=np.zeros(len(d.X),'f')
    freq=np.zeros_like(b.refp)
    confidence=np.zeros_like(b.refp)
    for tr,va in d.folds():
        a=d.X[tr].sum(0)
        expected=a*(len(va)/len(tr))
        observed=d.X[va].sum(0)
        z=np.log((observed+12)/(expected+12))
        ratio[va]=X[va]@z/d.L[va]
        y=d.Y[tr]
        counts=X[va]@(X[tr].T@y)
        f=counts/(y.sum(0)+30)
        if b.compact:
            f=np.take_along_axis(f,b.ids[va],1)
            counts=np.take_along_axis(counts,b.ids[va],1)
        freq[va]=f
        confidence[va]=counts/(counts+25)
    return ratio[:,None],freq,confidence

def enhance_chapter(d,b,components,amp=.43,gamma=1.7,focus=.2,tiny=.0):
    ratio,freq,confidence=components
    cov=np.clip(1+gamma*ratio,.3,1.35)
    specificity=np.clip(.55+1.6*freq,.6,1.15)
    weight=(1-focus)+focus*specificity
    boost=np.clip(amp*cov*weight,0,.49)
    other=tiny*np.clip(ratio*2,0,1)*confidence*b.anc
    return np.exp(b.lex*np.where(b.keep[:,None],boost,other))

def measure():
    d=Data(opt)
    b=Signals(d,60)
    comp=support(d,b)
    for i in np.unique(np.flatnonzero(d.single[d.n:] & b.keep[d.n:])[:2]):print(i,comp[0][i+d.n])
    base=predict(d,b,.75)
    print('name             mean   TW   JEM  newY  high  hi_mod   mod   1s   multi    folds test')
    for amp in [.38,.42,.45,.48]:
        for g in [1.,2.,3.]:
            for focus in [0.,.5]:
                p=base*enhance_chapter(d,b,comp,amp,g,focus)
                b.check(p,f'{amp} {g} {focus}')
    for t in [.07,.14,.21]:
        p=base*enhance_chapter(d,b,comp,.42,2.,.3,t)
        b.check(p,'plus'+str(t),True)
if __name__=='__main__':measure()
