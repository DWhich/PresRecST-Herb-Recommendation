from engine import *
from build_a import predict
from residual import support, enhance_chapter

def prior(d,b):
    means=np.stack([unit((d.Y[tr].sum(0)+3)[None,:])[0] for tr,va in d.folds()])
    pop=means[d.bin]
    if b.compact:pop=np.take_along_axis(pop,b.ids,axis=1)
    return np.log(np.clip(pop/.012,.17,4.))

def change(d,b,x,scale=.19,thresh=2.3,relevance=.0):
    v=np.clip(1.-thresh/d.r[:,None],0,1)
    w=(v*b.gate)**.60
    adj=np.clip(.94*b.style-.85*x+relevance*np.log(.6+50*b.specific),-2.,2.)
    return np.exp(w*scale*adj)

if __name__=='__main__':
    d=Data(opt)
    b=Signals(d,56)
    base=predict(d,b,.75)
    comp=support(d,b)
    original=rank5(base[d.n:])
    p=base*enhance_chapter(d,b,comp,.43,1.8,.25,.10)
    x=prior(d,b)
    print('name             mean   TW   JEM  newY  high  hi_mod   mod   1s   multi    folds test')
    for v in [.0,.10,.16,.22,.28,.36]:
        for th in [1.8,2.35,3.]:
            out=p*change(d,b,x,v,th)
            b.check(out,f'{v} {th}',v in (.16,.22,.28) and th==2.35)
