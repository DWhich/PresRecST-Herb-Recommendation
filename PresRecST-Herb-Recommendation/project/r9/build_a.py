from engine import *
from finalize import save

def predict(d,b,level):
    # Restrict the F1-heavy branch to multi-symptom records.
    g=(~d.single[:,None]).astype('f')
    conf=np.clip(1.-2.50/d.r[:,None],0.,1.)
    # Smooth extrapolation only in the far tail of the covariate shift.
    p=b.score(classic=.60*g,shift=.055*g,burst=.33*g,
              mass=.37+level*.26*conf, semantic=-.045*level*conf,
              era=.06+level*.10*conf, specific=.30+.20*level*conf,power=2.4)
    return p

if __name__=='__main__':
    d=Data(opt)
    b=Signals(d,60 if opt.study else None)
    for level in ([0,.45,.75,1.,1.25,1.5] if opt.study else [.75]):
        p=predict(d,b,level)
        if opt.study:b.check(p,f'level {level}',level in [0,1])
        else:save(d,b,p,'R9_A',dict(level=level))
