"""Fit a regularized marginal-shift estimator from unlabeled symptom features."""
from model import *
from scipy.linalg import solve

def priors(d):
    out=d.work/'covariate.npz'
    if out.exists():return dict(np.load(out))
    keys=['indirect','mix','robust']
    adj={k:np.zeros((6,len(d.herb)),'f') for k in keys}
    x=d.X/d.L[:,None]**.55
    for f,(tr,va) in enumerate(d.folds()):
        # A target fold contributes symptoms only. Never read its interactions.
        x1=x[tr].astype('d')
        x2=x[va].astype('d')
        y=d.Y[tr].astype('d')
        mu=x1.mean(0)
        p=y.mean(0)
        xu=x1-mu
        yu=y-p
        g=(xu.T@yu)/len(tr)
        var=p*(1-p)+.002
        cov=xu.T@xu/len(tr)
        dy=x2.mean(0)-mu
        sd=np.sqrt((mu+.001)*(1/len(tr)+1/len(va)))
        for k in keys:
            delta=dy.copy()
            if k in ['robust','mix']:
                delta=np.clip(delta,-2.5*sd,2.5*sd)
                delta-=np.maximum(0,delta.sum())*mu/mu.sum()
            if k in ['indirect','mix']:
                W=g/np.sqrt(var)
                beta=solve(W@W.T+.04*cov+np.eye(len(mu))*.00005,delta,assume_a='pos')
                adj[k][f]=((g.T@beta)/var)
            else:
                beta=solve(cov+np.eye(len(mu))*.001,delta,assume_a='pos')
                db=(g.T@beta)/var
                adj[k][f]=db
    np.savez(out,**adj)
    return adj



def excess(y):
    # Estimate proportion of exposures explained by short local bursts vs overall prevalence.
    n,h=y.shape
    c=np.vstack([np.zeros(h,'f'),y.cumsum(0)])
    mu=y.mean(0)
    burst=np.zeros_like(y)
    for width in (32,96,256,576):
        st=np.arange(0,n-width+1,width//8)
        obs=c[st+width]-c[st]
        cutoff=width*mu+3.*np.sqrt(width*mu*(1-mu)+1.)+2.
        ii,hh=np.where(obs>cutoff)
        for v,b in zip(ii,hh):
            k=st[v]
            wt=(obs[v,b]-cutoff[b])/(obs[v,b]+1)
            burst[k:k+width,b]=np.maximum(burst[k:k+width,b],wt)
    return y*burst
