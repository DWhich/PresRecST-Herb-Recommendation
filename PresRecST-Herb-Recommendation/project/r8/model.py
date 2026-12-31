"""PresRecST R8. Read only the contest data and the scores rebuilt in prepare.py."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='3'
import argparse,csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np


def options():
    a=argparse.ArgumentParser()
    here=Path(__file__).resolve().parent
    a.add_argument('--root',type=Path,default=here.parent)
    a.add_argument('--work',type=Path,default=here/'cache')
    a.add_argument('--out',type=Path,default=here/'output')
    return a.parse_args()

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as fp:
        it=csv.reader(fp)
        next(it)
        return list(it)

def encode(sets,n):
    m=np.zeros((len(sets),n),'f')
    for i,l in enumerate(sets): m[i,list(l)]=1
    return m

def unit(p):
    return p/np.maximum(p.sum(1,keepdims=True),1.e-10)

def rank5(p):
    return np.argsort(-p,kind='stable')[:,:5]

def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-30,30)))

class Data:
    def __init__(self,a):
        self.root=a.root
        self.work=a.work
        read=lambda name: rows(a.root/'data'/(name+'.csv'))
        self.herb=[v for k,v in read('items')]
        self.sym=[v for k,v in read('symptoms')]
        self.q=[tuple(json.loads(v)) for k,v in read('user_features')]
        self.test=read('test')
        self.n=n=len(self.q)-len(self.test)
        assert all(i+n==int(k) and tuple(json.loads(v))==self.q[int(k)] for i,(k,v) in enumerate(self.test))
        self.X=X=encode(self.q,len(self.sym))
        self.L=X.sum(1)
        self.Y=Y=np.zeros((n,len(self.herb)),'f')
        for u,h in read('train_interactions'): Y[int(u),int(h)]=1
        self.size=Y.sum(1)
        self.cf=2./(5.+self.size.astype(float))
        self.fold=np.concatenate([np.full(len(v),i) for i,v in enumerate(np.array_split(np.arange(n),5))])
        self.single=self.L==1
        post=np.load(a.work/'posterior.npz')
        self.p=np.r_[post['p_mod_tr'],post['p_mod_ts']]
        self.r=np.r_[post['ratio_tr'],post['ratio_ts']]
        self.r6=self.read('r6')
        self.bin=np.full(len(X),-1)
        self.count=np.zeros(len(X))
        self.dup=np.zeros(n,bool)
        keys=[tuple(row.nonzero()[0]) for row in Y]
        for f,(tr,va) in enumerate(self.folds()):
            c=Counter(self.q[i] for i in tr)
            self.count[va]=[c[self.q[i]] for i in va]
            self.bin[va]=f
            if f<5:
                lab=set(keys[i] for i in tr)
                self.dup[va]=[keys[i] in lab for i in va]
        hf=lambda v: (Y[:,[self.herb.index(w) for w in v.split() if w in self.herb]].sum(1)>0)
        self.m=hf('党参 黄芪 麦冬 天冬 白芍 丹参 连翘 金银花 红花 山楂 香附 板蓝根 苦杏仁 水牛角 人工牛黄 鱼腥草 法半夏 制何首乌 三七 枸杞子 薄荷 川贝母 浙贝母 鸡血藤 蒲公英 淫羊藿 女贞子 墨旱莲')
        self.anc=hf('人参 麝香 麦门冬 天门冬 芍药 犀角 羚羊角 朱砂 雄黄')
        self.mod=self.m&~self.anc
        self.weight=np.clip(self.r[:n],.25,5.)
        self.regime=np.select([self.size<=3,self.anc&~self.m,~self.anc&~self.m,self.anc&self.m],[0,1,2,3],4)
        pi_tr=np.bincount(self.regime)/n
        self.emw=(post['pi_em']/pi_tr)[self.regime]
        self.base=self.f1(self.r6)
    def folds(self):
        for f in range(5):
            yield np.where(self.fold!=f)[0],np.where(self.fold==f)[0]
        yield np.arange(self.n),np.arange(self.n,len(self.q))
    def read(self,k):return np.load(self.work/(k+'.npy'),mmap_mode='r')
    def f1(self,p):
        t=np.argpartition(-p[:self.n],4,axis=1)[:,:5]
        return self.cf*np.take_along_axis(self.Y,t,axis=1).sum(1)
