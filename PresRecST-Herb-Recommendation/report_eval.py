"""Recompute same-fold controls and ablations. Run beside run_final.py in the offline package.
python report_eval.py [original_project_with_cache_block]
Without the optional argument use the saved control top-5 sets in report_controls.npz.
"""
import csv, sys, json, numpy as np
from pathlib import Path
home=Path(__file__).resolve().parent
if not (home/'project').exists():home=home.parent/'PresRecST_R9B'
raw=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
dest=Path(__file__).resolve().parent
work=dest/'report_work'
work.mkdir(exist_ok=True)
import shutil
for f in (home/'base_cache').glob('*.np*'):
 if not (work/f.name).exists():shutil.copy2(f,work/f.name)
sys.path[:0]=[str(home/'project'/'r9'),str(home/'project'/'r8')]
sys.argv=[sys.argv[0],'--work',str(work)]
from engine import Data,Signals,opt,rank5
from build_a import predict
from residual import support, enhance_chapter
from selection import prior,change
d=Data(opt)
n=d.n
controls=['P0_Vanilla_PresRecST4PD','P2_PresRecST_SDTKG_MT_Bottleneck','PS_Pure_CrossAttn_EM065','PS_Dual_CrossAttn_EM065']
file=dest/'report_controls.npz'
if raw:
 data={}
 for name in controls:
  p=np.load(raw/'presrecst_lab'/'cache_block'/(name+'.npy'),mmap_mode='r')
  assert p.shape==d.Y.shape and np.isfinite(p).all()
  data[name]=rank5(p).astype('int16')
 np.savez_compressed(file,**data)
data=np.load(file)
results=[]
def output(name,s):
 row=[name]+[float(np.mean(s[i])) for i in [np.ones(n,bool),d.single[:n],~d.single[:n],*[d.fold==k for k in range(5)]]]
 print(name,' '.join('%.7f'%x for x in row[1:]),flush=True)
 results.append(row)
def score(t):
 return np.take_along_axis(d.Y,t,axis=1).sum(1)*d.cf
m=np.zeros((n,5),int)
for tr,va in list(d.folds())[:5]:m[va]=np.argsort(-d.Y[tr].sum(0),kind='stable')[:5]
output('Popular',score(m))
for key in controls:output(key,score(data[key]))
b=Signals(d)
a=predict(d,b,.75)
h=enhance_chapter(d,b,support(d,b),.43,1.8,.25,.10)
g=change(d,b,prior(d,b),.16,2.35)
output('Neither',d.f1(a))
output('StyleOnly',d.f1(a*g))
output('SymptomOnly',d.f1(a*h))
full=a*h*g
output('Full',d.f1(full))
assert abs(results[-1][1]-.2345959860048809)<1.e-12
assert np.array_equal(rank5(full[n:]),[json.loads(s) for u,s in list(csv.reader((home/'results/original/R9_B.csv').open(encoding='utf-8-sig')))[1:]])
with open(dest/'report_scores.csv','w',encoding='utf-8-sig',newline='') as fp:
 w=csv.writer(fp)
 w.writerow(['模型','总体','单症','多症','第1折','第2折','第3折','第4折','第5折'])
 w.writerows(results)
print('PASS')

