"""Optional lexical extrapolation experiment.

Some consecutive stretches of training prescriptions are dominated by one item.
Use the order of peaks in the fit side to estimate enrichment of unrepresented
name groups. The only language feature is approximate simplified stroke order.
No hidden ID order is assumed within the test set.
"""
from model import *

# A partial ordinal vocabulary. Missing initials are neutral.
GROUPS={
2:'丁|人儿',
3:'三干土大|小山|川广女马',
4:'天五木车|水|牛升丹乌巴',
5:'甘玉艾石龙|生白代冬瓜|半玄母',
6:'地芍芒西百|当肉朱竹血全|冰刘防红',
7:'麦芫芡芜苍苏杜杞杏豆连|吴牡何皂延|羌沙沉没补诃阿陈附鸡',
8:'青苦枇松枣郁虎|昆知使乳金狗|炙夜泽炒河细贯降',
9:'珍胡草茯茴茵茺茜荆荜枳枸柏柿栀厚砂威牵韭|虻骨香禹独胆|前姜炮神穿',
10:'秦蚕莲莱荷莪桂桔桃夏|柴党射鬼|高益海桑',
11:'黄菊菟萝|常蛇罂银猪甜梨|商麻鹿旋淡清羚绿续',
12:'斑葛葱葶紫硫琥|蛤雄黑|寒滑犀款',
13:'槐蓖蒺蒲雷硼|蜂蜈蜀|蔻',
14:'槟磁蔓酸|蝉|熊',
15:'樟蕤|蝎僵|熟鹤',
16:'薄薏橘薤|燕|壁',
17:'藁檀',
18:'藜覆瞿鳖',19:'藕藿蟾',21:'麝露'}
def ordinal(names):
    mapping={c:t+.9*j/len(chars.replace('|','')) for t,chars in GROUPS.items()
             for j,c in enumerate(chars.replace('|',''))}
    return np.array([mapping.get(name[0],np.nan) for name in names])

def lex_features(d):
    from sklearn.isotonic import IsotonicRegression
    order=ordinal(d.herb)
    z=[]
    for f,(tr,va) in enumerate(d.folds()):
        y=d.Y[tr]
        mu=y.mean(0)
        # Choose reliable landmarks without accessing labels of the held-out block.
        c=np.vstack([np.zeros(y.shape[1],'f'),y.cumsum(0)])
        wid=96
        obs=c[wid::4]-c[:-wid:4]
        peak=(obs.max(0)-wid*mu)/np.sqrt(wid*mu*(1-mu)+3)
        start=obs.argmax(0)*4
        pos=tr[start+wid//2]
        keep=np.isfinite(order)&(peak>8)&(tr[start+wid-1]-tr[start]==wid-1)
        # Isotonic trend followed by pruning coincidental peaks.
        for _ in range(2):
            fit=IsotonicRegression(out_of_bounds='clip').fit(pos[keep],order[keep],sample_weight=peak[keep])
            pred=fit.predict(pos)
            keep=keep&(abs(pred-order)<1.6)
        lo=float(fit.predict([va[0]])[0]) if va[0]>0 else 0
        hi=float(fit.predict([va[-1]])[0]) if va[-1]<tr[-1] else (24 if f==5 else lo+1.95)
        band=np.nan_to_num(sigmoid((order-lo-.10)/.16)*sigmoid((hi-order-.10)/.16))
        # Shrink very rare items. Common herbs have a smaller relative chapter effect.
        band*=np.clip((.05/(mu+.005))**.33,.40,1.4)*np.minimum(mu/.004,1.)
        print(f,'range',round(lo,2),round(hi,2),'anchors',keep.sum(),''.join(d.herb[j][0] for j in np.argsort(-mu) if band[j]>.30 and mu[j]>.015))
        z.append(band)
    return np.array(z,dtype='f')
