import numpy as np, pandas as pd, os, itertools
from scipy import stats
CENTRES=['NWU','AHN','MCA']; M={'nnTransUNetTrainerV2':'PanSegNet600','nnUNetTrainerV2_600ep':'nnUNet600','nnUNetTrainerV2':'nnUNet1000'}
data={n:pd.concat([pd.read_csv(f'ext_ours/{t}_{c}.csv') for c in CENTRES]).set_index('case').dice*100 for t,n in M.items()}
cases=sorted(set.intersection(*[set(s.index) for s in data.values()])); N=len(cases)
rng=np.random.default_rng(1)
tm=lambda x,p=0.1: stats.trim_mean(x,p)
d=(data['PanSegNet600'].loc[cases]-data['nnUNet600'].loc[cases]).values
print('observed PanSegNet600 - nnUNet600: mean %+.2f  10%%-trimmed mean %+.2f  median %+.2f'%(d.mean(),tm(d),np.median(d)))
e=d-tm(d); NS=300
print('10%-trimmed-mean estimand, noise = PanSegNet600-nnUNet600 differences centred on their trimmed mean; two-sided alpha .05')
for name,fn in [('percentile bootstrap of trimmed mean',None),('sign-flip permutation on trimmed mean',None)]:
    out=[]
    for delta in [0,0.5,1.0,1.5]:
        c=0
        for _ in range(NS):
            s=rng.choice(e,N,replace=True)+delta
            if name.startswith('percentile'):
                idx=rng.integers(0,N,(600,N)); b=np.apply_along_axis(tm,1,s[idx]); lo,hi=np.percentile(b,[2.5,97.5]); c+=(lo>0) or (hi<0)
            else:
                sg=rng.choice([-1.,1.],(1000,N))*s; b=np.apply_along_axis(tm,1,sg); c+=np.mean(np.abs(b)>=abs(tm(s))-1e-12)<0.05
        out.append(100*c/NS)
    print('%-42s delta 0/0.5/1.0/1.5 : %s'%(name,' / '.join('%.0f'%x for x in out)))
