import os, sys, tempfile
sys.path.insert(0,'/raid2/sidhart/pansegnet/tests')
import numpy as np, torch
import test_partial_loss as T, test_sampling as S
from nnunet.training.loss_functions.partial_label_loss import PartialLabelDCandCE as P, restrict_class_locations
orig=P.terms
print('--- MUTATION: naive loss that ignores validity (treats invalid organs as background); real baseline setting batch_dice=False')
def naive(self,x,y,validity=None): return orig(self,x,y,torch.ones(x.shape[0],x.shape[1],dtype=torch.bool))
P.terms=naive
for n in ['test_invalid_organ_probability_mass_is_free','test_invalid_organ_gets_no_suppression_gradient','test_dice_excludes_class_invalid_everywhere','test_binary_equivalence_when_all_organs_invalid']:
    try: getattr(T,n)(); print('NOT CAUGHT',n)
    except Exception as e: print('caught',n)
P.terms=orig
print('--- numbers')
inv={0:[3]}; x,y=T.make(1,invalid_labels_to_zero=inv); v=T.validity(inv); L=P()
base=float(T.baseline(False)(x,y)); part=float(L.terms(x,y,v)['total'])
x2=x.detach().clone(); m=torch.logsumexp(torch.stack([x2[0,0],x2[0,3]]),0); f=torch.rand_like(m)*.9+.05; x2[0,0],x2[0,3]=m+torch.log(f),m+torch.log(1-f)
print('mass-transfer test: partial loss %.6f -> %.6f (|diff| %.1e); standard loss %.4f -> %.4f'%(part,float(L.terms(x2,y,v)['total']),abs(part-float(L.terms(x2,y,v)['total'])),base,float(T.baseline(False)(x2,y))))
xa,ya=T.make(0); print('all-valid: nnU-Net loss %.7f ours %.7f'%(float(T.baseline(False)(xa,ya)),float(L.terms(xa,ya,torch.ones(2,5,dtype=torch.bool))['total'])))
for restrict in (False,True):
    with tempfile.TemporaryDirectory() as d:
        ds=S.build(d)
        if restrict: restrict_class_locations(ds,keep=(1,))
        np.random.seed(0); print('forced-foreground patches containing pancreas, restrict=%s: %.3f'%(restrict,S.pancreas_fraction(S.loader(ds),n=400)))
