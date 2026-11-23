import pickle, json, numpy as np
R='/raid2/sidhart/pansegnet/nnunet_train/preprocessed'
a=pickle.load(open(f'{R}/Task210_PancreasT1MRI/nnUNetPlansv2.1_plans_3D.pkl','rb')); b=pickle.load(open(f'{R}/Task212_PancreasT1MRI_SelfTrain/nnUNetPlansv2.1_plans_3D.pkl','rb'))
pa=a['plans_per_stage'][0]; pb=b['plans_per_stage'][0]
for k in ('patch_size','batch_size','current_spacing','pool_op_kernel_sizes','conv_kernel_sizes','num_pool_per_axis'):
    print(k, pa[k]==pb[k] if not isinstance(pa[k],np.ndarray) else bool((pa[k]==pb[k]).all()), pa[k], pb[k])
print('norm', a['normalization_schemes']==b['normalization_schemes'], 'spacing', a['original_spacings'][0][:3] if 0 else '', 'target', a['plans_per_stage'][0]['current_spacing'])
sp=pickle.load(open(f'{R}/Task210_PancreasT1MRI/splits_final.pkl','rb'))
ext=json.load(open('/raid2/sidhart/pansegnet/selftrain_external_cases.json'))
new=[dict(train=np.array(list(sp[0]['train'])+ext),val=sp[0]['val'])]
assert len(new[0]['train'])==322 and len(new[0]['val'])==63 and not set(new[0]['train'])&set(new[0]['val'])
pickle.dump(new,open(f'{R}/Task212_PancreasT1MRI_SelfTrain/splits_final.pkl','wb'))
print('splits written', len(new[0]['train']), len(new[0]['val']))
