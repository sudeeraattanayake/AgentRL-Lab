"""Audit bundled rerun data and regenerate paired comparison CSVs. Requires pandas and numpy."""
import json, pandas as pd, numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
dest=root/'results/reproduction'
keys=['algorithm','environment','mode','seed']; r=pd.read_csv(dest/'runs.csv'); c=pd.read_csv(dest/'cross_layout.csv'); s=pd.read_csv(dest/'summary.csv'); o=pd.read_csv(root/'results/v3/runs.csv'); oc=pd.read_csv(root/'results/v3/cross_layout.csv'); raw=json.loads((dest/'episodes.json').read_text()); cr=json.loads((dest/'cross_layout_episodes.json').read_text()); assert len(r)==len(raw)==60 and len(c)==len(cr)==180 and not r.duplicated(keys).any() and not c.duplicated(keys+['variant']).any(); assert len(list((dest/'checkpoints').glob('*.pt')))==60
for d in raw:
 cfg=d['config']; row=r.set_index(keys).loc[(cfg['algorithm'],cfg['environment'],cfg['reward_mode'],cfg['seed'])]; ev=d['evaluation']; assert len(ev)==24; assert len(d['training'])==row.train_episodes; assert row.steps==cfg['steps']==3000; assert np.isclose(row.success_rate,np.mean([e['success'] for e in ev])); assert np.isclose(row.return_mean,np.mean([e['return'] for e in ev])); assert np.isclose(row.length_mean,np.mean([e['length'] for e in ev])); assert (dest/'checkpoints'/f"{cfg['algorithm']}-{cfg['environment']}-{cfg['reward_mode']}-{cfg['seed']}.pt").exists()
for d in cr:
 row=c.set_index(keys+['variant']).loc[tuple(d[k] for k in keys+['variant'])]; ev=d['episodes']; assert len(ev)==16 and d['eval_seed']==20000+d['seed']; assert np.isclose(row.success_rate,np.mean([e['success'] for e in ev])); assert np.isclose(row.return_mean,np.mean([e['return'] for e in ev]))
for _,row in s.iterrows():
 g=r[(r.algorithm==row.algorithm)&(r.environment==row.environment)&(r['mode']==row['mode'])]; assert len(g)==row.seeds==3
 for metric, prefix in [('success_rate','success'),('return_mean','return')]:
  assert np.isclose(g[metric].mean(),row[prefix+'_mean']); assert np.isclose(g[metric].std(),row[prefix+'_sd'])
for name,a,b,k in [('primary',o,r,keys),('cross',oc,c,keys+['variant'])]:
 m=a.merge(b,on=k,suffixes=('_original','_reproduction'),validate='one_to_one'); assert len(m)==len(a)==len(b)
 for metric in ['success_rate','return_mean']:
  m[metric+'_delta']=m[metric+'_reproduction']-m[metric+'_original']; print(name,metric,'matches',np.isclose(m[metric+'_delta'],0,atol=1e-10).sum(),'/',len(m),'maxdiff',m[metric+'_delta'].abs().max())
 group=m.groupby([x for x in k if x!='seed'],sort=False)[['success_rate_original','success_rate_reproduction','success_rate_delta','return_mean_original','return_mean_reproduction','return_mean_delta']].mean().reset_index(); print('group matches',np.isclose(group.success_rate_delta,0,atol=1e-10).sum(),len(group)); print(group[group.success_rate_delta.abs()>1e-10].to_string(index=False)); print('DDQN fixed',group[(group.algorithm=='dqn')&(group['mode']=='fixed')].to_string(index=False)); m.to_csv(root/f'results/{name}_reproduction_comparison.csv',index=False); group.to_csv(root/f'results/{name}_reproduction_group_comparison.csv',index=False)
print('all raw records match CSVs')
