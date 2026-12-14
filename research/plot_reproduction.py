from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]; research=root/'research'
p=pd.read_csv(root/'results/primary_reproduction_group_comparison.csv'); c=pd.read_csv(root/'results/cross_reproduction_group_comparison.csv');
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(10,4.0),layout='constrained')
for ax,df,title in zip(axs,[p,c],['Primary: 20 configuration means','Cross-layout: 60 configuration means']):
 for alg,g in df.groupby('algorithm'):
  ax.scatter(100*g.success_rate_original,100*g.success_rate_reproduction,label=alg.upper(),alpha=.78,s=36,marker='x' if alg=='qmix' else 'o')
 ax.plot([0,80],[0,80],'--',color='0.5',lw=1); ax.set(xlim=(-2,80),ylim=(-2,80),xlabel='Original success (%)',ylabel='Local rerun success (%)',title=title); ax.set_aspect('equal'); ax.grid(alpha=.15)
axs[0].legend(loc='lower right',fontsize=8,frameon=False);fig.savefig(research/'figures/reproduction_agreement.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained'); layouts=['train','heldout','challenge']; x=np.arange(3)
for ax,alg,modes in zip(axs,['dqn','qmix'],[['fixed','adaptive','adaptive_v2'],['fixed','adaptive_v2']]):
 for mode in modes:
  d=c[(c.algorithm==alg)&(c['mode']==mode)].set_index('variant').loc[layouts]; l=ax.plot(x,d.success_rate_original*100,'o--',label=mode+' original',alpha=.75)[0];ax.plot(x,d.success_rate_reproduction*100,'s-',color=l.get_color(),label=mode+' rerun',markersize=4)
 ax.set_xticks(x,['Train','Held-out','Challenge']);ax.set_ylabel('Success (%)');ax.set_title(alg.upper()+' frozen checkpoints');ax.set_ylim(0,85 if alg=='dqn' else 12);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,frameon=False,loc='best')
fig.savefig(research/'figures/reproduction_layouts.pdf');plt.close(fig)
