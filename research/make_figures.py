"""Regenerate manuscript tables and vector figures from the recorded experiments."""
from pathlib import Path
import csv,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from agentrl.envs import make_env
from agentrl.networks import Net
from agentrl.environment import ACTION_NAMES
OUT=ROOT/'research'/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
rows=list(csv.DictReader((ROOT/'results/v3/runs.csv').open())); sums=list(csv.DictReader((ROOT/'results/v3/summary.csv').open())); algs=['ppo','dqn','vdn','qmix','mappo']; labels=['PPO','Double DQN','VDN','QMIX','MAPPO']; modes=['none','fixed','adaptive','adaptive_v2']; mlabels=['None','Fixed','Adaptive V1','Adaptive V2']; colors=['#8292a6','#087f8c','#9c68a5','#365da6']
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close(fig)
# 1 Architecture, original schematic.
fig,ax=plt.subplots(figsize=(8,3.8)); ax.set(xlim=(0,12),ylim=(0,6)); ax.axis('off')
def box(x,y,w,h,t,fc='#e9f1f5'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1',fc=fc,ec='#47677e',lw=1)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
def arrow(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color='#435c72',lw=1.1))
box(.3,4.0,2.4,1.1,'Environment\nGrid / Rescue');box(3.2,4.0,2.5,1.1,'Shared MLP\n32 → 24 → actions');box(6.3,4.0,2.4,1.1,'Action\nselection');box(9.3,4.0,2.4,1.1,'Transition\n+ base reward');box(8.7,1.8,3,1.1,'Episode-frozen\npotential shaping','#e6efe8');box(5.2,1.8,2.8,1.1,'PPO / DDQN / VDN\nQMIX / MAPPO','#e6efe8');box(.3,1.8,4.1,1.1,'Telemetry: weights, activations,\ngradient norms, return','#f2eaf5');box(.3,.2,4.1,.8,'FastAPI → WebSocket → 2D/3D UI','#f2eaf5');
for a,b in [((2.7,4.55),(3.2,4.55)),((5.7,4.55),(6.3,4.55)),((8.7,4.55),(9.3,4.55)),((10.5,4),(10.2,2.9)),((8.7,2.35),(8,2.35)),((6.3,2.9),(4.5,4)),((5.2,2.35),(4.4,2.35)),((2.4,1.8),(2.4,1.0))]: arrow(a,b)
ax.text(6,5.75,'Training and observability pipeline',ha='center',weight='bold',fontsize=12); ax.text(6.8,.65,'Telemetry is read-only; it does not select actions.',ha='left',fontsize=8,color='#4c5d70');save(fig,'architecture')
# 2 grouped success and seed points
fig,ax=plt.subplots(figsize=(8,3.8)); x=np.arange(len(algs)); width=.19
for i,mode in enumerate(modes):
    off=(i-1.5)*width; means=[]; sds=[]
    for alg in algs:
        d=next(r for r in sums if r['algorithm']==alg and r['mode']==mode); means.append(float(d['success_mean'])*100); sds.append(float(d['success_sd'])*100)
    ax.bar(x+off,means,width*.88,color=colors[i],label=mlabels[i],alpha=.85)
    for j,alg in enumerate(algs):
        vals=[float(r['success_rate'])*100 for r in rows if r['algorithm']==alg and r['mode']==mode]; ax.scatter(x[j]+off+np.linspace(-.025,.025,len(vals)),vals,s=11,c='#17283c',zorder=4)
ax.set_xticks(x,labels);ax.set_ylabel('Success rate (%)');ax.set_ylim(0,100);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=4,frameon=False,fontsize=9);ax.grid(axis='y',alpha=.18);ax.axvline(1.5,color='#a3afba',ls='--',lw=.8);save(fig,'success')
# 3 return differences, paired seeds
fig,ax=plt.subplots(figsize=(8,3.7));
for i,mode in enumerate(modes[1:]):
    for j,alg in enumerate(algs):
        a={r['seed']:float(r['return_mean']) for r in rows if r['algorithm']==alg and r['mode']==mode}; b={r['seed']:float(r['return_mean']) for r in rows if r['algorithm']==alg and r['mode']=='none'}; d=np.array([a[k]-b[k] for k in sorted(a)]); y=j+(i-1)*.21
        ax.scatter(d,np.full(len(d),y),c=colors[i+1],alpha=.65,s=22);ax.plot(d.mean(),y,'D',color=colors[i+1],ms=6,label=mlabels[i+1] if j==0 else None)
ax.axvline(0,color='#444',lw=.8);ax.set_yticks(range(5),labels);ax.invert_yaxis();ax.set_xlabel('Paired difference in mean unshaped return vs. no shaping');ax.grid(axis='x',alpha=.18);ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01));save(fig,'paired')
# 4 neural activations, from saved real checkpoint
ck=torch.load(ROOT/'results/v3/checkpoints/dqn-grid-fixed-11.pt',map_location='cpu',weights_only=True); e=make_env('grid',10011,'heldout'); obs=e.reset(); net=Net(obs.shape[-1],e.n_actions,'dqn'); net.load_state_dict(ck['model_state_dict']); n=net.inspect(torch.from_numpy(obs));
fig,ax=plt.subplots(figsize=(8,4)); ax.axis('off'); positions=[]
for l,arr in enumerate(n['activations']): positions.append([(l,(i-(len(arr)-1)/2)/max(1,len(arr)-1)*2.8) for i in range(len(arr))])
for l,mat in enumerate(n['weights']):
    for j,r in enumerate(mat):
        for i,v in enumerate(r):
            if abs(v)<.17:continue
            a,b=positions[l][i],positions[l+1][j];ax.plot([a[0],b[0]],[a[1],b[1]],color='#007b9a' if v>=0 else '#8855a2',alpha=min(.6,abs(v)*.65),lw=.35+abs(v)*1.1,zorder=1)
for l,ps in enumerate(positions):
    xx,yy=zip(*ps);v=np.array(n['activations'][l]); ax.scatter(xx,yy,s=27+np.minimum(45,np.abs(v)*30),c=v,cmap='coolwarm',vmin=-1,vmax=1,edgecolors='#334155',linewidths=.35,zorder=3)
    ax.text(l,-1.72,['Input (11)','Hidden (32)','Hidden (24)','Q values (4)'][l],ha='center',fontsize=9)
for i,p in enumerate(positions[-1]):ax.text(p[0]+.13,p[1],f'{ACTION_NAMES[i]} {n["activations"][-1][i]:.2f}',va='center',fontsize=9)
ax.set(xlim=(-.28,3.85),ylim=(-1.95,1.75));ax.set_title('Recorded weights and activations: DDQN / fixed / seed 11',fontsize=11);save(fig,'neural_snapshot');e.close()
# 5 actual adaptive coefficients over training episodes
hist=json.loads((ROOT/'results/v3/episodes.json').read_text()); fig,ax=plt.subplots(figsize=(8,3.2))
for mode,col in [('adaptive',colors[2]),('adaptive_v2',colors[3])]:
    for seed in (11,22,33):
        h=next(z['training'] for z in hist if z['config']['algorithm']=='dqn' and z['config']['reward_mode']==mode and z['config']['seed']==seed);ax.step([0]+[z['step'] for z in h[:-1]]+[h[-1]['step']],[z['alpha'] for z in h]+[h[-1]['alpha']],where='post',color=col,alpha=.72,label=mode if seed==11 else None)
ax.set(xlabel='Environment steps',ylabel='Episode shaping coefficient',ylim=(0,1.05),xlim=(0,3000));ax.legend(frameon=False);ax.grid(alpha=.2);save(fig,'alpha')
# Table for LaTeX
with (ROOT/'research'/'results_table.tex').open('w') as f:
    for alg,lab in zip(algs,labels):
        for mode,ml in zip(modes,mlabels):
            d=next(r for r in sums if r['algorithm']==alg and r['mode']==mode);f.write(f'{lab} & {ml} & ${float(d["return_mean"]):.3f} \\pm {float(d["return_sd"]):.3f}$ & ${100*float(d["success_mean"]):.1f} \\pm {100*float(d["success_sd"]):.1f}$ \\\\\n')
        f.write('\\addlinespace\n')
# Cross-layout table and chart (optional post-hoc)
cross=ROOT/'results/v3/cross_layout.csv'
if cross.exists():
    cr=list(csv.DictReader(cross.open())); variants=['train','heldout','challenge']; fig,axs=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
    for ax,alg in zip(axs,['dqn','vdn']):
        for i,m in enumerate(modes):
            vals=[100*np.mean([float(r['success_rate']) for r in cr if r['algorithm']==alg and r['mode']==m and r['variant']==v]) for v in variants]; ax.plot(range(3),vals,marker='o',label=mlabels[i],color=colors[i]);
        ax.set_xticks(range(3),['Train layout','Held-out','Challenge'],rotation=15);ax.set_title('Double DQN' if alg=='dqn' else 'VDN');ax.grid(alpha=.2);ax.set_ylim(0,100)
    axs[0].set_ylabel('Success (%)');axs[1].legend(frameon=False,fontsize=8);save(fig,'cross_layout')
    with (ROOT/'research'/'cross_table.tex').open('w') as f:
        for alg,lab in zip(algs,labels):
            for m,ml in zip(modes,mlabels):
                vals=[100*np.mean([float(r['success_rate']) for r in cr if r['algorithm']==alg and r['mode']==m and r['variant']==v]) for v in variants]; f.write(f'{lab} & {ml} & '+ ' & '.join(f'{v:.1f}' for v in vals)+' \\\\\n')
            f.write('\\addlinespace\n')

# Update the embedded tables in the editable manuscript.
paper=ROOT/"research/paper.tex"
if paper.exists():
    import re
    txt=paper.read_text()
    for tag in ("results", "cross"):
        table=ROOT/"research"/(tag+"_table.tex")
        if table.exists():
            replacement="% BEGIN "+tag+" TABLE\n"+table.read_text().rstrip().removesuffix("\\addlinespace")+"\n% END "+tag+" TABLE"
            txt=re.sub(r"% BEGIN "+tag+r" TABLE.*?% END "+tag+r" TABLE",lambda _:replacement,txt,flags=re.S)
    paper.write_text(txt)
