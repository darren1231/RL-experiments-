"""Plot observed pilot conditions and generate paired seed summaries."""
import argparse,csv,gzip,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from matplotlib.colors import TwoSlopeNorm
import numpy as np

def rows(d,name):
    with (d/f'{name}.csv').open() as f: return list(csv.DictReader(f))
def agg(rows,key):
    return np.mean([float(r[key]) for r in rows if r[key]!='']) if any(r[key]!='' for r in rows) else np.nan

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path); args=p.parse_args(); d=args.folder
    cfg=json.loads((d/'config.json').read_text())
    plots=d/'plots';plots.mkdir(exist_ok=True)
    rs=rows(d,'runs')
    cases=list(dict.fromkeys(r['case'] for r in rs)); allarms=list(dict.fromkeys(r['algorithm'] for r in rs))
    arms=[a for a in ('QL','SARSA','QD-Min','QD-Immediate','QD-Stop','QD-Expected','QD-Collision') if a in allarms]
    def group(c,a): return sorted([r for r in rs if r['case']==c and r['algorithm']==a],key=lambda r:int(r['seed']))
    rng=np.random.default_rng(1212)
    def capped(g,k): return np.array([int(r[k] or r['budget']) for r in g])
    with (d/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('case','arm','n','first_n','stable_n','exact_n','first_timeout_rate','stable_timeout_rate',
                    'first_capped_mean','first_capped_median','first_capped_sd','stable_capped_mean','stable_capped_median','stable_capped_sd',
                    'first_delta_vs_ql','first_delta_ci_low','first_delta_ci_high','stable_delta_vs_ql','stable_delta_ci_low','stable_delta_ci_high',
                    'stable_improvement_pct','before_first_bumps','before_first_distinct','before_first_falls','before_first_revisits',
                    'total_bumps','total_falls','train_total_reward','final_eval_reward','final_success','final_success_path_mean','final_fall_rate',
                    'mean_cpu_sec','mean_steps_per_cpu_sec','table_entries'))
        for c in cases:
            for a in allarms:
                g,b=group(c,a),group(c,'QL'); n=len(g)
                counts=[sum(bool(r[k]) for r in g) for k in ('first','stable','exact')]
                x,y=(capped(g,k) for k in ('first','stable'))
                delta=[]
                for raw,k in ((x,'first'),(y,'stable')):
                    if not b: delta.extend([np.nan]*3); continue
                    z=raw-capped(b,k)
                    low,hi=np.quantile(rng.choice(z,size=(5000,n)).mean(axis=1),[.025,.975])
                    delta.extend([z.mean(),low,hi])
                improve=(1-y.mean()/capped(b,'stable').mean())*100 if b else np.nan
                w.writerow([c,a,n,*counts,1-counts[0]/n,1-counts[1]/n,
                    x.mean(),np.median(x),x.std(ddof=1),y.mean(),np.median(y),y.std(ddof=1),*delta,improve,
                    *(agg(g,k) for k in ('before_first_bumps','before_first_distinct','before_first_falls','before_first_revisits',
                     'bumps','falls','reward','final_reward','final_success','final_length','final_fall_rate','cpu_seconds')),
                    np.mean([float(r['steps'])/float(r['cpu_seconds']) for r in g]),g[0]['table_entries']])
    def curves(source,items,name,max_episode=None):
        raw=rows(d,source)
        fig,axs=plt.subplots(len(items),len(cases),squeeze=False,figsize=(4*len(cases),3*len(items)))
        for axrow,(x,y,desc) in zip(axs,items):
            for ax,c in zip(axrow,cases):
                for a in arms:
                    xy={}
                    for r in raw:
                        if r['case']!=c or r['algorithm']!=a or not r[y]: continue
                        k=int(r[x])
                        if max_episode and k> max_episode: continue
                        if source=='episodes' and x=='steps': k=((k-1)//250+1)*250
                        xy.setdefault(k,[]).append(float(r[y]))
                    keys=sorted(xy)
                    ax.plot(keys,[np.mean(xy[k]) for k in keys],label=a,lw=1)
                ax.set(title=c,xlabel=x,ylabel=desc)
        h,l=axs[0][0].get_legend_handles_labels()
        fig.legend(h,l,loc='upper center',ncol=len(arms));fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(plots/(name+'.png'),dpi=115);plt.close(fig)
    curves('eval',[('steps','reward','Frozen eval reward'),('steps','success','Frozen success rate'),
                   ('steps','bump_rate','Frozen wall-collision rate'),('steps','fall_rate','Frozen any-fall rate'),
                   ('steps','distinct','Training unique states')],'checkpoints')
    curves('episodes',[('episode','length','Steps per episode')],'episode_steps',100)
    curves('episodes',[('steps','reward','Episode reward (250-step bins; pooled)')],'step_reward')
    if 'obs5-A' in cases and 'obs10-A' in cases and 'QL' in arms:
        fig,axs=plt.subplots(1,3,figsize=(13,3.7))
        for a in arms:
            for ax,k in zip(axs,('first','stable','improve')):
                y=[]
                for c in ('obs5-A','obs10-A'):
                    g=group(c,a)
                    y.append(capped(g,k).mean() if k!='improve' else (1-capped(g,'stable').mean()/capped(group(c,'QL'),'stable').mean())*100)
                ax.plot([5,10],y,label=a,marker='o')
        for ax,n in zip(axs,('Capped first-goal steps','Capped stable steps','Stable improvement vs QL (%)')):
            ax.set(title=n,xlabel='Grid side length',xticks=[5,10])
        fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=len(arms));fig.tight_layout(rect=[0,0,1,.9]);fig.savefig(plots/'size.png',dpi=140);plt.close(fig)
    sample=json.loads((d/'sample.json').read_text())
    if 'QD-Min' not in sample: return
    ex=sample['QD-Min']; h,w=ex['h'],ex['w']
    def img(data,ax,title,fn,cmap,vmin=None,vmax=None):
        tab=fn(np.array(data),axis=1).reshape(h,w)
        for wall in ex['walls']: tab.flat[wall]=np.nan
        m=ax.imshow(tab,cmap=cmap,vmin=vmin,vmax=vmax); ax.set_title(title);return m
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    q,dh=np.array(ex['final_q']),np.array(ex['final_d'])
    for data,ax,name,fn,cmap in zip((q,dh,q+dh),axs,('max Q','min D','max F'),(np.max,np.min,np.max),('viridis','magma','coolwarm')):
        fig.colorbar(img(data,ax,name,fn,cmap),ax=ax,shrink=.7)
    fig.tight_layout();fig.savefig(plots/'tables.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.8))
    for ax,label,seq in [(axs[0],'QD-Min training: first 1500 steps',ex['trail']),
                         (axs[1],'QD-Min final frozen path',ex['route']),
                         (axs[2],'QL final frozen path',sample.get('QL',ex)['route'])]:
        board=np.zeros((h,w));board.flat[ex['walls']]=1;ax.imshow(board,cmap='Greys',vmin=0,vmax=1)
        y,x=np.divmod(seq,w); ax.plot(x,y,'o-',ms=2,lw=.6,alpha=.45)
        ax.scatter(ex['start']%w,ex['start']//w,c='green');ax.scatter(ex['goal']%w,ex['goal']//w,c='orange')
        ax.set_title(label,fontsize=9)
    fig.tight_layout();fig.savefig(plots/'paths.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(4.5,4))
    low=min(np.min(frame['d']) for frame in ex['frames'])
    def frame(i):
        ax.clear(); f=ex['frames'][i]
        img(f['d'],ax,f"Danger propagation: step {f['step']}",np.min,'magma',low,0)
    ani=FuncAnimation(fig,frame,frames=len(ex['frames']),interval=850)
    ani.save(plots/'danger.gif',writer=PillowWriter(fps=1));plt.close(fig)

if __name__=='__main__': main()
