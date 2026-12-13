import csv,gzip,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COL={'QL':'#4b678b','AE-UCT':'#087d74','Oracle4':'#b96f25','AE-literal':'#626262',
     'Direct':'#7b53b5','Soft':'#ab571a','Hybrid':'#087c74','Assured':'#a42c56','Assured-conf':'#a42c56'}
name={'QL':'Q-learning','AE-UCT':'AE (log-UCT surrogate)','Oracle4':'4-action oracle',
      'AE-literal':'AE (literal)','Direct':'Direct','Soft':'Soft','Hybrid':'Hybrid',
      'Assured':'Assured','Assured-conf':'Assured-conf'}
def rd(file):
    return list(csv.DictReader(open(file)))
def group(rs,*ks):
    d={}
    for x in rs:d.setdefault(tuple(x[k] for k in ks),[]).append(x)
    return d
def vals(g,k):
    return np.array([float(x[k]) for x in g])
def caps(g,k):
    x=vals(g,k);return np.where(x>0,x,vals(g,'cap'))
def paired(r,base,k,rng):
    if k in ['first','stable']:d=caps(r,k)-caps(base,k)
    elif k=='collision_rate':d=vals(r,'collisions')/np.maximum(1,vals(r,'spent'))-vals(base,'collisions')/np.maximum(1,vals(base,'spent'))
    else:d=vals(r,k)-vals(base,k)
    bs=rng.choice(d,(4000,len(d)),replace=True).mean(axis=1)
    return [d.mean(),*np.quantile(bs,[.025,.975])]
def agg(mode):
    r=rd(mode+'_runs.csv');g=group(r,'case','algorithm');rng=np.random.default_rng(261212)
    out=[]
    for (c,a),raw in g.items():
        raw=sorted(raw,key=lambda x:x['seed']);b=sorted(g[c,'QL'],key=lambda x:x['seed'])
        assert len(raw)==len(b)==30
        assert all(tuple(x[k] for k in ('seed','oracle','L'))==tuple(y[k] for k in ('seed','oracle','L')) for x,y in zip(raw,b))
        s={k:raw[0][k] for k in ('case','algorithm','size','actions','rho','density','good','bad','cap','horizon','category_signal','signal_noise')}
        for k in ('L','oracle','spent','reward','collisions','final_return','final_success','final_gap','conflict','false_delete','all_opt_removed','durable','wall_seconds'):
            s[k+'_mean']=vals(raw,k).mean()
        s['collision_per_1000']=1000*np.mean(vals(raw,'collisions')/np.maximum(1,vals(raw,'spent')))
        s['early_infeasible_n']=sum(vals(raw,'spent')<vals(raw,'cap'))
        s['n']=len(raw)
        for k in ('first','stable'):
            s[k+'_events']=sum(vals(raw,k)>0);s[k+'_capped_mean']=caps(raw,k).mean()
            s[k+'_capped_median']=np.median(caps(raw,k));s[k+'_capped_sd']=np.std(caps(raw,k),ddof=1)
            s[k+'_improvement_pct']=100*(1-caps(raw,k).mean()/caps(b,k).mean())
        for k in ('first','stable','final_return','final_success','collision_rate'):
            for label,val in zip(('delta','ci_low','ci_high'),paired(raw,b,k,rng)):s[k+'_'+label]=val
        out.append(s)
    with open(mode+'_summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    return {(s['case'],s['algorithm']):s for s in out}
def plot_paper(p):
    r=rd(p+'_eval.csv');g=group(r,'case','algorithm')
    cases=(['fig6c','fig6a','fig6b','fig7a','fig7b_noise20','fig7c'] if p=='paper' else ['size20_H300','size30_H300','fig7a','signal_collision'])
    fig,axes=plt.subplots(2,(len(cases)+1)//2,figsize=(13,7),sharey=True)
    for ax,c in zip(axes.flat,cases):
        for a in name:
            if (c,a) not in g:continue
            g2=group(g[c,a],'step');x=np.array(sorted(int(k[0]) for k in g2))
            ys=np.array([vals(g2[str(k),],'eval_return') for k in x]);m=ys.mean(axis=1)
            se=1.96*ys.std(axis=1,ddof=1)/np.sqrt(ys.shape[1])
            ax.plot(x/1000,m,label=name[a],color=COL[a],lw=1.8)
            ax.fill_between(x/1000,m-se,m+se,color=COL[a],alpha=.11)
        ax.set(title=c,xlabel='Real training steps (thousands)',ylabel='Frozen discounted return')
        ax.grid(alpha=.24)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(p+'_frozen_curves.png',dpi=135);plt.close(fig)
def plot_episode(mode,cases):
    cache={}
    for x in csv.DictReader(open(mode+'_episodes.csv')):
        if x['case'] not in cases:continue
        cache.setdefault((x['case'],x['algorithm'],x['seed']),[]).append(float(x['success'])-float(x['length']))
    fig,axes=plt.subplots(1,len(cases),figsize=(14,4.4))
    for ax,c in zip(axes,cases):
        for a in name:
            runs=[v for (k,m,_),v in cache.items() if k==c and m==a]
            if not runs:continue
            L=min(map(len,runs))
            if L<200:continue
            q=np.array([np.convolve(v[:L],np.ones(200)/200,'valid') for v in runs])
            n=np.arange(200,L+1);ax.plot(n,q.mean(axis=0),color=COL[a],label=name[a])
        ax.set(title=c,xlabel='Episode number (common observed span)',ylabel='Episode reward; MA 200')
        ax.grid(alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4)
    fig.tight_layout(rect=[0,0,1,.88]);fig.savefig(mode+'_episode_curves.png',dpi=130);plt.close(fig)
def plot_control(d):
    panels=[('size',['size10','size20','anchor','size40','size50'],'Map width, 16 actions'),
        ('actions',['actions4','actions8','anchor','actions40'],'Action count, one valid group'),
        ('actions',['rho0_A4','rho0_A8','rho0_A16','rho0_A40'],'Action count, no class mismatch'),
        ('density',['density0','density10','anchor','density30','density40'],'Obstacle density (%)'),
        ('good',['rel30','rel50','anchor','rel90','rel100'],'Intended-command reliability (%)'),
        ('L_mean',['shortL','anchor','longL'],'Shortest path length (same maps)')]
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,(xaxis,cs,lab) in zip(axes.flat,panels):
        for a in ('QL','Direct','Soft','Hybrid','AE-UCT','Assured-conf','Assured'):
            v=[d[c,a] if (c,a) in d else d[c,'Assured'] if a=='Assured-conf' else None for c in cs]
            pairs=sorted((float(y[xaxis])*(100 if xaxis in ('density','good') else 1),100*y['stable_events']/y['n']) for y in v if y)
            if pairs:
                X,Y=zip(*pairs);ax.plot(X,Y,color=COL[a],marker='o',lw=1.6,label=name[a])
        ax.set(xlabel=lab,ylabel='Stable runs (%)',ylim=(-3,103));ax.grid(alpha=.22)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=6)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig('control_stable.png',dpi=145);plt.close(fig)
    cs=('size10','size20','anchor','size40','size50','size10_det','size20_det','rel100','size40_det','size50_det')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for j,ax in enumerate(axes.flat):
        k=('first_capped_mean','stable_capped_mean','conflict_mean','false_delete_mean')[j]
        for a in ('QL','Direct','Soft','Hybrid','AE-UCT','Assured-conf'):
            for h in [0,1]:
                rr=[d[c,a] if (c,a) in d else d[c,'Assured'] for c in cs[h*5:(h+1)*5]]
                ax.plot([int(z['size']) for z in rr],[z[k] for z in rr],color=COL[a],marker='o',
                        label=name[a] if h==0 else None,ls='-' if h==0 else ':')
        ax.set(xlabel='Map width (solid = stochastic; dotted = deterministic)',
            ylabel=('First goal: capped steps','Stable: capped steps','Q–D action conflict','Optimal commands excluded')[j]);ax.grid(alpha=.22)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=6)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig('control_size_conflict.png',dpi=145);plt.close(fig)
def model(d):
    ys=[];xs=[];ids=[]
    for (c,a),x in d.items():
        if a!='Hybrid':continue
        ids.append(c);ys.append(x['stable_improvement_pct'])
        p=float(x['good']);rho=float(x['rho']);L=x['L_mean']
        xs.append([1,rho,1-p,np.log(L),rho*(1-p)])
    X=np.array(xs);y=np.array(ys)
    # Leave a full map-width family out; repeated size-based conditions are not split into train/test.
    n=np.array([int(d[c,'Hybrid']['size']) for c in ids])
    pred=np.zeros(len(y));base=np.zeros(len(y))
    for w in set(n):
        train=n!=w;test=~train
        beta=np.linalg.solve(X[train].T@X[train]+np.diag([1e-12,1.,1.,1.,1.]),X[train].T@y[train])
        pred[test]=X[test]@beta;base[test]=y[train].mean()
    with open('predictive_pilot.csv','w') as f:
        ww=csv.writer(f);ww.writerow(['case','width','observed_capped_improvement_pct','heldout_prediction','heldout_mean_only'])
        ww.writerows(zip(ids,n,y,pred,base))
    j={'mae_model_pct_points':float(np.mean(abs(y-pred))),'mae_mean_pct_points':float(np.mean(abs(y-base))),
       'zero_stable_both_cases':int(sum(d[c,'Hybrid']['stable_events']==d[c,'QL']['stable_events']==0 for c in ids)),
       'conditions':len(ids),'warning':'Capped metric and exploratory settings; not an independently validated full model.'}
    Path('predictive_pilot.json').write_text(json.dumps(j,indent=2));print(j)
for mode in sys.argv[1:]:
    r=agg(mode)
    if mode.startswith('paper'):
        plot_paper(mode);plot_episode(mode,['fig6c','fig6a','fig7a'] if mode=='paper' else ['size20_H300','size30_H300','fig7a'])
    if mode=='control':plot_control(r);model(r)
