import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
zh=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
d=pd.read_csv('cross_runs.csv'); e=pd.read_csv('cross_eval.csv')
alg=['QL','Category','Collision','Category-flip20']
assert len(d)==240 and d.groupby(['size','algorithm']).size().eq(30).all()
assert not d.duplicated(['size','seed','algorithm']).any()
assert d.groupby(['size','seed']).oracle.nunique().eq(1).all()
assert d.groupby(['size','seed']).L.nunique().eq(1).all()
assert (d.valid_observations+d.invalid_observations==d.cap).all()
assert ((e.success>=0)&(e.success<=1+1e-10)).all()
assert len(e)==7200
r=np.random.default_rng(121213)
B=r.integers(0,30,(20000,30))
def effect(x):
 x=np.asarray(x); q=np.quantile(x[B].mean(axis=1),[.025,.975])
 return x.mean(),*q
s=[]; p=[]; effects={}
for n,block in d.groupby('size'):
 base=block[block.algorithm=='QL'].set_index('seed').sort_index()
 for a in alg:
  z=block[block.algorithm==a].set_index('seed').reindex(base.index)
  t=z['first'].where(z['first']>0,z.cap)
  s.append(dict(size=n,algorithm=a,first_found=(z['first']>0).sum(),first_capped=t.mean(),stable=(z.stable>0).sum(),stable_raw=(z.stable_raw>0).sum(),median_L=z.L.median(),success=z.success.mean(),expected_return=z['return'].mean(),raw_success=z.raw_success.mean(),raw_return=z.raw_return.mean(),reward=z.reward.mean(),collisions=z.collisions.mean(),invalid_masked=z.bad_delete.mean(),valid_masked=z.valid_delete.mean(),optimal_masked=z.optimal_delete.mean(),conflict=z.conflict.mean(),observed_valid_fraction=(z.valid_observations/z.cap).mean(),avg_observations_per_visited_pair=(z.cap/z.visited_pairs).mean(),avg_train_seconds=z.train_seconds.mean()))
  for m in ['success','return','raw_success','collisions','first_capped']:
   dif=(t-base['first'].where(base['first']>0,base.cap) if m=='first_capped' else z[m]-base[m])
   effects[n,a,m]=dif
   p.append((n,a,m,*effect(dif)))
  for m in ['success','return']:
   p.append((n,a,'mask_minus_raw_'+m,*effect(z[m]-z['raw_'+m])))
for a in alg[1:]:
 for m in ['success','return','first_capped','collisions','raw_success']:
  p.append(('30-20',a,m,*effect(effects[30,a,m]-effects[20,a,m])))
for n in [20,30]:
 for a in ['Collision','Category-flip20']:
  for m in ['success','return']:
   p.append((n,a+' minus Category',m,*effect(effects[n,a,m]-effects[n,'Category',m])))
s=pd.DataFrame(s);p=pd.DataFrame(p,columns=['size','contrast','metric','delta','ci_low','ci_high'])
s.to_csv('cross_summary.csv',index=False); p.to_csv('cross_paired_ci.csv',index=False)
print(s[['size','algorithm','first_found','first_capped','stable','stable_raw','success','raw_success','invalid_masked','optimal_masked','observed_valid_fraction','collisions']].round(4).to_string(index=False)); print(p[(p.metric=='success')].round(4).to_string(index=False))
fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
colors=['#516075','#007D79','#C05621','#7449A9']
for j,n in enumerate([20,30]):
 for i,a in enumerate(alg):
  df=e[(e['size']==n)&(e.algorithm==a)].pivot(index='step',columns='seed',values='success').sort_index()
  X=df.index.to_numpy()/1e6; Y=df.to_numpy()
  ci=np.quantile(Y[:,B[:2000]].mean(axis=2),[.025,.975],axis=1)
  axs[0,j].plot(X,Y.mean(axis=1)*100,color=colors[i],label=a,lw=2)
  axs[0,j].fill_between(X,ci[0]*100,ci[1]*100,color=colors[i],alpha=.10)
  z=s[(s['size']==n)&(s.algorithm==a)].iloc[0]
  axs[1,j].bar(i-.18,z.success*100,.32,color=colors[i])
  axs[1,j].bar(i+.18,z.raw_success*100,.32,facecolor='white',edgecolor=colors[i],hatch='//')
 axs[0,j].set(title=f'{n} × {n}',ylim=(0,100)); axs[0,j].set_xlabel('訓練互動步數（百萬）',fontproperties=zh);axs[0,j].set_ylabel('凍結策略抵達率（%）',fontproperties=zh)
 axs[1,j].set(xticks=range(4),xticklabels=alg,ylim=(0,100));axs[1,j].set_ylabel('150 萬步時抵達率（%）',fontproperties=zh)
 for ax in axs[:,j]: ax.grid(axis='y',alpha=.24);ax.set_axisbelow(True)
axs[0,0].legend(loc='upper left',fontsize=9,ncol=2)
fig.suptitle('排除訊號對照：實色保留遮罩，斜線撤掉遮罩｜每組 30 個種子',fontproperties=zh,fontsize=16)
fig.savefig('QD-ACE-signal-crossover.png',dpi=150)
