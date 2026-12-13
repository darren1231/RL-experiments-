from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
zh=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
d=pd.read_csv('extend_runs.csv'); e=pd.read_csv('extend_eval.csv'); old=pd.read_csv('cross_eval.csv')
key=['size','seed','algorithm','step']; alg=['QL','Category','Collision']
before=old[(old['size']==30)&old['algorithm'].isin(alg)].sort_values(key).reset_index(drop=True)
prefix=e[e.step<=1_500_000].sort_values(key).reset_index(drop=True)
pd.testing.assert_frame_equal(prefix,before,check_exact=True)
assert len(d)==90 and len(e)==7200 and not e.duplicated(key).any()
# Same prior clean-label seed's mean visits per seen pair on 20x20 at 1.5M.
target=(1_500_000/old[(old['size']==20)&(old.algorithm=='Category')&(old.step==1_500_000)].set_index('seed').visited_pairs).rename('target')
e['observations_per_pair']=e.step/e.visited_pairs
cat=e[e.algorithm=='Category'].join(target,on='seed')
match=cat[cat.observations_per_pair>=cat.target].groupby('seed').step.min()
assert len(match)==30
em=e.join(match.rename('match_step'),on='seed')
samples=[('1.5M',e[e.step==1_500_000]),('evidence-matched',em[em.step==em.match_step]),('4M',e[e.step==4_000_000])]
r=np.random.default_rng(12121309); B=r.integers(0,30,(20000,30))
def ci(x):
 x=np.asarray(x); lo,hi=np.quantile(x[B].mean(axis=1),[.025,.975]);return x.mean(),lo,hi
rows=[]; effects=[]
for phase,b in samples:
 assert len(b)==90
 base=b[b.algorithm=='QL'].set_index('seed').sort_index()
 for arm in alg:
  z=b[b.algorithm==arm].set_index('seed').sort_index()
  rows.append(dict(phase=phase,algorithm=arm,mean_steps=z.step.mean(),median_steps=z.step.median(),min_steps=z.step.min(),max_steps=z.step.max(),success=z.success.mean(),raw_success=z.raw_success.mean(),expected_return=z['return'].mean(),raw_return=z.raw_return.mean(),eligible=z.qual.sum(),raw_eligible=z.raw_qual.sum(),incompatible_masked=z.bad_delete.mean(),optimal_masked=z.optimal_delete.mean(),q_conflict=z.conflict.mean(),observations_per_seen_pair=z.observations_per_pair.mean(),compatible_observation_fraction=(z.valid_observations/z.step).mean()))
  for m in ['success','raw_success','return','raw_return']:
   effects.append((phase,arm,m,*ci(z[m]-base[m])))
  if arm!='QL':
   effects.append((phase,arm,'mask_minus_raw',*ci(z.success-z.raw_success)))
   ref=samples[0][1].pivot(index='seed',columns='algorithm',values='success')
   effects.append((phase,arm,'change_of_success_advantage',*ci((z.success-base.success)-(ref[arm]-ref['QL']))))
tab=pd.DataFrame(rows); pairs=pd.DataFrame(effects,columns=['phase','algorithm','metric','delta','ci_low','ci_high'])
tab.to_csv('extend_summary.csv',index=False);pairs.to_csv('extend_paired_ci.csv',index=False)
pd.DataFrame({'target_20_observations_per_pair':target,'matched_30_training_steps':match}).to_csv('extend_matched_steps.csv')
print('Prefix parity:',len(prefix))
print(tab.round(4).to_string(index=False));print(pairs[(pairs.algorithm=='Category')&pairs.metric.isin(['success','raw_success','change_of_success_advantage'])].round(5).to_string(index=False))
print(d.groupby('algorithm').agg(stable=('stable',lambda x:sum(x>0)), stable_raw=('stable_raw',lambda x:sum(x>0)),first=('first','mean'),collisions=('collisions','mean'),oracle=('oracle','mean'),time=('train_seconds','mean')).to_string())
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
color=['#475569','#008D7F','#C05621']
for a,c in zip(alg,color):
 b=e[e.algorithm==a].groupby('step')
 x=b.size().index/1e6
 axs[0,0].plot(x,100*b.success.mean(),label=a,color=c)
 axs[0,0].plot(x,100*b.raw_success.mean(),color=c,ls='--')
 axs[0,1].plot(x,100*b.bad_delete.mean(),label=a,color=c)
 axs[1,0].plot(x,b['return'].mean(),label=a,color=c)
 axs[1,0].plot(x,b.raw_return.mean(),ls='--',color=c)
 axs[1,1].plot(x,b.observations_per_pair.mean(),label=a,color=c)
for ax, title in zip(axs.flat,['精算抵達率｜實線有罩，虛線撤罩','不匹配動作的排除比例（%）','精算期望回報｜越高越好','每個已試過的動作鍵平均樣本']):
 ax.set_title(title,fontproperties=zh);ax.set_xlabel('訓練互動步數（百萬）',fontproperties=zh);ax.grid(alpha=.2)
 ax.axvline(1.5,color='#9CA3AF',ls=':')
axs[0,0].legend()
axs[1,0].axhline(d.oracle.mean(),ls=':',color='#0089A7')
axs[1,1].axhline(target.mean(),ls=':',color='#0089A7')
fig.suptitle('30 × 30：延長預算後，排除與策略學習是否一起改善？',fontproperties=zh,fontsize=16)
fig.savefig('QD-ACE-30x30-evidence.png',dpi=145)
