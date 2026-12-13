import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
def data(f):
 return {(r['case'],r['algorithm']):r for r in csv.DictReader(open(f))}
p=data('paper_long_summary.csv');a=data('ablate_summary.csv')
bg='#F4F7FB'; ink='#182B42'; subdued='#526479'; blue='#4B6D98'; teal='#087E75'
fig=plt.figure(figsize=(8.6,9.7),facecolor=bg,dpi=165)
def title(y,s,n=24):fig.text(.09,y,s,fontsize=n,fontproperties=bold,color=ink,va='top')
def note(y,s):fig.text(.09,y,s,fontsize=12,fontproperties=fp,color=subdued,va='top')
def style(ax):
 for x in ax.spines.values():x.set_visible(False)
 ax.set_facecolor(bg);ax.tick_params(length=0,labelcolor=subdued,labelsize=11);ax.set_axisbelow(True)
title(.962,'QD-ACE：尺寸與排除訊號',28)
note(.905,'12/12 研究階段報告｜6,750 次訓練')
title(.835,'01  論文格網：尚未重現大圖優勢',21)
note(.78,'固定 300 步回合｜每組 150 萬訓練步｜末次凍結策略的抵達率')
ax=fig.add_axes([.12,.535,.78,.197]);style(ax);ax.grid(axis='y',alpha=.22)
cs=['size20_H300','size30_H300','fig7a']
for offset,arm,col in [(-.16,'QL',blue),(.16,'AE-UCT',teal)]:
 for i,c in enumerate(cs):
  z=float(p[c,arm]['final_success_mean']);ax.bar(i+offset,z,width=.28,color=col,label=('Q-learning' if arm=='QL' else 'AE-UCT') if i==0 else None);ax.text(i+offset,z+.022,f'{z:.1%}',ha='center',color=col,fontsize=11)
ax.set_xticks([0,1,2],['20 × 20','30 × 30','40 × 40']);ax.set_ylim(0,.85);ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper right',frameon=False,ncol=2)
note(.50,'所有尺寸皆未達嚴格穩定門檻；這不是完整重現原論文預算。')
title(.441,'02  確定性 10×10：Direct 的收益已複驗',20)
note(.386,'新 30 組種子｜下圖是累積互動步數，短代表較快')
ax=fig.add_axes([.15,.151,.72,.186]);style(ax);ax.grid(axis='x',alpha=.22)
for i,(arm,col) in enumerate([('QL',blue),('Direct',teal),('Explore-only','#B77526'),('Soft','#92566C')]):
 r=a['tuned_det_10',arm];z=float(r['stable_capped_mean']);n=int(r['stable_events'])
 ax.barh(3-i,z,color=col,height=.52);ax.text(z+2900,3-i, f'{z:,.0f}  ·  {n}/30',va='center',color=col,fontsize=11)
ax.set_yticks([3,2,1,0],['Q-learning','Direct','Explore-only','Soft']);ax.set_xlim(0,221000)
ax.set_xticks([0,50000,100000,150000,200000],['0','50k','100k','150k','200k'])
note(.110,'標注為平均步數 · 達標組數；未達標按 180,000 步計。')
note(.070,'Direct 比 Q-learning 少 12.7% 訓練步；尚未證明大圖也能省。')
fig.savefig('QD-ACE-研究重點.png',facecolor=bg)
