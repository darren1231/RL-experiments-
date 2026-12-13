import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

data=json.loads(Path('raw.json').read_text())
assert len(data['rows'])==540 and all(s['n']==30 for s in data['summary'])
r={(s['kind'],s['arm']):s for s in data['summary']}
ff='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
ffb='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
fp=fm.FontProperties(fname=ff)
bold=fm.FontProperties(fname=ffb)
ink='#182B42'; muted='#526479'; bg='#F5F8FC'; grid='#DCE5EF'
colors={'QL':'#4A6D9C','Immediate':'#B87524','D-Mix':'#087E75'}
names={'QL':'Q-learning','Immediate':'立即危險','D-Mix':'含動作偏差的雙表'}
arms=list(colors)
cases=['cliff5','cliff15','continuing']
labels=['懸崖 5% 滑移','懸崖 15% 滑移','無終點持續任務']
def title(fig,y,line,size=25):
    fig.text(.10,y,line,fontproperties=bold,fontsize=size,color=ink,va='top')
def sub(fig,y,line,size=14):
    fig.text(.10,y,line,fontproperties=fp,fontsize=size,color=muted,va='top')
def axstyle(ax):
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_facecolor(bg);ax.tick_params(axis='both',length=0,labelsize=11,colors=muted)
    ax.set_axisbelow(True)
def leg(fig,y):
    handles=[Line2D([0],[0],color=colors[a],lw=5,label=names[a]) for a in arms]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.094,y),frameon=False,ncol=3,prop=fm.FontProperties(fname=ff,size=12),labelcolor=ink,handlelength=1.1,columnspacing=1.15)
def bar(ax,key,leftlabel,limits,xticks=None):
    axstyle(ax); ax.grid(axis='x',color=grid)
    for i,(c,label) in enumerate(zip(cases,labels)):
        y=(2-i)*1.32
        ax.text(0,y+.57,label,fontproperties=bold,color=ink,fontsize=14,va='center')
        for j,a in enumerate(arms):
            k=y+.26-j*.245;value=r[c,a][key]
            ax.barh(k,value,height=.17,color=colors[a],alpha=.94)
            ax.text(value+limits*.016,k,('0' if round(value)==0 else f'{value:,.0f}'),fontsize=12,va='center',color=colors[a],fontweight='bold')
    ax.set_ylim(-.54,3.41);ax.set_xlim(0,limits);ax.set_yticks([])
    if xticks:ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_xlabel(leftlabel,fontproperties=fp,color=muted,labelpad=7,fontsize=12)
fig=plt.figure(figsize=(8.2,11.15),facecolor=bg,dpi=170)
sub(fig,.971,'QD-LEARNING   /   2026.12.12   /   實驗結果',11)
title(fig,.936,'少掉崖，不等於更快學穩',28)
sub(fig,.877,'540 次訓練｜每條件 30 組配對種子｜每次 15,000 步',13)
leg(fig,.842)
title(fig,.795,'01  訓練期間的危險事件',19)
ax=fig.add_axes([.10,.505,.80,.242])
bar(ax,'events','每次訓練的平均事件數（懸崖：掉落；持續任務：故障）',1870,[0,400,800,1200,1600])
title(fig,.451,'02  有幾組曾連續五次達標？',19)
ax=fig.add_axes([.10,.159,.80,.244]);bar(ax,'stable','種子組數／30（不是成功回合數）',31,[0,5,10,15,20,25,30])
sub(fig,.099,'懸崖：含偏差雙表少掉崖，兩種滑移下仍是 0/30 穩定達標。',12)
sub(fig,.062,'此圖呈現 6 種方法中的 3 種；完整比較見原報告的 raw.json。',10)
fig.savefig('QD-12-12-結果對照.png',facecolor=bg)
plt.close(fig)

fig=plt.figure(figsize=(8.2,11.15),facecolor=bg,dpi=170)
sub(fig,.971,'QD-LEARNING   /   2026.12.12   /   學習曲線與機制',11)
title(fig,.936,'抵達曲線和右表的跳動',26)
sub(fig,.878,'虛線為 90% 抵達門檻，穩定達標還須看步數與掉崖。',13)
leg(fig,.843)
for idx,kind in enumerate(cases[:2]):
    ax=fig.add_axes([.12,.630-idx*.233,.76,.132])
    axstyle(ax);ax.grid(axis='y',color=grid)
    title(fig,.798-idx*.233,f'{idx+1:02d}  {labels[idx]}：抵達率',17)
    for a in arms:
        rs=[row['checks'] for row in data['rows'] if row['kind']==kind and row['arm']==a]
        ax.plot([z[0] for z in rs[0]],np.mean([[z[1]['success'] for z in run] for run in rs],axis=0),color=colors[a],lw=2)
    ax.axhline(.9,dashes=(4,4),color='#9BAABD',lw=1.25)
    ax.set_xticks([0,5000,10000,15000],['0','5,000','10,000','15,000'])
    ax.set_xlim(0,15000);ax.set_ylim(0,1.04);ax.set_yticks([0,.5,.9]);ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel('累積訓練步數',fontproperties=fp,color=muted,fontsize=11)
title(fig,.337,'03  同一組近乎平手的數值擾動',17)
ax=fig.add_axes([.12,.155,.76,.144]);axstyle(ax);ax.grid(axis='y',color=grid)
t=np.arange(981,1001);delta=np.where(t%2==1,1,-1)/t
hard=.9*(delta>0);soft=.9/(1+np.exp(-delta/.1))
assert data['tie']['hardMax']==.9 and data['tie']['expected']==.45
ax.plot(t,hard,'o-',ms=3,lw=1.25,color='#B87524',label='硬選下一步')
ax.plot(t,soft,'o-',ms=3,lw=2.2,color='#087E75',label='平滑選擇')
ax.set_xlim(981,1000);ax.set_ylim(-.055,1.0);ax.set_xticks([981,985,990,995,1000])
ax.set_yticks([0,.45,.9],['0','0.45','0.90'])
ax.set_xlabel('擾動序號（顯示最後 20 次）',fontproperties=fp,color=muted,fontsize=11)
ax.legend(loc='lower right',prop=fm.FontProperties(fname=ff,size=10),frameon=True,facecolor=bg,edgecolor=grid)
sub(fig,.089,'硬選目標在 0 與 0.90 間跳；平滑目標維持在約 0.45。',12)
sub(fig,.058,'這是右表更新目標的數值測試，不是平滑雙表已學得更快。',10)
fig.savefig('QD-12-12-曲線與平手.png',facecolor=bg)
