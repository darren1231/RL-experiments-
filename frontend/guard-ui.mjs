import {boards,createLab,defaults} from './guard-engine.mjs';
const $=id=>document.getElementById('guard-'+id);
const names=['左','右','上','下'], arrows=['←','→','↑','↓'];
let scenario, lab, selected, view='risk', tiles=[], config={...defaults};
const fmt=v=>v.toFixed(2), pct=v=>Math.round(v*100)+'%';
const word={greedy:'依任務 Q 選擇',explore:'基礎探索',guard:'脫困',crash:'撞牆',win:'到終點',timeout:'達回合步數上限',move:'移動'};
function pos(i){return `第 ${Math.floor(i/scenario.w)+1} 列第 ${i%scenario.w+1} 欄`}
function reset(){
  scenario=boards[$('board').value];lab=createLab(scenario,$('mode').value,1947,config);selected=scenario.start;
  const grid=$('grid');grid.replaceChildren();grid.style.setProperty('--cols',scenario.w);
  tiles=Array.from({length:scenario.w*scenario.h},(_,i)=>{
    const b=document.createElement('button');b.type='button';b.className='guard-tile';
    const top=document.createElement('span');top.className='gt-top';
    const center=document.createElement('span');center.className='gt-center';
    const values=names.map((_,j)=>{const n=document.createElement('span');n.className='gt-v gt-v'+j;return n});
    b.append(top,center,...values);grid.append(b);
    b.addEventListener('click',()=>{selected=i;render()});
    return {b,top,center,values};
  });
  $('notice').textContent=''; setView($('mode').value==='q'?'q':'risk');
}
function setView(v){
  view=v;
  for(const b of $('views').querySelectorAll('button')){
    b.disabled=$('mode').value==='q'&&b.dataset.gView==='risk';
    b.setAttribute('aria-pressed',String(b.dataset.gView===view));
  }
  render();
}
function render(){
  const riskMode=view==='risk',$grid=$('grid');
  $grid.dataset.view=view;
  $('guide').textContent=riskMode?`四個方向顯示 ${config.horizon} 步內的風險（0–100%）。− 是尚未試過，不是零風險。`:'四個方向顯示使用原始獎懲更新的任務 Q。− 代表尚未試過。';
  for(const [i,{b,top,center,values}] of tiles.entries()){
    const k=4*i,wall=lab.walls.has(i),goal=i===scenario.goal,current=i===lab.state;
    b.classList.toggle('hazard',wall); b.classList.toggle('g-agent',current);
    b.classList.toggle('g-picked',i===selected); b.classList.toggle('g-escaped',i===lab.lastGuard?.from);
    b.disabled=wall||goal;
    b.setAttribute('aria-label',pos(i)+(wall?'，懸崖':goal?'，終點':current?'，代理人':''));
    const r=Math.max(...Array.from(lab.risk[config.horizon].subarray(k,k+4)));
    b.style.setProperty('--heat',riskMode?Math.round(68*r)+'%':'0%');
    top.textContent=wall?'':goal?'':i===scenario.start?'S':'';
    center.textContent=wall?'✕':goal?'G':current?'●':'';
    for(const [a,span] of values.entries()){
       span.textContent=wall||goal?'':!lab.n[k+a]?'−':riskMode?String(Math.round(lab.risk[config.horizon][k+a]*100)):fmt(lab.q[k+a]);
    }
  }
  const stats=lab.stats,qMode=$('mode').value==='q';
  $('stats').innerHTML=[['步數',stats.steps],['累積 reward',stats.reward],['到達',stats.win],['撞牆',stats.crash],['折返',stats.reversal],['脫困',stats.guard],['目前未到新格',lab.stall]].map(([k,v])=>`<div><span>${k}</span><b>${v}</b></div>`).join('');
  $('views').querySelector('[data-g-view=risk]').textContent=`${config.horizon} 步風險 C${config.horizon}`;
  $('find').disabled=$('mode').value!=='guard';
  const event=lab.last, found=lab.lastGuard;
  $('event').textContent=event?`第 ${event.step} 步：${word[event.type]}，${names[event.a]}${event.a!==event.actual?'（實際'+names[event.actual]+'）':''} → ${word[event.outcome]}。${found?` 最近脫困：第 ${found.step} 步，${pos(found.from)}，${names[found.nominal]} → ${names[found.a]}。`:''}`:'尚未開始訓練。';
  $('cell-title').textContent=`${pos(selected)}：各方向數值`;
  const k=4*selected;
  $('cell').innerHTML=names.map((name,a)=>{
    const i=k+a,obs=lab.n[i];
    const show=v=>obs&&!qMode?pct(v):'−';
    return `<div><strong>${arrows[a]} ${name}</strong><span>Q ${obs?fmt(lab.q[i]):'−'}</span><span>C₁ ${show(lab.risk[1][i])}</span><span>C${config.horizon} ${show(lab.risk[config.horizon][i])}</span><small>嘗試 ${obs} 次</small></div>`
  }).join('');
}
$('board').addEventListener('change',reset);$('mode').addEventListener('change',reset);$('reset').addEventListener('click',reset);
$('views').addEventListener('click',e=>{if(e.target.dataset.gView)setView(e.target.dataset.gView)});
$('step').addEventListener('click',()=>{lab.step();$('notice').textContent='';render()});
$('fast').addEventListener('click',()=>{for(let i=0;i<1000;i++)lab.step();$('notice').textContent='';render()});
$('find').addEventListener('click',()=>{
 let event=null;
 for(let i=0;i<10000;i++){const e=lab.step();if(e.type==='guard'){event=e;break}}
 if(event)selected=event.from;
 $('notice').textContent=event?`已停在第 ${event.step} 步；下方是觸發脫困的格子。`:'已跑 10,000 步，本次仍未觸發脫困；可以換懸崖場景再試。';
 render();
});
const groups=[
 ['任務 Q 更新',[
  ['alpha','起始學習率 α₀',.01,1,.01],['alphaPower','遞減指數 p',0,2,.01],['gamma','折扣率 γ',0,1,.01],['maxSteps','單回合步數上限',1,2000,1],
  ['goalReward','終點獎勵',-100,100,.01],['crashReward','撞牆獎勵',-100,100,.01],['moveReward','移動獎勵',-100,100,.01]]],
 ['風險估計與探索',[
  ['horizon','預測步數 H',1,20,1],['riskAlpha','風險學習率係數 αᶜ₀',.01,1,.01],['riskPower','風險遞減指數 pᶜ',0,2,.01],
  ['epsilon','基礎探索率 ε',0,1,.01],['uniform','探索中的均勻比例 u',0,1,.01],['beta','風險權重 β',0,20,.01]]],
 ['卡住時的脫困條件',[
  ['stallSteps','判定卡住步數 S',1,2000,1],['boost','額外脫困機率 b',0,1,.01],['minSamples','最少嘗試次數 nₘᵢₙ',1,1000,1],
  ['pseudo','虛擬撞牆次數 k',0,100,.01],['oneLimit','單步風險上限 τ',0,1,.01],['margin','相對風險容許差 δ',0,1,.01],['visitPower','少走方向的權重指數 ρ',0,10,.01]]]
];
const inputs=new Map();
function buildFields(){
 for(const [title,rows] of groups){
   const group=document.createElement('fieldset');const legend=document.createElement('legend');legend.textContent=title;group.append(legend);
   const row=document.createElement('div');row.className='g-params';group.append(row);
   for(const [key,label,min,max,step] of rows){
     const wrap=document.createElement('label'),name=document.createElement('span'),input=document.createElement('input');
     name.textContent=label; input.type='number';input.name=key;input.required=true;input.min=min;input.max=max;input.step=step;input.value=config[key];
     wrap.append(name,input);row.append(wrap);inputs.set(key,input);
   }
   $('param-body').append(group);
 }
}
function paintFormula(){
 const p=config;
 $('equations').textContent=[
 '任務 Q｜Q(s,a) ← Q(s,a) + α₀/N^p × [r + γ(1−d)maxₐ′ Q(s′,a′) − Q(s,a)]',
 `α₀=${p.alpha}，p=${p.alphaPower}，γ=${p.gamma}；r = 終點 ${p.goalReward} / 撞牆 ${p.crashReward} / 其他 ${p.moveReward}。d=1：到終點、撞牆或達 ${p.maxSteps} 步上限。`,
 '',
 '風險 C｜Cₕ(s,a) ← Cₕ(s,a) + αᶜ₀/N^pᶜ × [yₕ − Cₕ(s,a)]',
 `yₕ = 1（撞牆）、0（終點）、(1/4)Σₐ′ Cₕ₋₁(s′,a′)（其他）；C₀=0、h=1…H。H=${p.horizon}，αᶜ₀=${p.riskAlpha}，pᶜ=${p.riskPower}。`,
 '',
 '選動作｜一般取任務 Q 最大值，同分取 Cᴴ 最小；機率 ε 改為探索。',
 `P(a | 探索) = u/4 + (1−u) × softmaxₐ(−βCᴴ)；ε=${p.epsilon}，u=${p.uniform}，β=${p.beta}。`,
 '',
 '脫困｜連續 S 步未到新格，最多額外 b 機率換方向。候選 j 必須不同於原方向 a，且：',
 'Nⱼ ≥ nₘᵢₙ、(NⱼC₁ⱼ+k)/(Nⱼ+k) ≤ τ、Cᴴⱼ ≤ Cᴴₐ+δ、nₑ(j) < nₑ(a)。',
 `P(j | 脫困) ∝ exp(−βCᴴⱼ) / (1+nₑ(j))^ρ；無候選就保留 a。S=${p.stallSteps}，b=${p.boost}，nₘᵢₙ=${p.minSamples}，k=${p.pseudo}，τ=${p.oneLimit}，δ=${p.margin}，ρ=${p.visitPower}。`
 ].join('\n');
}
function apply(next,message){config=next;paintFormula();reset();$('settings-msg').textContent=message;}
buildFields();paintFormula();
$('param-form').addEventListener('submit',e=>{
 e.preventDefault();
 const values=Object.fromEntries([...inputs].map(([key,input])=>[key,input.valueAsNumber]));
 if(!Object.values(values).every(Number.isFinite))return;
 if(values.epsilon+values.boost>1+1e-12){$('settings-msg').textContent='基礎探索率 ε 加上額外脫困機率 b 不可大於 1。未變更設定。';return}
 apply(values,'已套用新參數，訓練資料已從零重啟。');
});
$('defaults').addEventListener('click',()=>{
 for(const [key,input] of inputs)input.value=defaults[key];
 apply({...defaults},'已還原實驗預設，訓練資料已從零重啟。');
});
reset();
