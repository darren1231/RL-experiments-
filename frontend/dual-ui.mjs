import {boards} from './guard-engine.mjs';
import {createDual} from './dual-engine.mjs';
const $=id=>document.getElementById(id), dirs=['← 左','→ 右','↑ 上','↓ 下'];
const num=x=>x===0?'0':Math.abs(x)<.01?(x<0?'−<.01':'+<.01'):x.toFixed(2).replace('-','−');
let data,b,selected,epsilon,gamma,timer=null,last,grids;
function stop(){clearInterval(timer);timer=null;$('slow').textContent='播放訓練'}
function reset(){
  stop(); b=boards[$('board').value];epsilon=$('epsilon').valueAsNumber;gamma=$('gamma').valueAsNumber;
  data=createDual(b,1947,{epsilon,gammaCost:gamma});selected=b.start;last=null;
  grids=['left','right'].map(id=>{
    const g=$(id);g.replaceChildren();g.style.setProperty('--cols',b.w);
    return Array.from({length:b.w*b.h},(_,s)=>{
      const btn=document.createElement('button');btn.type='button';btn.addEventListener('click',()=>{selected=s;render()});g.append(btn);return btn;
    });
  });
  $('formula').textContent='左：Q(s,a) ← Q(s,a) + αₙ [r + γ·I(未結束)·max Q(s′,a′) − Q(s,a)]\n右：Q₋(s,a) ← Q₋(s,a) + αₙ [r₋ + γ₋·I(未結束)·Σ π左(a′|s′) Q₋(s′,a′) − Q₋(s,a)]\nαₙ = 0.9/N(s,a)^0.65；γ = 0.95；γ₋ = '+gamma+'；ε = '+epsilon+'\nr：撞牆 −10，抵達 +1，其餘 0。r₋：撞牆 −10，其餘 0。\nπ左：以 1−ε 選左表最大 Q（同分均分），以 ε 均勻探索。';
  render();
}
function render(){
  const {lab,cost}=data,{q,n,walls,state,stats}=lab;
  const coord=s=>`(${s%b.w}, ${Math.floor(s/b.w)})`;
  for(const [side,buttons] of grids.entries())for(const [s,btn] of buttons.entries()){
    const k=4*s, vs=[0,1,2,3].filter(a=>n[k+a]), wall=walls.has(s), goal=s===b.goal;
    const v=side?(vs.length?Math.min(...vs.map(a=>cost[k+a])):0):Math.max(q[k],q[k+1],q[k+2],q[k+3]);
    const label=wall?'×':goal?'G':!vs.length?(s===b.start?'S':'—'):num(v);
    btn.textContent=label;btn.disabled=wall||goal;
    btn.setAttribute('aria-label',`${coord(s)} ${label}`);btn.setAttribute('aria-pressed',String(s===selected));btn.classList.toggle('current',s===state);
    btn.style.background=wall?'#4a2831':goal?'#205242':v<0?`rgba(240,102,97,${Math.min(.64,.18+Math.abs(v)*.045)})`:v>0?'#205242':'#15223a';
  }
  const k=4*selected;$('cell').textContent='方向明細 '+coord(selected);
  $('detail').replaceChildren(...dirs.map((dir,a)=>{
    const d=document.createElement('div');for(const line of [dir,'左 Q：'+num(q[k+a]),'右 Q₋：'+(n[k+a]?num(cost[k+a]):'—'),'嘗試 '+n[k+a]+' 次']){
      const t=document.createElement('span');t.textContent=line;d.append(t);
    }return d;
  }));
  $('stats').textContent=`訓練 ${stats.steps.toLocaleString()} 步｜抵達 ${stats.win}｜撞牆 ${stats.crash}｜超時 ${stats.timeout}`;
  $('last').textContent=last?`最近一步：${coord(last.from)} ${dirs[last.a]}${last.a!==last.actual?'（滑移成 '+dirs[last.actual]+'）':''}｜${{move:'移動',crash:'撞牆',win:'抵達',timeout:'超時'}[last.outcome]}｜${last.type==='explore'?'均勻探索':'依左表選擇'}`:'尚未訓練，可先快轉 1,000 步。';
}
function run(count){for(let i=0;i<count;i++)last=data.step();render()}
$('settings').onsubmit=e=>{e.preventDefault();reset()};
$('one').onclick=()=>{stop();run(1)};$('fast').onclick=()=>{stop();run(1000)};$('example').onclick=()=>{stop();run(10000)};
$('slow').onclick=()=>{if(timer)stop();else{timer=setInterval(()=>run(1),115);$('slow').textContent='暫停訓練'}};
reset();
