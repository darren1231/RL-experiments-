import {boards} from './guard-engine.mjs';
import {createViewer,H,L,GAM,F,G} from './budget-engine.mjs';
const $=id=>document.getElementById(id), arrows=['←','→','↑','↓'], names=['左','右','上','下'], outcomes={move:'移動',crash:'撞牆／掉崖',win:'抵達',timeout:'超時'};
const f=x=>Math.abs(x)<1e-10?'0':x.toFixed(3), pc=x=>+(x*100).toFixed(1)+'%';
let viewer,board,mode,selected,direction,follow,grids,actions,timer=null,job=0,eps;
const coord=s=>`(${s%board.w}, ${Math.floor(s/board.w)})`;
const dest=j=>j===F?'撞牆／掉崖':j===G?'抵達終點':coord(j);
function stop(){clearInterval(timer);timer=null;job++;$('play').textContent='播放'}
function reset(){
 stop();mode=$('mode').value;board=boards[$('board').value];eps=+$('epsilon').value;
 $('budget').disabled=mode!=='risk';
 viewer=createViewer(board,mode,1947,eps,+$('budget').value);selected=viewer.s;direction=viewer.view(selected).a;follow=true;
 grids=['left','right'].map(id=>{
  const el=$(id);el.replaceChildren();el.style.setProperty('--cols',board.w);
  return Array.from({length:board.w*board.h},(_,s)=>{const x=document.createElement('button');x.onclick=()=>{selected=s;follow=false;direction=viewer.view(s).a;render()};el.append(x);return x;});
 });
 $('actions').replaceChildren();actions=names.map((_,a)=>{const x=document.createElement('button');x.onclick=()=>{direction=a;render()};$('actions').append(x);return x;});
 $('l-title').textContent=mode==='q'?'左｜任務 Q':'左｜抵達收益 U';
 $('r-title').textContent=mode==='q'?'右｜撞牆扣分 Q₋':'右｜撞牆風險 C';
 $('l-caption').textContent=mode==='q'?'顯示左表最高 Q。':'顯示所選方案的折扣抵達收益。';
 $('r-caption').textContent=mode==='q'?'顯示同一方向的折扣扣分。':'顯示同一方案在模型裡的撞牆機率。';
 $('eq').textContent=mode==='q'?
 '左：Q(s,a) ← Q(s,a) + αₙ [r + γ · I(未結束) · maxₐ′ Q(s′,a′) − Q(s,a)]\n右：Q₋(s,a) ← Q₋(s,a) + αₙ [r₋ + γ · I(未結束) · Σₐ′ π左(a′|s′) Q₋(s′,a′) − Q₋(s,a)]\nαₙ = 0.9 / N(s,a)^0.65；γ = 0.95；ε = '+eps+'\nr：終點 +1、撞牆 −10，其餘 0。r₋：撞牆 −10，其餘 0。':
 '同一方案下：\n左 U = pG + γ × Σₓ p(x) Uₕ₋₁(x, bₓ)\n右 C = pF + Σₓ p(x) Cₕ₋₁(x, bₓ)\n右表若換成負值：Q₋ = −10 × C（不折扣）\n\n在 C ≤ b 的候選方案中，取 U 最大者；同分取 C 較低者。\n對每個下一格 x，各選一個 bₓ；實際到了 x，沿用 bₓ。\n剩餘步數 h = 0 時，U = C = 0；pG 是立即成功率，pF 是立即失敗率。\nγ = 0.95；風險預算以 10 個百分點為一格；ε = '+eps+'。';
 $('limits').textContent=mode==='q'?'右表不影響選擇，也不是機率。左表同分時隨機取其一；格子畫出其中第一個方向。':'學到的是經驗模型，不是已知地圖。每 50 步檢查是否需要重規劃，規劃檢查點會重設預算。探索偏離方案、模型預測錯誤、或無可行方案時，不保證符合設定預算。無可行方案會降級選取最小可行預算格中的方案。';
 $('last').textContent='尚未訓練。';render();
}
function render(){
 const {totals,s,h,b,last,modelStep}=viewer, chosen=viewer.view(selected), walls=new Set(board.walls);
 $('stats').textContent=`第 ${totals.steps.toLocaleString()} 步｜抵達 ${totals.win}｜撞牆 ${totals.crash}｜超時 ${totals.timeout}｜剩 ${h} 步`+(mode==='q'?'':`｜目前預算 ${pc(b/L)}｜模型更新於第 ${modelStep} 步`);
 if(last)$('last').textContent=`上一步 ${coord(last.from)} ${arrows[last.a]} → ${outcomes[last.outcome]}`+(last.actual!==last.a?`（滑移成 ${arrows[last.actual]}）`:'')+(last.explore?'｜隨機探索':'｜依策略')+(last.unknown?'｜出發前模型把這個方向暫當捷徑':'')+(last.fallback&&!last.explore?'｜當時無可行方案，採備用策略':'');
 for(let i=0;i<board.w*board.h;i++){
 const wall=walls.has(i),goal=i===board.goal,e=wall||goal?null:viewer.view(i);
 for(let side=0;side<2;side++){
  const x=grids[side][i];x.disabled=wall||goal;x.setAttribute('aria-pressed',String(i===selected));
  x.classList.toggle('agent-cell',i===s);x.classList.toggle('blocked',!!e?.fallback);
  const val=e?(side?(mode==='q'?f(e.r):pc(e.r)):f(e.v)):'';
  x.textContent=wall?'×':goal?'G':i===board.start&&e.unknown?'S?':e.unknown?'?':(!side?arrows[e.a]:'')+val;
  x.setAttribute('aria-label',`${coord(i)} ${x.textContent}`);
  x.style.background=wall?'#593542':goal?'#24563e':e.unknown?'#1a2741':side?`rgba(234,101,99,${.12+Math.min(.67,Math.abs(e.r)*(mode==='q'?.07:.69))})`:`rgba(74,207,163,${.13+Math.min(.60,Math.max(0,e.v)*.6)})`;
 }
 }
 $('where').textContent=`四方向｜格子 ${coord(selected)} · 同一組 ${h} 步`+(mode==='q'?'':`、${pc(b/L)} 預算`);
 const ds=names.map((_,i)=>viewer.inspect(selected,i)), d=ds[direction];
 actions.forEach((button,i)=>{
  const e=ds[i];button.setAttribute('aria-pressed',String(direction===i));
  button.replaceChildren(...[`${arrows[i]} ${names[i]}${chosen.a===i?(mode==='q'?'（畫面箭頭）':'（規劃首選）'):''}`,`左 ${f(e.v)} ／ 右 ${mode==='q'?f(e.r):pc(e.r)}`,mode==='q'?`觀測 ${e.n} 次`:!e.ok?'超出目前預算':e.unknown?`模型未觀測／累計 ${e.n} 次`:`模型 ${e.modelN} 次／累計 ${e.n} 次`].map((v,j)=>{const el=document.createElement(j?'span':'strong');el.textContent=v;return el;}));
 });
 $('branch-title').textContent=`算式明細｜${arrows[direction]} ${names[direction]}`;
 $('branches').replaceChildren();
 if(mode==='q'){
  $('reason').textContent='右表只顯示預期扣分，不參與選擇。'+(d.unknown?' 此方向沒試過，0 不等於安全。':'');
  $('substitution').textContent=`已嘗試 ${d.n} 次｜左 Q = ${f(d.v)}；右 Q₋ = ${f(d.r)}。`;
 }else{
  $('reason').textContent=(d.unknown?'未觀測：這版暫時假設「一步到終點」，因此左 U = 1、右 C = 0。這不是真實的低風險。':!d.ok?'這個方向找不到符合預算的方案，以下顯示該方向的超預算候選。':direction===chosen.a?'此方向是規劃首選。':'此方向符合預算，但不是規劃首選。')+(chosen.fallback?' 這格沒有可行方案，實際會採備用策略。':'');
  for(const e of d.branches){const x=document.createElement('div');x.textContent=`${dest(e.j)}：模型機率 ${pc(e.p)}`+(e.budget===null?'':`｜分配預算 ${pc(e.budget/L)}｜下一格 U ${f(e.childV)}、C ${pc(e.childR)}`)+`｜左貢獻 ${f(e.v)}｜右貢獻 ${pc(e.r)}`;$('branches').append(x)}
  $('substitution').textContent=`U = ${d.branches.map(x=>f(x.v)).join(' + ')} = ${f(d.v)}\nC = ${d.branches.map(x=>pc(x.r)).join(' + ')} = ${pc(d.r)} ${d.ok?'≤':'>'} b = ${pc(b/L)}\n對應負值 Q₋ = −10 × ${f(d.r)} = ${f(-10*d.r)}`;
 }
}
function run(n){for(let i=0;i<n;i++)viewer.step();if(follow){selected=viewer.s;direction=viewer.view(selected).a;}render()}
function batch(n){stop();const token=job;function frame(){if(token!==job)return;const k=Math.min(n,25);n-=k;run(k);if(n)requestAnimationFrame(frame)}requestAnimationFrame(frame)}
for(const id of ['mode','board','budget','epsilon'])$(id).onchange=reset;
$('reset').onclick=reset;$('one').onclick=()=>{stop();run(1)};$('fast').onclick=()=>batch(100);$('long').onclick=()=>batch(1000);
$('play').onclick=()=>{if(timer)stop();else{stop();timer=setInterval(()=>run(1),165);$('play').textContent='暫停'}};
$('locate').onclick=()=>{follow=true;selected=viewer.s;direction=viewer.view(selected).a;render()};
reset();
