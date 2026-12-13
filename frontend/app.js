const size=5, count=size*size, start=0, goal=count-1;
const directions=[["左","left",-1,0],["右","right",1,0],["上","up",0,-1],["下","down",0,1]];
const walls=new Set(), q=Array.from({length:count},()=>new Float64Array(4));
const table=()=>Array.from({length:count},()=>new Float64Array(4));
const good=table(), bad=table(), visits=table();
const epsilon=.1, gamma=.95;
let mode="expected", view="total";
function probabilities(values,e){
  const max=Math.max(...values), ties=values.filter(v=>v===max).length;
  return Array.from(values,v=>e/4+(v===max?(1-e)/ties:0));
}
function expected(table,s,weights){return weights.reduce((sum,p,i)=>sum+p*table[s][i],0);}
const get=id=>document.getElementById(id);
let state=start, steps=0, episodes=0, wins=0, current=0, // total and per-episode transitions
  pending=false, timer=null, history=[], last="", rng=1947;
function random(){
  rng=(Math.imul(1664525,rng)+1013904223)>>>0;
  return rng/4294967296;
}
const cells=q.map((_,i)=>{
  const cell=document.createElement("button");cell.className="cell";cell.type="button";
  const values=directions.map(([,cls])=>{
    const span=document.createElement("span");span.className="q "+cls;span.setAttribute("aria-hidden","true");cell.append(span);return span;
  });
  const center=document.createElement("span");center.className="center";center.setAttribute("aria-hidden","true");cell.append(center);
  cell.addEventListener("click",()=>{
    if(timer!==null||i===start||i===goal)return;
    if(walls.has(i))walls.delete(i);else walls.add(i);
    reset();
    last="障礙已變更，Q 表已重置。";render();
  });
  get("grid").append(cell);
  return {cell,values,center};
});
function update(draw=true){
  if(pending){state=start;current=0;pending=false;}
  const actions=q[state], max=Math.max(...actions);
  const tied=directions.map((_,i)=>i).filter(i=>actions[i]===max);
  const explore=mode==="expected"&&random()<epsilon;
  const action=explore?Math.floor(random()*4):tied[Math.floor(random()*tied.length)];
  const [, , dx,dy]=directions[action], x=state%size+dx,y=Math.floor(state/size)+dy;
  const next=y*size+x, crash=x<0||x>=size||y<0||y>=size||walls.has(next);
  const win=!crash&&next===goal, terminal=win||crash;
  const reward=win?1:crash?-10:0;
  if(mode==="classic"){
    actions[action]+=.9*(reward+(terminal?0:gamma*Math.max(...q[next]))-actions[action]);
  } else {
    const weights=terminal?null:probabilities(q[next],epsilon);
    const alpha=.9/Math.pow(++visits[state][action],.65);
    const goalTarget=(win?1:0)+(terminal?0:gamma*expected(good,next,weights));
    const crashTarget=(crash?-10:0)+(terminal?0:gamma*expected(bad,next,weights));
    good[state][action]+=alpha*(goalTarget-good[state][action]);
    bad[state][action]+=alpha*(crashTarget-bad[state][action]);
    actions[action]=good[state][action]+bad[state][action];
  }
  current++;steps++;
  if(!crash)state=next;
  if(terminal||current>=200){
    episodes++;wins+=Number(win);history.push(current);if(history.length>24)history.shift();
    last=`第 ${episodes} 回合：${win?"到達終點":crash?"撞牆":"達到步數上限"}（${current} 步）`;pending=true;
  }
  if(draw)render();
}
function render(){
  const showing=view==="good"?good:view==="bad"?bad:q;
  get("grid").dataset.signal=view;
  for(const [i,{cell,values,center}] of cells.entries()){
    const blocked=walls.has(i), max=Math.max(...q[i]), min=Math.min(...q[i]);
    cell.classList.toggle("is-start",i===start);cell.classList.toggle("is-goal",i===goal);
    cell.classList.toggle("is-agent",i===state);cell.classList.toggle("is-wall",blocked);
    const heat=view==="bad"?Math.min(78,-Math.min(...bad[i])*7.8):Math.min(65,Math.max(0,...showing[i])*65);
    cell.style.setProperty("--heat",Math.round(heat)+"%");
    cell.setAttribute("aria-disabled",String(timer!==null||i===start||i===goal));
    cell.setAttribute("aria-label",`第 ${Math.floor(i/size)+1} 列第 ${i%size+1} 欄${blocked?"，障礙":i===start?"，起點":i===goal?"，終點":""}${i===state?"，代理人":""}${blocked?"":"，"+directions.map(([label],a)=>label+" "+showing[i][a].toFixed(2)).join("、")}`);
    const arrows=["←","→","↑","↓"];
    values.forEach((v,a)=>{
      const best=max>min&&q[i][a]===max;
      v.classList.toggle("best",best);
      v.textContent=(best?arrows[a]:"")+showing[i][a].toFixed(2);
    });
    center.textContent=i===state?"●":i===start?"S":i===goal?"G":blocked?"■":"";
  }
  get("steps").textContent=steps;get("episodes").textContent=episodes;get("wins").textContent=wins;
  get("result").textContent=last||"開始後會顯示每回合結果。";
  const max=Math.max(1,...history);
  get("trend").setAttribute("points",history.map((v,i)=>[(i/(Math.max(2,history.length)-1)*250+5).toFixed(1),(60-v/max*50).toFixed(1)].join(",")).join(" "));
}
function setRunning(on){
  if(timer!==null){clearInterval(timer);timer=null;}
  if(on)timer=setInterval(()=>update(),1000/Number(get("speed").value));
  get("toggle").textContent=on?"暫停訓練":"開始訓練";get("status").textContent=on?"訓練中":"暫停";
  get("step").disabled=on;get("fast").disabled=on;render();
}
function reset(){
  state=start;steps=episodes=wins=current=0;history=[];last="";pending=false;rng=1947;
  for(const t of [q,good,bad,visits])for(const row of t)row.fill(0);
  setRunning(false);
}
get("toggle").addEventListener("click",()=>setRunning(timer===null));
get("step").addEventListener("click",()=>update());
get("reset").addEventListener("click",reset);
get("fast").addEventListener("click",()=>{for(let i=0;i<5000;i++)update(false);render();});
function showSignal(){
  for(const b of get("views").querySelectorAll("button"))b.setAttribute("aria-pressed",String(b.dataset.view===view));
  get("signal-note").textContent=view==="bad"?"數值越負，代表在目前探索策略下的預期撞牆代價越大。":view==="good"?"只顯示未來到達終點的折扣收益，不含撞牆扣分。":mode==="classic"?"原版只取下一格最大的 Q 值。":"總 Q 值是到達收益與撞牆代價的加總。";
  render();
}
get("views").addEventListener("click",e=>{const v=e.target.dataset.view;if(v){view=v;showSignal();}});
get("algorithm").addEventListener("change",e=>{
  mode=e.target.value;view="total";get("views").hidden=mode==="classic";
  get("parameters").textContent=mode==="classic"?"學習率 α 0.9 · 折扣率 γ 0.95":"探索率 ε 10% · 折扣率 γ 0.95 · 學習率逐步下降";
  reset();showSignal();
});
get("speed").addEventListener("input",()=>{
  get("speed-val").textContent=get("speed").value+" 步/秒";
  if(timer!==null)setRunning(true);
});
render();
