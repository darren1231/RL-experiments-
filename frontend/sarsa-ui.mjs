import {boardFor,makeRun} from './sarsa-engine.mjs';
import {saveRun,loadRuns,parseRuns,importRuns} from './run-storage.mjs';
const $=id=>document.getElementById(id), MAX=50000;
const label={q:'Q-learning',sarsa:'SARSA',expected:'Expected SARSA'}, colors={q:'#ffba72',sarsa:'#64e4ba',expected:'#aab3ff'};
const svgNS='http://www.w3.org/2000/svg';
function el(parent,type,attrs={},t){const e=document.createElementNS(svgNS,type);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(t!==undefined)e.textContent=t;parent.append(e);return e;}
const avg=x=>x.length?x.reduce((a,b)=>a+b,0)/x.length:null, fmt=x=>x==null?'—':x.toFixed(1);
let board,runs,cfg,saving=false,steps=0,token=0,timer=null,batching=false,pending=false;
function controls(){for(const id of ['play','one','fast','long'])$(id).disabled=pending||steps>=MAX;$('play').textContent=timer||batching?'暫停':'播放';$('save').disabled=!steps||pending||saving;}
function stop(){token++;clearInterval(timer);timer=null;batching=false;controls();}
function setup(){
 stop();
 board=boardFor($('width').valueAsNumber,$('height').valueAsNumber,$('kind').value);
 cfg={mode:$('mode').value,kind:board.kind,w:board.w,h:board.h,seed:$('seed').valueAsNumber,epsilon:$('eps').valueAsNumber,alpha:$('alpha').valueAsNumber,gamma:$('gamma').valueAsNumber,cap:$('cap').valueAsNumber};
 runs=[makeRun(board,cfg.mode,cfg)];
 steps=0;pending=false;$('pending').textContent='';$('run-name').value='';$('save-status').textContent='';
 $('rules').textContent=board.kind==='grid'?`每步 −1；撞外框原地不動。抵達或 ${cfg.cap} 步超時結束回合。`:`每步 −1；掉崖 −100，回起點繼續同一回合。${board.kind==='slip'?'每步有 15% 改抽四個方向之一。':''} ${cfg.cap} 步未抵達則超時。`;
 $('ep-read').textContent=$('rw-read').textContent='點圖可看該筆原始數值。';
 $('legend').replaceChildren(...runs.map(({mode})=>{const s=document.createElement('span'),i=document.createElement('i');i.className='s-key';i.style.setProperty('--c',colors[mode]);s.append(i,label[mode]);return s;}));
 render();controls();
}
function drawMap(){
 const node=$('map'),{w,h,cliff,start,goal}=board;
 node.replaceChildren();node.setAttribute('viewBox',`0 0 ${w*18} ${h*18}`);
 for(let i=0;i<w*h;i++)el(node,'rect',{x:i%w*18+.5,y:Math.floor(i/w)*18+.5,width:17,height:17,rx:2,fill:cliff.has(i)?'#74364c':i===goal?'#29694f':i===start?'#365978':'#22324d'});
 for(const [i,t] of [[start,'S'],[goal,'G']])el(node,'text',{x:i%w*18+9,y:Math.floor(i/w)*18+8,fill:'#e8f3ff','text-anchor':'middle','font-size':8},t);
 const loc=new Map();
 for(const r of runs){const l=loc.get(r.state)??[];l.push(r.mode);loc.set(r.state,l);}
 for(const [i,modes] of loc)modes.forEach((m,j)=>el(node,'circle',{cx:i%w*18+9+5*(j-(modes.length-1)/2),cy:Math.floor(i/w)*18+12,r:2.5,fill:colors[m],stroke:'#0d1522','stroke-width':.7}));
 $('map-title').textContent=`目前地圖｜${w} × ${h}`;
}
function allPoints(arr){
 if(arr.length<=600)return arr.map((v,i)=>[i+1,v]);
 const out=[],size=Math.ceil(arr.length/280);
 for(let s=0;s<arr.length;s+=size){let lo=s,hi=s;for(let i=s+1;i<Math.min(s+size,arr.length);i++){if(arr[i]<arr[lo])lo=i;if(arr[i]>arr[hi])hi=i;}
 for(const i of [...new Set([s,lo,hi,Math.min(s+size,arr.length)-1])].sort((a,b)=>a-b))out.push([i+1,arr[i]]);
 }return out;
}
function smooth(arr){let sum=0;return arr.map((n,i)=>{sum+=n;if(i>=100)sum-=arr[i-100];return sum/Math.min(100,i+1);});}
const box={l:69,r:522,t:17,b:198};
function chart(key,series=runs,target=key+'-chart',range=null){
 const isEp=key==='episode',node=$(target);node.replaceChildren();
 const data=series.map(r=>{
  const raw=isEp?r.episodes.map(ep=>ep.steps):r.rewards;
  return {raw,smooth:isEp?null:smooth(raw),color:r.color??colors[r.mode],dash:r.slot==='B'?'6 4':null};
 });
 const from=range?.from??0,to=range?.to??Math.max(1,...data.map(d=>d.raw.length));
 const l=from===to?from-.5:from, r=from===to?to+.5:to, off=Math.max(0,from-1);
 const inView=data.map(d=>({...d,raw:d.raw.slice(off,to),smooth:d.smooth?.slice(off,to)}));
 let lo=range?Infinity:isEp?0:board.cliff.size?-100:-2, hi=range?-Infinity:isEp?10:0;
 for(const d of inView)for(const a of [d.raw,d.smooth??[]])for(const y of a){lo=Math.min(lo,y);hi=Math.max(hi,y);}
 if(!Number.isFinite(lo)){lo=isEp?0:-2;hi=isEp?10:0;}
 if(lo===hi){lo-=1;hi+=1;}
 const xx=i=>box.l+(box.r-box.l)*(i-l)/(r-l), yy=y=>box.b-(box.b-box.t)*(y-lo)/(hi-lo);
 Object.assign(node.dataset,{xmin:from,xmax:to});
 for(let j=0;j<=4;j++){
  const y=lo+(hi-lo)*j/4, py=yy(y);
  el(node,'line',{x1:box.l,x2:box.r,y1:py,y2:py,stroke:'#283754'});
  el(node,'text',{x:box.l-8,y:py+5,fill:'#a5b4cd','font-size':14,'text-anchor':'end'},String(+y.toFixed(1)));
 }
 const ticks=new Set(Array.from({length:5},(_,j)=>Math.round(from+(to-from)*j/4)));
 for(const x of ticks)el(node,'text',{x:xx(x),y:box.b+20,fill:'#a5b4cd','font-size':15,'text-anchor':'middle'},String(x));
 el(node,'text',{x:box.l-60,y:122,transform:`rotate(-90 ${box.l-60} 122)`,fill:'#d6e2fa','font-size':17,'text-anchor':'middle'},isEp?'Step':'Reward');
 el(node,'text',{x:295,y:245,fill:'#d6e2fa','font-size':17,'text-anchor':'middle'},isEp?'Episode':'Step');
 let any=false;
 for(const d of inView){
  function line(a,opacity,width){
    const pts=allPoints(a);if(!pts.length)return;any=true;
    const attr={d:pts.map(([x,y],i)=>(i?'L':'M')+xx(x+off).toFixed(2)+' '+yy(y).toFixed(2)).join(' '),fill:'none',stroke:d.color,'stroke-opacity':opacity,'stroke-width':width};
    if(d.dash)attr['stroke-dasharray']=d.dash;
    el(node,'path',attr);const [x,y]=pts.at(-1);el(node,'circle',{cx:xx(x+off),cy:yy(y),r:2.4,fill:d.color});
  }
  if(isEp)line(d.raw,.94,1.7);else{line(d.raw,.25,1);line(d.smooth,.96,1.8);}
 }
 if(!any)el(node,'text',{x:295,y:105,fill:'#a5b4cd','text-anchor':'middle','font-size':17},isEp?'這個區間沒有已結束的回合':'這個區間沒有步數資料');
}
function inspectChart(e,kind,series=runs,prefix=''){
 const node=e.currentTarget,r=node.getBoundingClientRect(), low=+node.dataset.xmin, high=+node.dataset.xmax;
 const pos=((e.clientX-r.left)*540/r.width-box.l)/(box.r-box.l);
 const x=Math.max(1,low,Math.min(high,Math.round(low+pos*(high-low)))), isEp=kind==='ep';
 const info=series.map(a=>{const v=isEp?a.episodes[x-1]:a.rewards[x-1];return (a.slot??label[a.mode])+': '+(v===undefined?'無資料':isEp?`${v.steps} 步（${v.win?'抵達':'超時'}，掉崖 ${v.falls} 次）`:v);});
 if(info.length)$(prefix+kind+'-read').textContent=`${isEp?'回合':'步'} ${x}｜${info.join('　')}`;
}
$('episode-chart').onclick=e=>inspectChart(e,'ep');$('reward-chart').onclick=e=>inspectChart(e,'rw');
function render(){
 $('progress').textContent=`已跑 ${steps.toLocaleString()} 步 · ${steps>=MAX?'達到本次上限，套用並重置即可再跑':batching?'快轉中':timer?'播放中':'暫停'}`;
 drawMap();chart('episode');chart('reward');
 $('stats').replaceChildren(...runs.map(r=>{
  const d=document.createElement('div'),t=document.createElement('strong'),p=document.createElement('p'),h=document.createElement('p'),w=r.episodes.filter(x=>x.win).slice(-20);
  t.textContent=label[r.mode];t.style.color=colors[r.mode];
  p.textContent=`抵達 ${r.stats.wins}｜掉崖 ${r.stats.falls}｜超時 ${r.stats.timeouts}`;
  h.textContent=`最近 ${w.length} 次成功平均 ${fmt(avg(w.map(x=>x.steps)))} 步｜近 ${Math.min(100,steps)} 步平均 reward ${fmt(avg(r.rewards.slice(-100)))}`;
  d.append(t,p,h);return d;
 }));
}
function advance(n){n=Math.min(n,MAX-steps);for(let i=0;i<n;i++)for(const r of runs)r.step();steps+=n;if(steps>=MAX)stop();render();controls();}
function batch(n){stop();batching=true;controls();const tag=token;function tick(){if(tag!==token)return;let k=Math.min(n,250);n-=k;if(!n){batching=false;controls();}advance(k);if(n&&steps<MAX)requestAnimationFrame(tick);}requestAnimationFrame(tick);}
$('settings').onsubmit=e=>{e.preventDefault();setup();};
$('settings').oninput=()=>{pending=true;stop();$('pending').textContent='設定已變更，按「套用並重置」開始新的實驗。';render();};
$('play').onclick=()=>{if(timer||batching){stop();render();}else{timer=setInterval(()=>advance(1),105);controls();render();}};
$('one').onclick=()=>{stop();advance(1);};$('fast').onclick=()=>batch(1000);$('long').onclick=()=>batch(10000);
function preset(w,h,kind){$('width').value=w;$('height').value=h;$('kind').value=kind;if($('settings').reportValidity())setup();}
$('preset').onclick=()=>preset(12,4,'cliff');$('preset5').onclick=()=>preset(5,5,'grid');
setup();

let records=[], selected=[], view={ep:null,rw:null};
const slotColors={A:'#ffba72',B:'#64e4ba'}, mapLabel={grid:'空白迷宮',cliff:'標準懸崖',slip:'滑移懸崖'};
const bounds=(k)=>Math.max(0,...selected.map(r=>k==='ep'?r.episodes.length:r.rewards.length));
function compare(){
 for(const k of ['ep','rw']){
  const n=bounds(k), range=view[k]??{from:1,to:Math.max(1,n)};
  const noun=k==='ep'?'Episode':'Step';
  const paired=selected.length===2?Math.min(...selected.map(r=>k==='ep'?r.episodes.length:r.rewards.length)):null;
  $(k+'-from').value=range.from;$(k+'-to').value=range.to;
  $(k+'-from').max=$(k+'-to').max=Math.max(1,n);
  $(k+'-window').textContent=n?`${noun} ${range.from.toLocaleString()}–${range.to.toLocaleString()}（含起訖）${paired!==null&&paired<n?'；兩組共同資料上限：'+paired:''}`:'已選紀錄沒有這項資料';
  $(k+'-legend').replaceChildren(...selected.map(r=>{
   const entry=document.createElement('span'), swatch=document.createElement('i'), caption=document.createElement('b');
   swatch.className='s-key'+(r.slot==='B'?' s-dash':'');
   swatch.style.setProperty('--c',r.color);swatch.setAttribute('aria-hidden','true');
   const algorithm=label[r.cfg.mode],style=r.slot==='B'?'虛線':'實線';
   caption.textContent=r.slot+'｜'+algorithm+'（'+style+'）· '+r.name;
   entry.append(swatch,caption);return entry;
  }));
  chart(k==='ep'?'episode':'reward',selected,k==='ep'?'cmp-episode-chart':'cmp-reward-chart',range);
  $('cmp-'+k+'-read').textContent='點圖可看該筆原始數值。';
 }
}
function loadSelection(reset=true){
 selected=['a','b'].flatMap(key=>{
  const r=records.find(x=>x.id===$('run-'+key).value),p=$('record-'+key),slot=key.toUpperCase();
  p.textContent='';if(!r)return [];
  const dot=document.createElement('i');dot.className='s-key';dot.style.setProperty('--c',slotColors[slot]);
  const c=r.cfg;
  p.append(dot,` ${slot}｜${r.name} · ${label[c.mode]} · ${c.w}×${c.h} ${mapLabel[c.kind]} · ε ${c.epsilon}／α ${c.alpha}／γ ${c.gamma} · 種子 ${c.seed} · 回合上限 ${c.cap} 步 · ${r.episodes.length} 回合／${r.rewards.length.toLocaleString()} 步`);
  return [{...r,slot,color:slotColors[slot]}];
 });
 const same=selected.length===2&&selected[0].id===selected[1].id;
 const diff=selected.length===2&&Object.keys(selected[0].cfg).some(k=>k!=='mode'&&selected[0].cfg[k]!==selected[1].cfg[k]);
 $('compare-note').textContent=same?'A 和 B 是同一筆資料；請改選另一筆。':selected.length<2?'先儲存兩次實驗，再選 A 和 B。':diff?'A、B 的部分參數不同；曲線差異不一定來自演算法。':'A、B 的地圖與訓練參數相同；Episode 和 Step 依原始編號對齊。';
 if(reset)view={ep:null,rw:null};compare();
}
async function refresh(id){
 const oldA=$('run-a').value, oldB=$('run-b').value;
 records=(await loadRuns()).sort((a,b)=>b.created-a.created||b.id.localeCompare(a.id));
 for(const key of ['a','b']){
  const sel=$('run-'+key);sel.replaceChildren(new Option('選一筆已存紀錄',''),...records.map(r=>new Option(r.name+' · '+r.rewards.length.toLocaleString()+' 步',r.id)));
 }
 const valid=x=>records.some(r=>r.id===x);
 if(valid(oldA))$('run-a').value=oldA;
 else if(records.length)$('run-a').value=(records[1]??records[0]).id;
 if(id&&valid(id)&&id!==$('run-a').value)$('run-b').value=id;
 else if(valid(oldB)&&oldB!==$('run-a').value)$('run-b').value=oldB;
 else $('run-b').value=records.find(r=>r.id!==$('run-a').value)?.id??'';
 $('compare-entry').textContent=`比較已存實驗（${records.length} 筆）↓`;
 $('export-runs').disabled=!records.length;loadSelection();
}
$('run-a').onchange=$('run-b').onchange=()=>loadSelection();
for(const k of ['ep','rw']){
 $(k+'-range').onsubmit=e=>{
  e.preventDefault();
  const from=$(k+'-from').valueAsNumber,to=$(k+'-to').valueAsNumber,n=bounds(k);
  if(from>to||!n){$(k+'-window').textContent=n?'起點不能大於終點；圖仍使用上一個有效區間。':'此區間沒有可顯示的紀錄。';return;}
  view[k]={from,to};compare();
 };
 $(k+'-full').onclick=()=>{view[k]=null;compare();};
}
$('cmp-episode-chart').onclick=e=>inspectChart(e,'ep',selected,'cmp-');$('cmp-reward-chart').onclick=e=>inspectChart(e,'rw',selected,'cmp-');
$('save-form').onsubmit=async e=>{
 e.preventDefault();if(!steps||saving||pending)return;
 stop();saving=true;controls();render();
 const run=runs[0],created=Date.now(),id=crypto.randomUUID();
 const name=$('run-name').value.trim()||`${label[cfg.mode]}｜${cfg.w}×${cfg.h}｜${steps.toLocaleString()} 步`;
 try{
  await saveRun({id,name,created,cfg:{...cfg},rewards:run.rewards.slice(),episodes:run.episodes.slice()});
  await refresh(id);
  $('save-status').textContent=`已儲存「${name}」。${records.length>1?'按旁邊的「比較已存實驗」直接看疊圖。':'再跑並儲存一筆，就能比較。'}`;
 }catch(err){$('save-status').textContent='未能完成儲存或更新清單：'+(err?.message??'請確認瀏覽器允許網站儲存');}
 finally{saving=false;controls();}
};
$('export-runs').onclick=()=>{
 const blob=new Blob([JSON.stringify({schema:'sarsa-lab-experiments-v1',runs:records})],{type:'application/json'});
 const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='sarsa-experiments.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('import-runs').onchange=async e=>{
 const f=e.target.files[0];if(!f)return;
 const note=$('storage-note');
 try{
  if(f.size>32*1024*1024)throw Error('檔案超過 32 MB');
  const items=parseRuns(JSON.parse(await f.text()));await importRuns(items);await refresh();
  note.textContent=`已處理 ${items.length} 筆匯入紀錄；原有重複資料不會覆寫。`;
 }catch(err){note.textContent='匯入失敗：'+(err?.message??'未知錯誤');}
 finally{e.target.value='';}
};
refresh().catch(()=>{$('storage-note').textContent='此瀏覽器無法讀取實驗儲存空間。';$('export-runs').disabled=true;loadSelection();});
