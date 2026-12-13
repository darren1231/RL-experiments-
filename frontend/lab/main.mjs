import {ALGORITHMS,REWARD_MODES,SELECTIONS,createSession,validateConfig,compatible} from './engine.mjs';
import * as records from './records.mjs';
import {draw,COLORS} from './chart.mjs';

const $=id=>document.getElementById(id), form=$('settings');
const fmt=n=>Number.isFinite(n)?n.toLocaleString('zh-TW',{maximumFractionDigits:2}):'—';
const MAP={grid:'空白格網',cliff:'懸崖',slip:'懸崖＋隨機指令'};
const drafts=new Map(), chosen=new Set();
let session, key, cell, busy=false, epoch=0, previousPaint=0, saved=[], buttons={q:[],d:[]}, shape='';
let storageOK=false;
const status=(id,str)=>$(id).textContent=str;
for(const [title,keys] of [['基準',['q','sarsa','expected','double']],['雙表研究',['min','direct','soft','hybrid']]]){
 const g=document.createElement('optgroup');g.label=title;
 for(const code of keys)g.append(new Option(ALGORITHMS[code][0],code));
 $('mode').append(g);
}
const NUM=['w','h','budget','seed','cap','alpha','gamma','epsilon','alphaD','gammaD','lambda'];
function config(){const data=new FormData(form),c={mode:data.get('mode'),kind:data.get('kind'),rewardMode:data.get('rewardMode')??'classic'};for(const k of NUM)c[k]=data.get(k)===''?NaN:Number(data.get(k));return validateConfig(c)}
function labelAlgo(){
 const c=$('mode').value;const [,note,formula]=ALGORITHMS[c];
 status('algorithm-note',note);status('formula',formula);
 $('reward-note').hidden=c!=='min'||new FormData(form).get('rewardMode')==='goalPlus';
 status('reward-note','QD-Min 在經典設定收不到正獎勵，左邊 Q⁺ 會一直是 0；要觀察左右表一起更新，請選「教學：終點 +1」。');
 for(const el of form.querySelectorAll('[data-param]'))el.hidden=el.dataset.param==='d'?c!=='min':!['min','soft','hybrid'].includes(c);
}
function stop(){busy=false;epoch++}
function activate({render=true}={}){
 try{
  const c=config(),k=JSON.stringify(c);if(k===key&&session)return true;
  stop();key=k;session=drafts.get(key);
  if(!session){session=createSession(c);drafts.set(key,session)}
  cell=session.state;labelAlgo();
  status('train-status',session.stats.steps?'已切回此設定的暫存進度。':'已套用設定，尚未訓練。');
  if(render)paint();
  return true;
 }catch(e){status('train-status',e.message);return false}
}
form.addEventListener('submit',e=>e.preventDefault());
form.addEventListener('change',()=>{if(activate())paint()});
function newGrid(){
 const {w,h}=session.cfg;
 for(const v of ['q','d']){
  const g=document.createElement('div');g.className='grid';g.style.setProperty('--w',w);
  const b=[];
  for(let i=0;i<w*h;i++){
   const x=document.createElement('button');x.type='button';x.dataset.cell=i;
   x.addEventListener('click',()=>{cell=i;paintTables()});g.append(x);b.push(x);
  }
  buttons[v]=b;$(v+'-grid').replaceChildren(g);
 }
 shape=w+'×'+h;
}
function paintTables(){
 const {w,h,mode}=session.cfg,{q,D,tried,hits,board,state,last}=session;
 if(shape!==w+'×'+h)newGrid();
 const qText=v=>Math.abs(v)>=1000?v.toExponential(1):fmt(v);
 const dText=v=>mode==='min'?qText(v):Math.round(v*100)+'%';
 status('d-sub',session.dLabel+'；每格最危險方向');
 status('q-title',mode==='min'?'Q-table · 正收益':'Q-table · 任務');
 let qAbs=1,dAbs=.01;
 for(let i=0;i<q.length;i++)if(tried[i]){qAbs=Math.max(qAbs,Math.abs(q[i]));dAbs=Math.max(dAbs,Math.abs(D[i]));}
 for(let i=0;i<w*h;i++){
  const known=SELECTIONS.map((_,a)=>i*4+a).filter(k=>tried[k]>0);
  const qv=known.length?Math.max(...known.map(k=>q[k])):null;
  const dv=known.length?(mode==='min'?Math.min(...known.map(k=>D[k])):Math.max(...known.map(k=>D[k]))):null;
  const mark=i===board.start?'S':i===board.goal?'G':board.cliff.has(i)?'×':'';
  for(const type of ['q','d']){
   const b=buttons[type][i],v=type==='q'?qv:dv;
   const amount=v===null?0:Math.min(1,Math.abs(v)/(type==='q'?qAbs:dAbs));
   b.textContent=mark||(v===null?'·':type==='q'?qText(v):dText(v));
   b.title='列 '+(1+Math.floor(i/w))+'，欄 '+(i%w+1)+'，'+(v===null?'未觀測':type==='q'?qText(v):dText(v));
   b.setAttribute('aria-pressed',String(i===cell));b.setAttribute('aria-label',b.title+(i===state?'，目前位置':''));
   b.classList.toggle('active',i===cell);b.classList.toggle('agent',i===state);b.classList.toggle('hazard',board.cliff.has(i));
   if(v===null)b.style.removeProperty('--fill');
   else b.style.setProperty('--fill',type==='q'?(v>=0?`hsl(162 48% ${91-26*amount}%)`:`hsl(199 43% ${93-27*amount}%)`):`hsl(28 78% ${94-26*amount}%)`);
  }
 }
 status('cell-title',`方向明細 · 第 ${1+Math.floor(cell/w)} 列、第 ${1+cell%w} 欄`);
 status('last',last?`上一動：${SELECTIONS[last.a]}${last.actual!==last.a?'，滑向 '+SELECTIONS[last.actual]:''} · reward ${last.r}${last.fall?' · 掉崖':last.wall?' · 撞牆':last.win?' · 到終點':''}`:'尚未執行動作');
 const allowed=session.candidates(cell);
 $('cell-details').replaceChildren(...SELECTIONS.map((a,i)=>{
  const k=cell*4+i,tr=document.createElement('tr');
  const values=[a,fmt(q[k]),tried[k]?dText(D[k]):'—',fmt(tried[k]),fmt(hits[k]),fmt(session.score(k)),allowed.includes(i)?'否':'是'];
  for(const v of values){const td=document.createElement('td');td.textContent=v;tr.append(td)}return tr;
 }));
}
function paint(){
 if(!session)return;
 const {cfg:c,stats:s,episodes:e,collisions}=session;
 $('progress').max=c.budget;$('progress').value=s.steps;status('progress-label',fmt(s.steps)+' / '+fmt(c.budget));
 const m=[['已結束回合',e.length],['抵達',s.wins],['撞牆',collisions],['掉崖',s.falls],['累積獎勵',s.total]];
 $('metrics').replaceChildren(...m.map(([k,v])=>{const p=document.createElement('span'), b=document.createElement('b');b.textContent=fmt(v);p.append(k+' ',b);return p}));
 $('run').disabled=busy||s.steps>=c.budget;$('step').disabled=busy||s.steps>=c.budget;
 $('pause').disabled=!busy;$('save').disabled=busy||!s.steps||!storageOK;
 paintTables();
}
$('step').onclick=()=>{if(!activate()||session.stats.steps>=session.cfg.budget)return;session.step();cell=session.state;status('train-status',session.stats.steps>=session.cfg.budget?'訓練完成，可以儲存。':'已走 1 步。');paint()};
$('run').onclick=()=>{
 if(!activate()||busy||session.stats.steps>=session.cfg.budget)return;busy=true;const thisJob=++epoch;
 status('train-status','訓練中，可隨時暫停。');paint();
 const tick=()=>{
  if(thisJob!==epoch)return;
  const until=performance.now()+10;let k=0;
  do{session.step();k++;}while(session.stats.steps<session.cfg.budget&&k<1200&&performance.now()<until);
  if(session.stats.steps>=session.cfg.budget){busy=false;cell=session.state;status('train-status','訓練完成，可以儲存。');paint();return}
  if(performance.now()-previousPaint>120){previousPaint=performance.now();paint()}
  requestAnimationFrame(tick);
 };requestAnimationFrame(tick);
};
$('pause').onclick=()=>{stop();cell=session.state;status('train-status','已暫停。可繼續跑、單步或儲存目前進度。');paint()};
$('reset').onclick=()=>{if(!activate())return;if(session.stats.steps&&!confirm('重跑會清除這個設定的暫存進度。已儲存的紀錄不會刪除。確定重跑？'))return;stop();drafts.delete(key);key=null;activate();status('train-status','已清空暫存進度，可以重跑。')};
function refreshSaved(){
 const stack=[...saved].sort((a,b)=>b.created-a.created);
 $('saved').replaceChildren(...stack.map(r=>{
  const l=document.createElement('label'),ck=document.createElement('input'),col=document.createElement('span');
  const n=document.createElement('span'),sub=document.createElement('small');
  ck.type='checkbox';ck.checked=chosen.has(r.id);n.textContent=r.name;n.className='name';
  sub.textContent=`${ALGORITHMS[r.cfg.mode][0]} · ${MAP[r.cfg.kind]} ${r.cfg.w}×${r.cfg.h} · ${REWARD_MODES[r.cfg.rewardMode??'classic']} · seed ${r.cfg.seed} · ${fmt(r.rewards.length)} 步`;
  ck.onchange=()=>{if(ck.checked&&chosen.size>=6){ck.checked=false;status('storage-status','最多一起比較六筆。請先取消勾選一筆。');return}
   if(ck.checked)chosen.add(r.id);else chosen.delete(r.id);refreshCharts()};
  col.append(n,sub);l.append(ck,col);return l;
 }));
 if(!stack.length)status('saved','還沒有已儲存的實驗。');
 const parts=records.backupParts(stack), region=$('backup-parts');
 $('backup').hidden=!parts.length;
 region.replaceChildren(...parts.map((chunk,i)=>{
  const b=document.createElement('button');b.type='button';b.textContent=`下載 ${i+1}/${parts.length}（${chunk.length} 筆）`;
  b.onclick=()=>download(chunk,`rl-lab-backup-${i+1}-of-${parts.length}.json`);return b;
 }));
 refreshCharts();
}
function activeRecords(){return [...chosen].map(id=>saved.find(r=>r.id===id)).filter(Boolean)}
function refreshCharts(){
 const list=activeRecords(), legend=$('legend');
 $('export').disabled=!list.length;
 legend.replaceChildren(...list.map((r,i)=>{const el=document.createElement('span'), line=document.createElement('i');line.style.background=COLORS[i];el.append(line,r.name+' · '+ALGORITHMS[r.cfg.mode][0]);return el}));
 const mixed=list.some(r=>!compatible(list[0],r)||r.rewards.length!==list[0].rewards.length);
 $('condition-warning').hidden=!mixed;status('condition-warning','有些紀錄的地圖、獎勵設定、種子、訓練步數或共用參數不相同，可疊圖查看，但不能把差異只歸因於演算法。');
 for(const type of ['episode','reward']){
  const row=document.querySelector(`[data-chart="${type}"]`);
  draw($('chart-'+type),type,list,row.querySelector('[data-from]').valueAsNumber,row.querySelector('[data-to]').valueAsNumber,$('smooth').checked);
 }
}
for(const wrap of document.querySelectorAll('.range')){
 wrap.addEventListener('input',refreshCharts);wrap.querySelector('[data-clear]').onclick=()=>{wrap.querySelector('[data-from]').value=1;wrap.querySelector('[data-to]').value='';refreshCharts()};
}
$('save').onclick=async()=>{
 if(!session||busy||!session.stats.steps)return;$('save').disabled=true;
 const name=$('run-name').value.trim()||`${ALGORITHMS[session.cfg.mode][0]} · #${saved.length+1}`,r=records.snapshot(session,name);
 try{await records.save(r);saved.push(r);if(chosen.size<6)chosen.add(r.id);$('run-name').value='';refreshSaved();status('storage-status',`已儲存「${name}」。可切換演算法再跑一筆。`)}
 catch(e){status('storage-status','無法儲存：'+e.message)}
 finally{paint()}
};
function download(list,name){
 const data=new Blob([JSON.stringify(records.pack(list))],{type:'application/json'});const url=URL.createObjectURL(data),a=document.createElement('a');
 a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('export').onclick=()=>{const list=activeRecords();if(list.length)download(list,'rl-lab-selected.json')};
$('import').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{
  if(file.size>records.MAX_IMPORT_BYTES)throw Error('檔案超過 24 MB');
  const got=records.unpack(JSON.parse(await file.text())),ids=new Set(saved.map(r=>r.id));
  const list=got.filter(x=>{if(ids.has(x.id))return false;ids.add(x.id);return true});
  await records.saveAll(list);saved.push(...list);refreshSaved();status('storage-status',`匯入 ${list.length} 筆，略過 ${got.length-list.length} 筆重複紀錄。`);
 }catch(err){status('storage-status','無法匯入：'+err.message)}finally{e.target.value=''}
};
labelAlgo();activate();refreshSaved();
(async()=>{
 try{
  saved=await records.all();const ids=new Set(saved.map(r=>r.id));
  const legacy=(await records.legacyRuns().catch(()=>[])).filter(r=>!ids.has(r.id));
  if(legacy.length){await records.saveAll(legacy);saved.push(...legacy);status('storage-status',`已保留此網址下 ${legacy.length} 筆舊版紀錄。`)}
  storageOK=true;refreshSaved();paint();
 }catch(e){storageOK=false;status('storage-status','此瀏覽器無法使用本機儲存：'+e.message);paint()}
})();
