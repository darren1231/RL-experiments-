import test from 'node:test';
import assert from 'node:assert/strict';
import {ALGORITHMS,createSession,validateConfig,compatible} from '../frontend/lab/engine.mjs';
import {snapshot,pack,unpack,backupParts,MAX_IMPORT_BYTES} from '../frontend/lab/records.mjs';
import {extrema,average} from '../frontend/lab/chart.mjs';
import {boardFor,makeRun} from '../frontend/sarsa-engine.mjs';
const config={w:10,h:10,kind:'slip',mode:'q',epsilon:.1,alpha:.5,gamma:.98,cap:500,seed:1947,budget:2000,alphaD:.1,gammaD:.5,lambda:1};
test('eight algorithms reproducible; observed counts match training steps',()=>{
 for(const mode of Object.keys(ALGORITHMS)){
  const cfg=validateConfig({...config,mode}), one=createSession(cfg),two=createSession(cfg);
  for(let i=0;i<cfg.budget;i++)assert.deepEqual(one.step(),two.step());
  assert.equal(one.tried.reduce((s,x)=>s+x,0),cfg.budget);
  assert.equal(one.hits.reduce((s,x)=>s+x,0),one.stats.falls+one.collisions);
  assert.deepEqual(one.q,two.q);assert.deepEqual(one.D,two.D);
  assert.ok(one.episodes.reduce((s,e)=>s+e.steps,0)<=cfg.budget);
  assert.ok(one.D.every(x=>Number.isFinite(x)&&(mode==='min'?x<=0:x>=0&&x<=1)));
 }
});
test('original Q / SARSA / Expected SARSA retained bit for bit',()=>{
 for(const mode of ['q','sarsa','expected']){
  const cfg={...config,mode}, actual=createSession(cfg), reference=makeRun(boardFor(cfg.w,cfg.h,cfg.kind),mode,cfg);
  for(let i=0;i<2000;i++)assert.deepEqual({...reference.step(),wall:actual.step().wall},actual.last);
  assert.deepEqual(actual.q,reference.q);assert.deepEqual(actual.episodes,reference.episodes);
 }
});
test('Direct mask requires multiple observations; hybrid can recover highly valued action',()=>{
 for(const mode of ['direct','hybrid']){
  const s=createSession({...config,mode}), k=s.state*4, a=s.state;
  s.tried[k]=1;s.hits[k]=1;assert.ok(s.candidates(a).includes(0));
  s.tried[k]=6;s.hits[k]=6;assert.ok(!s.candidates(a).includes(0));
  s.q[k]=10;assert.equal(s.candidates(a).includes(0),mode==='hybrid');
 }
});
test('saved A/B copies retain separate histories; JSON round trip',()=>{
 const a=createSession(config), b=createSession({...config,mode:'direct'});
 for(let i=0;i<150;i++){a.step();b.step()}
 const records=[snapshot(a,'A', {id:'a'}),snapshot(b,'B',{id:'b'})];
 assert.ok(compatible(...records));
 a.step();assert.equal(records[0].rewards.length,150);
 assert.deepEqual(unpack(JSON.parse(JSON.stringify(pack(records)))),records);
 assert.throws(()=>unpack(pack([{...records[0],rewards:[-800]}])));
 assert.throws(()=>validateConfig({...config,w:41}));
});
test('bounded chart preserves penalty spikes and safe range',()=>{
 const data=Array(4000).fill(-1);data[1348]=-100;
 const pts=extrema(data,1000,1450,30);
 assert.ok(pts.every(([i])=>i>=1000&&i<=1450));
 assert.ok(pts.some(([i,v])=>i===1349&&v===-100));
 assert.deepEqual(average([1,2,3],2),[1,1.5,2.5]);
});

test('workbench interaction wiring: run/save A, switch and save B, overlay and zoom',async()=>{
 class Node{
  constructor(){this.children=[];this.style={setProperty(){},removeProperty(){}};this.classList={toggle(){}};this.dataset={};this.value='';this.checked=false;this.events={};this.attrs={}}
  append(...x){this.children.push(...x)}
  replaceChildren(...x){this.children=x}
  addEventListener(name,f){this.events[name]=f}
  setAttribute(k,v){this.attrs[k]=v}
  get valueAsNumber(){return this.value===''?NaN:+this.value}
 }
 const defaults={mode:'q',kind:'cliff',w:'5',h:'5',cap:'100',seed:'1947',budget:'500',alpha:'.5',gamma:'.98',epsilon:'.1',alphaD:'.1',gammaD:'.5',lambda:'1'};
 const map=new Map(), get=id=>{if(!map.has(id))map.set(id,new Node());return map.get(id)};
 get('mode').value='q';get('settings').querySelectorAll=()=>[];
 const ranges=Object.fromEntries(['episode','reward'].map(k=>{const e=new Node(), fields=Object.fromEntries(['from','to','clear'].map(x=>[x,new Node()]));fields.from.value='1';e.querySelector=s=>fields[s.match(/data-(.*)\]/)[1]];return[k,e]}));
 globalThis.document={getElementById:get,createElement:()=>new Node(),createElementNS:(_,name)=>Object.assign(new Node(),{tag:name}),querySelectorAll:()=>Object.values(ranges),querySelector:s=>ranges[s.includes('episode')?'episode':'reward']};
 globalThis.Option=class extends Node{constructor(text,value){super();this.textContent=text;this.value=value}};
 globalThis.FormData=class{get(k){return k==='mode'?get('mode').value:defaults[k]}};
 globalThis.requestAnimationFrame=f=>setImmediate(f);
 const databases=new Map();
 globalThis.indexedDB={open(name){
  const q={}; if(!databases.has(name))databases.set(name,new Map());const store=databases.get(name);
  q.result={transaction(){const tx={};tx.objectStore=()=>({
   getAll(){const out={result:structuredClone([...store.values()])};setImmediate(()=>tx.oncomplete());return out},
   add(r){store.set(r.id,structuredClone(r));setImmediate(()=>tx.oncomplete());return {}},
   put(r){store.set(r.id,structuredClone(r));setImmediate(()=>tx.oncomplete());return {}},
   });return tx}};setImmediate(()=>q.onsuccess());return q}};
 await import('../frontend/lab/main.mjs');
 const tick=()=>new Promise(resolve=>setImmediate(resolve));
 async function until(f){for(let i=0;i<50&&!f();i++)await tick();assert.ok(f())}
 await until(()=>get('storage-status').textContent===undefined||!get('run').disabled);
 for(const [name,mode] of [['A','q'],['B','direct']]){
  get('mode').value=mode;get('settings').events.change();
  get('run').onclick();await until(()=>get('train-status').textContent==='訓練完成，可以儲存。');
  get('run-name').value=name;
  await get('save').onclick();
  assert.ok(get('storage-status').textContent.includes(name));
 }
 assert.equal(databases.get('rl-lab-workbench').size,2);
 assert.equal(get('legend').children.length,2);
 for(const id of ['chart-episode','chart-reward'])assert.equal(get(id).children[0].children.filter(n=>n.tag==='polyline').length,2);
 ranges.episode.querySelector('[data-from]').value='2';ranges.episode.querySelector('[data-to]').value='3';ranges.episode.events.input();
 assert.equal(get('chart-episode').children[0].tag,'svg');
 const button=get('d-grid').children[0].children[2];button.events.click();
 assert.match(get('cell-title').textContent,/第 1 列、第 3 欄/);
 assert.equal(get('cell-details').children.length,4);
});

test('QD-Min preserves classic zero Q+; +1 goal propagates and round trips',()=>{
 const base={...config,w:5,h:5,kind:'grid',mode:'min',budget:5000};
 const classic=createSession({...base,rewardMode:'classic'}), teaching=createSession({...base,rewardMode:'goalPlus'});
 for(let i=0;i<5000;i++){classic.step();teaching.step()}
 assert.ok(classic.stats.wins>0&&teaching.stats.wins>0);
 assert.ok(classic.q.every(x=>x===0));
 assert.ok(teaching.q.some(x=>x>0)&&teaching.D.some(x=>x<0));
 const a=snapshot(classic,'classic',{id:'classic'}),b=snapshot(teaching,'teaching',{id:'teaching'});
 assert.ok(!compatible(a,b));
 assert.deepEqual(unpack(JSON.parse(JSON.stringify(pack([a,b])))),[a,b]);
 console.log('QD-Min check:',classic.q.filter(x=>x!==0).length,teaching.q.filter(x=>x!==0).length,'nonzero Q entries');
});
test('21 maximum-length runs are exported in restorable batches',()=>{
 const template={id:'',name:'backup',created:1,cfg:{...config,budget:50000},rewards:Array(50000).fill(-1),episodes:[],stats:{collisions:0}};
 const sample=Array.from({length:21},(_,i)=>({...template,id:'b'+i}));
 assert.throws(()=>unpack(pack(sample)),/太大/);
 const chunks=backupParts(sample);
 assert.deepEqual(chunks.map(x=>x.length),[20,1]);
 assert.deepEqual(chunks.flatMap(chunk=>{
  const str=JSON.stringify(pack(chunk));assert.ok(new Blob([str]).size<=MAX_IMPORT_BYTES);
  return unpack(JSON.parse(str)).map(v=>v.id);
 }),sample.map(x=>x.id));
});
