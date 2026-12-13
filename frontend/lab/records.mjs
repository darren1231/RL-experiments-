import {ALGORITHMS,validateConfig,MAX_STEPS} from './engine.mjs';
import {loadRuns,parseRuns} from '../run-storage.mjs';
const schema='rl-lab-v2', storeName='runs';
let opening;
function db(){return opening??=new Promise((resolve,reject)=>{
 const q=indexedDB.open('rl-lab-workbench',1);
 q.onupgradeneeded=()=>q.result.createObjectStore(storeName,{keyPath:'id'});
 q.onsuccess=()=>resolve(q.result);q.onerror=()=>reject(q.error);q.onblocked=()=>reject(Error('儲存空間被其他分頁使用'));
})}
async function tx(mode,work){const base=await db();return new Promise((ok,bad)=>{
 const t=base.transaction(storeName,mode),q=work(t.objectStore(storeName));t.oncomplete=()=>ok(q?.result);
 t.onerror=()=>bad(t.error);t.onabort=()=>bad(t.error??Error('儲存已中止'));
})}
export const all=()=>tx('readonly',s=>s.getAll());
export const save=r=>tx('readwrite',s=>s.add(r));
export const saveAll=items=>tx('readwrite',s=>{for(const r of items)s.put(r)});
export const pack=runs=>({schema,runs});
export function snapshot(session,name,{id,created=Date.now()}={}){
 const {cfg,rewards,episodes,stats,collisions}=session;
 return {cfg:{...cfg},id:id??crypto.randomUUID(),name,created,rewards:rewards.slice(),episodes:episodes.map(x=>({...x})),stats:{...stats,collisions}};
}
function adapt(legacy){return legacy.map(({id,name,created,cfg,rewards,episodes})=>{
 const key='legacy:'+id;
 return {id:key,name,created,cfg:{alphaD:.1,gammaD:.5,lambda:1,budget:rewards.length,...cfg},rewards,episodes:episodes.map(e=>({...e,reward:-e.steps-99*e.falls})),
 stats:{steps:rewards.length,total:rewards.reduce((a,b)=>a+b,0),wins:episodes.filter(x=>x.win).length,falls:rewards.filter(x=>x===-100).length,collisions:null,timeouts:episodes.filter(x=>!x.win).length}};
})}
export async function legacyRuns(){return adapt(await loadRuns())}
export function unpack(data){
 if(data?.schema==='sarsa-lab-experiments-v1')return adapt(parseRuns(data));
 if(data?.schema!==schema||!Array.isArray(data.runs)||data.runs.length>500)throw Error('無法辨識這份實驗 JSON');
 if(data.runs.reduce((n,r)=>n+(r?.rewards?.length??0),0)>1_000_000)throw Error('實驗檔案太大，請分批匯入');
 return data.runs.map(r=>{
  if(typeof r?.id!=='string'||r.id.length>160||!r.id||typeof r.name!=='string'||r.name.length>80||!Number.isFinite(r.created)||!r.cfg||!Object.hasOwn(ALGORITHMS,r.cfg.mode))throw Error('紀錄資料無效');
  validateConfig(r.cfg);
  if(!Array.isArray(r.rewards)||!r.rewards.length||r.rewards.length>MAX_STEPS||r.rewards.length>r.cfg.budget||!r.rewards.every(n=>n===-1||n===-100)||!Array.isArray(r.episodes)||r.episodes.length>r.rewards.length||
   !r.episodes.every(e=>e&&Number.isInteger(e.steps)&&e.steps>=1&&e.steps<=r.cfg.cap&&Number.isInteger(e.falls)&&e.falls>=0&&e.falls<=e.steps&&typeof e.win==='boolean')||
   r.episodes.reduce((n,e)=>n+e.steps,0)>r.rewards.length)throw Error('紀錄包含無效的訓練數據');
  return {id:r.id,name:r.name,created:r.created,cfg:{...r.cfg},rewards:r.rewards.slice(),episodes:r.episodes.map(e=>({steps:e.steps,falls:e.falls,win:e.win,reward:-e.steps-99*e.falls})),stats:{steps:r.rewards.length,wins:r.episodes.filter(e=>e.win).length,timeouts:r.episodes.filter(e=>!e.win).length,total:r.rewards.reduce((s,v)=>s+v,0),falls:r.rewards.filter(x=>x===-100).length,collisions:Number.isInteger(r.stats?.collisions)&&r.stats.collisions>=0&&r.stats.collisions<=r.rewards.length?r.stats.collisions:null}};
 });
}
