const STORE='runs';
let opening;
function open(){
 if(!opening)opening=new Promise((resolve,reject)=>{
  const r=indexedDB.open('sarsa-lab-experiments',1);
  r.onupgradeneeded=()=>r.result.createObjectStore(STORE,{keyPath:'id'});
  r.onsuccess=()=>resolve(r.result);
  r.onerror=()=>reject(r.error);
  r.onblocked=()=>reject(Error('儲存空間暫時被其他分頁占用'));
 });
 return opening;
}
async function transaction(mode,work){
 const db=await open();
 return new Promise((resolve,reject)=>{
  const t=db.transaction(STORE,mode);
  let query;
  try{query=work(t.objectStore(STORE));}catch(e){t.abort();reject(e);return;}
  t.oncomplete=()=>resolve(query?.result);
  t.onerror=()=>reject(t.error);
  t.onabort=()=>reject(t.error??Error('交易中止'));
 });
}
export const saveRun=r=>transaction('readwrite',s=>s.add(r));
export const loadRuns=()=>transaction('readonly',s=>s.getAll());
const inRange=(x,a,b)=>Number.isFinite(x)&&x>=a&&x<=b;
export function parseRuns(data){
 if(data?.schema!=='sarsa-lab-experiments-v1'||!Array.isArray(data.runs)||data.runs.length>500)throw Error('不是支援的紀錄格式');
 for(const r of data.runs){
  const p=r?.cfg;
  if(typeof r?.id!=='string'||r.id.length>100||typeof r.name!=='string'||r.name.length>80||!Number.isFinite(r.created)||
    !p||!['q','sarsa','expected'].includes(p.mode)||!['grid','cliff','slip'].includes(p.kind)||
    ![p.w,p.h].every(n=>Number.isInteger(n)&&inRange(n,3,40))||!inRange(p.alpha,.01,1)||!inRange(p.gamma,0,1)||!inRange(p.epsilon,0,1)||
    !Number.isInteger(p.seed)||!inRange(p.seed,0,4294967295)||!Number.isInteger(p.cap)||!inRange(p.cap,10,2000)||
    !Array.isArray(r.rewards)||!r.rewards.length||r.rewards.length>50000||!r.rewards.every(x=>x===-1||x===-100)||
    !Array.isArray(r.episodes)||r.episodes.length>r.rewards.length||
    !r.episodes.every(e=>e&&Number.isInteger(e.steps)&&inRange(e.steps,1,p.cap)&&Number.isInteger(e.falls)&&inRange(e.falls,0,e.steps)&&typeof e.win==='boolean')||
    r.episodes.reduce((n,e)=>n+e.steps,0)>r.rewards.length)throw Error('檔案含無效實驗紀錄');
 }
 return data.runs;
}
export const importRuns=items=>transaction('readwrite',store=>{
 const req=store.getAllKeys();
 req.onsuccess=()=>{
  const ids=new Set(req.result);
  for(const r of items)if(!ids.has(r.id)){store.add(r);ids.add(r.id);}
 };
});
