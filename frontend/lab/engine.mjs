import {boardFor,makeRun,MODES} from '../sarsa-engine.mjs';

export const ALGORITHMS = {
 q:['Q-learning','用下一格最高 Q 更新；右表只提供碰撞觀測，不影響決策。','Q ← Q + α[r + γ max Q′ − Q]'],
 sarsa:['SARSA','用下一步實際要執行的動作更新；右表只用於觀察。','Q ← Q + α[r + γ Q(s′, a′) − Q]'],
 expected:['Expected SARSA','用目前探索策略的下一步期望值；右表只用於觀察。','Q ← Q + α[r + γ Σ π(a′|s′)Q(s′,a′) − Q]'],
 double:['Double Q-learning','A、B 互相評估以減輕高估；左表顯示平均，右表仍只是危險觀測。','a* = argmax Qᵢ(s′,a);  Qᵢ ← Qᵢ + α[r + γ Qⱼ(s′, a*) − Qᵢ]'],
 min:['QD-Min','右表傳播最壞延續的負獎勵，不是撞牆機率；一般移動的 −1 也會進右表。','Q⁺ ← Q⁺ + α[max(r,0) + γ max Q⁺′ − Q⁺]\nD ← D + αᴅ[min(r,0) + γᴅ min D′ − D]\n決策分數 = Q⁺ + λD'],
 direct:['QD-ACE · Direct','觀察多次再排除；左表只在未排除的動作中選擇與更新。','D = 危險次數 / 試過次數\n排除條件：n ≥ 6 且 hits > 0.60n + 1.96√(0.24n)'],
 soft:['QD-ACE · Soft','不硬刪動作，只降低高危險動作的選擇機率。','貪婪分數 = Q − λ hits/(n+2)\n探索權重 ∝ exp(−2 hits/(n+2))'],
 hybrid:['QD-ACE · Hybrid','先用 Direct 排除；Q 明顯更高時准許回到候選清單，再用 Soft 排序。','Direct 遮罩；若原始 Q 高於最佳可用 Q + 0.25 則保留\n貪婪分數 = Q − λ hits/(n+2)'],
};
export const REWARD_MODES={classic:'經典：終點 −1',goalPlus:'教學：終點 +1'};
const A=[0,1,2,3];
export const SELECTIONS=['←','→','↑','↓'];
const prng=seed=>()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
const maxAt=(q,s,actions=A)=>Math.max(...actions.map(a=>q[4*s+a]));
const minAt=(q,s)=>Math.min(...A.map(a=>q[4*s+a]));
function best(q,s,acts,rng){const m=maxAt(q,s,acts), ks=acts.filter(a=>q[4*s+a]===m);return ks[Math.floor(rng()*ks.length)]}
export function createSession(cfg){
 const {mode,w,h,kind,epsilon,alpha,gamma,cap,seed,alphaD,gammaD,lambda,rewardMode='classic'}=cfg;
 const baseBoard=boardFor(w,h,kind);
 const board=rewardMode==='classic'?baseBoard:{...baseBoard,transition(...args){
  const e=baseBoard.transition(...args);return e.win?{...e,r:1}:e;
 }};
 const n=w*h*4, D=new Float64Array(n), tried=new Uint32Array(n), hits=new Uint32Array(n);
 const vanilla=MODES.includes(mode), old=vanilla?makeRun(board,mode,cfg):null;
 const q=old?old.q:new Float64Array(n), qa=new Float64Array(n), qb=new Float64Array(n);
 const rng=prng(seed), erng=prng(seed^0xabc743af), drng=prng(seed^0x27bd19a3);
 const r=old?old.rewards:[], ep=old?old.episodes:[], stats=old?old.stats:{steps:0,wins:0,falls:0,timeouts:0,total:0};
 let s=board.start, last=null, steps=0, falls=0, epR=0, collisions=0;
 const qaMode=mode==='double', minMode=mode==='min', ace=['direct','soft','hybrid'].includes(mode), soft=mode==='soft'||mode==='hybrid';
 const smooth=i=>hits[i]/(tried[i]+2);
 const reject=i=>tried[i]>=6&&hits[i]>.6*tried[i]+1.96*Math.sqrt(.24*tried[i]);
 function candidates(state){
  if(!['direct','hybrid'].includes(mode))return A;
  const k=4*state, good=A.filter(a=>!reject(k+a));
  if(!good.length)return A;
  if(mode==='hybrid'){const m=maxAt(q,state,good);return A.filter(a=>!reject(k+a)||q[k+a]>m+.25)}
  return good;
 }
 function score(i){return minMode?q[i]+lambda*D[i]:soft?q[i]-lambda*smooth(i):q[i]}
 function choose(state){
  const k=4*state, list=candidates(state), explore=rng()<epsilon, u=rng();
  if(explore){
   if(!soft)return list[Math.floor(list.length*u)];
   const weights=list.map(a=>Math.exp(-2*smooth(k+a)));
   let sum=weights.reduce((a,b)=>a+b,0)*u;
   for(let i=0;i<list.length;i++){sum-=weights[i];if(sum<=0)return list[i]}
   return list.at(-1);
  }
  const top=Math.max(...list.map(a=>score(k+a))), ties=list.filter(a=>score(k+a)===top);
  return ties[Math.floor(ties.length*u)];
 }
 function observe(from,e){
  const i=4*from+e.a, wall=!e.fall&&!e.win&&e.next===from;
  tried[i]++;hits[i]+=+(wall||e.fall);
  if(!minMode)D[i]=hits[i]/tried[i];
  collisions+=+wall;
  return {i,wall};
 }
 function step(){
  if(old){const e=old.step();const {wall}=observe(e.from,e);return last={...e,wall}}
  const a=choose(s), e=board.transition(s,a,erng(),erng()), from=s;
  const {i,wall}=observe(s,{...e,a});
  steps++;falls+=+e.fall;epR+=e.r;stats.steps++;stats.falls+=+e.fall;stats.total+=e.r;r.push(e.r);
  const done=e.win||steps>=cap;
  if(qaMode){
   const [left,right]=drng()<.5?[qa,qb]:[qb,qa];
   const next=done?0:right[4*e.next+best(left,e.next,A,drng)];
   left[i]+=alpha*(e.r+gamma*next-left[i]);q[i]=(qa[i]+qb[i])/2;
  }else if(minMode){
   q[i]+=alpha*(Math.max(e.r,0)+(done?0:gamma*maxAt(q,e.next))-q[i]);
   D[i]+=alphaD*(Math.min(e.r,0)+(done?0:gammaD*minAt(D,e.next))-D[i]);
  }else{
   q[i]+=alpha*(e.r+(done?0:gamma*maxAt(q,e.next,candidates(e.next)))-q[i]);
  }
  if(done){stats.wins+=+e.win;stats.timeouts+=+!e.win;ep.push({steps,falls,reward:epR,win:e.win});steps=falls=epR=0;s=board.start}
  else s=e.next;
  return last={...e,from,a,wall,done};
 }
 return {cfg,board,q,D,tried,hits,stats,rewards:r,episodes:ep,step,score,candidates,get collisions(){return collisions},get state(){return old?old.state:s},get last(){return last},
 dLabel:minMode?'折扣負收益':ace?'危險事件比例（用於決策）':'危險事件比例（僅觀察）'};
}
const MAX=50000;
export function validateConfig(x){
 for(const [k,lo,hi] of [['w',3,40],['h',3,40],['cap',10,2000],['seed',0,4294967295],['budget',1,MAX],['alpha',.01,1],['gamma',0,1],['epsilon',0,1],['alphaD',.01,1],['gammaD',0,1],['lambda',0,20]]){
  if(!Number.isFinite(x[k])||x[k]<lo||x[k]>hi||(['w','h','cap','seed','budget'].includes(k)&&!Number.isInteger(x[k])))throw Error('設定數值超出範圍：'+k);
 }
 if(!Object.hasOwn(REWARD_MODES,x.rewardMode??'classic'))throw Error('獎勵模式無效');
 if(!Object.hasOwn(ALGORITHMS,x.mode)||!['cliff','slip','grid'].includes(x.kind))throw Error('演算法或地圖無效');
 return x;
}
export const MAX_STEPS=MAX;
export function series(run,kind){return kind==='episode'?run.episodes.map(e=>e.steps):run.rewards}
export function compatible(r,s){return (r.cfg.rewardMode??'classic')===(s.cfg.rewardMode??'classic')&&['w','h','kind','seed','epsilon','alpha','gamma','cap','budget'].every(k=>r.cfg[k]===s.cfg[k])}

