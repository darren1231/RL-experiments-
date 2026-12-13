export const MODES=['q','sarsa','expected'], DIRS=[[-1,0],[1,0],[0,-1],[0,1]], A=[0,1,2,3];
const rng=seed=>()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
export function boardFor(w,h,kind='cliff'){
 if(!Number.isInteger(w)||!Number.isInteger(h)||w<3||h<3||w>40||h>40)throw RangeError('寬、高須為 3 到 40 的整數');
 if(!['cliff','slip','grid'].includes(kind))throw RangeError('未知地圖');
 const start=kind==='grid'?0:w*(h-1),goal=w*h-1,cliff=new Set(kind==='grid'?[]:Array.from({length:w-2},(_,i)=>start+i+1));
 function transition(s,a,slipDie=1,randomMove=0){
  const actual=kind==='slip'&&slipDie<.15?Math.floor(4*randomMove):a;
  const [dx,dy]=DIRS[actual],x=s%w+dx,y=Math.floor(s/w)+dy;
  const next=x<0||y<0||x>=w||y>=h?s:y*w+x;
  if(cliff.has(next))return {next:start,r:-100,fall:true,win:false,actual};
  return {next,r:-1,fall:false,win:next===goal,actual};
 }
 return {w,h,kind,start,goal,cliff,transition,minSteps:kind==='grid'?w+h-2:w+1};
}
export function backup(mode,next,epsilon,nextA){
 const max=Math.max(...next);
 if(mode==='q')return max;
 if(mode==='sarsa')return next[nextA];
 return (1-epsilon)*max+epsilon*next.reduce((a,b)=>a+b,0)/next.length;
}
function choose(q,s,epsilon,rnd){
 const k=s*4, hi=Math.max(q[k],q[k+1],q[k+2],q[k+3]), tied=A.filter(a=>q[k+a]===hi);
 const explore=rnd()<epsilon,u=rnd();
 return explore?Math.floor(4*u):tied[Math.floor(tied.length*u)];
}
export function makeRun(board,mode,{seed=1947,epsilon=.1,alpha=.5,gamma=1,cap=500,actionsRng}={}){
 if(!MODES.includes(mode))throw Error('未知算法');
 const rand=actionsRng??rng(seed),env=rng(seed^0xabc743af),q=new Float64Array(board.w*board.h*4);
 const rewards=[], episodes=[], stats={steps:0,wins:0,falls:0,timeouts:0,total:0};
 let s=board.start,a=null,epSteps=0,epFalls=0,epReturn=0,last=null;
 function step(){
  if(a===null)a=choose(q,s,epsilon,rand);
  const action=a,from=s,key=s*4+action,e=board.transition(s,action,env(),env());
  epSteps++;epFalls+=+e.fall;epReturn+=e.r;
  stats.steps++;stats.falls+=+e.fall;stats.total+=e.r;rewards.push(e.r);
  const done=e.win||epSteps>=cap;
  // On-policy SARSA selects A′ before this update and actually executes it on the next turn.
  const nextA=!done&&mode==='sarsa'?choose(q,e.next,epsilon,rand):null;
  const target=e.r+(done?0:gamma*backup(mode,q.subarray(e.next*4,e.next*4+4),epsilon,nextA));
  q[key]+=alpha*(target-q[key]);last={...e,a:action,from,done,nextA,target};
  if(done){
   stats.wins+=+e.win;stats.timeouts+=+!e.win;
   episodes.push({steps:epSteps,falls:epFalls,reward:epReturn,win:e.win});
   epSteps=epFalls=epReturn=0;s=board.start;a=null;
  }else{s=e.next;a=nextA;}
  return last;
 }
 return {q,rewards,episodes,stats,mode,step,get state(){return s},get last(){return last}};
}
