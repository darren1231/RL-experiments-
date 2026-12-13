import { createLab } from './guard-engine.mjs';
export function expectedCost(q, c, state, epsilon) {
  const off=4*state, max=Math.max(q[off],q[off+1],q[off+2],q[off+3]);
  let all=0, sum=0, ties=0;
  for(let i=off;i<off+4;i++){
    all+=c[i];
    if(q[i]===max){sum+=c[i];ties++;}
  }
  return epsilon*all/4+(1-epsilon)*sum/ties;
}
export function createDual(board, seed=1947, {epsilon=.1, gammaCost=.95, ...options}={}){
  const lab=createLab(board,'q',seed,{...options,epsilon});
  const cost=new Float64Array(lab.q.length);
  const crashReward=options.crashReward??-10;
  function step(){
    const e=lab.step(), i=e.from*4+e.a;
    const target=e.outcome==='crash'?crashReward:e.outcome==='move'?gammaCost*expectedCost(lab.q,cost,e.next,epsilon):0;
    cost[i]+=.9/lab.n[i]**.65*(target-cost[i]);
    return e;
  }
  return {lab,cost,step};
}
