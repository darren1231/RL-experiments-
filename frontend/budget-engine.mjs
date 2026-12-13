import {createDual} from './dual-engine.mjs';
export const H=200,L=10,GAM=.95,F=-1,G=-2;
const AS=[0,1,2,3], dirs=[[-1,0],[1,0],[0,-1],[0,1]];
const gen=z=>()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return z/4294967296};
function envFor(board){
  const wall=new Set(board.walls),S=board.w*board.h,{w,h,goal}=board;
  const next=(s,a)=>{const [dx,dy]=dirs[a],x=s%w+dx,y=Math.floor(s/w)+dy,j=y*w+x;return x<0||x>=w||y<0||y>=h||wall.has(j)?F:j===goal?G:j};
  return {next,S};
}
const zero={r:0,v:0,a:0,m:[]};
function planner(P,S){
  const dp=[Array(S*(L+1)).fill(zero)];
  for(let h=1;h<=H;h++){
    const old=dp[h-1], row=Array(S*(L+1));
    for(let s=0;s<S;s++){
      const candidates=[];
      for(const a of AS){
        candidates.push(...actionFrontier(P, old, s, a));
      }
      for(const e of candidates){
        const bin=Math.max(0,Math.min(L,Math.ceil(e.r*L-1e-10)));
        const idx=s*(L+1)+bin, x=row[idx];
        if(!x||e.v>x.v+1e-12||(Math.abs(e.v-x.v)<1e-12&&e.r<x.r-1e-12))row[idx]=e;
      }
      let best;
      for(let b=0;b<=L;b++){
        const idx=s*(L+1)+b,e=row[idx];
        if(e&&(!best||e.v>best.v+1e-12||(Math.abs(e.v-best.v)<1e-12&&e.r<best.r-1e-12)))best=e;
        row[idx]=best;
      }
    }dp.push(row);
  }
  return dp;
}
const greedy=(q,s)=>{const k=4*s,max=Math.max(...q.subarray(k,k+4));return AS.filter(a=>q[k+a]===max)};
function pick(dp,h,s,b){
  const row=dp[h],off=s*(L+1);
  // If the empirical model says this budget cannot be met, fall back to its lowest feasible bin.
  return row[off+b]??row.slice(off,off+L+1).find(Boolean);
}
function allocate(sel,j,b){return sel?.m?.find(x=>x[0]===j)?.[1]??b}
function actionFrontier(P,old,s,a){
        let r=0,v=0;const succ=[];
        for(const [j,p] of P[4*s+a]){if(j===F)r+=p;else if(j===G)v+=p;else succ.push([j,p])}
        let cur=[{r,v,a,m:[]}];
        for(const [j,p] of succ){
          const ys=[];let last;
          for(let b=0;b<=L;b++){
            const e=old[j*(L+1)+b]; if(e&&e!==last){ys.push([e,b]);last=e;}
          }
          const all=[];for(const x of cur)for(const [y,b] of ys)all.push({r:x.r+p*y.r,v:x.v+GAM*p*y.v,a,m:[...x.m,[j,b]]});
          all.sort((x,y)=>x.r-y.r||y.v-x.v);
          cur=[];let top=-1;
          for(const e of all)if(e.v>top+1e-12){cur.push(e);top=e.v;}
        }
  return cur;
}
export function createViewer(board,mode='risk',seed=1947,eps=.1,rootBudget=2){
  const env=envFor(board),{S}=env, rand=gen(seed),noise=gen(seed^0xabc743af);
  const classic=mode==='q'?createDual(board,seed,{epsilon:eps,maxSteps:H}):null;
  const budget=mode==='plan'?L:rootBudget;
  const n=classic?.lab.n??new Uint32Array(S*4);
  const counts=Array.from({length:S*4},()=>new Map());
  const totals={steps:0,crash:0,win:0,timeout:0};
  let dirty=true,dp,P,pn,s=board.start,h=H,b=budget,last=null,modelStep=0;
  function fresh(){
    if(classic||!dirty)return;
    pn=Uint32Array.from(n);
    P=counts.map((m,i)=>n[i]?[...m].map(([j,c])=>[j,c/n[i]]):[[G,1]]);
    dp=planner(P,S);dirty=false;modelStep=totals.steps;
  }
  function step(){
    if(classic){
      const e=classic.step();totals.steps++;totals.crash+=+(e.outcome==='crash');totals.win+=+(e.outcome==='win');totals.timeout+=+(e.outcome==='timeout');
      s=classic.lab.state;
      h=e.outcome==='move'?h-1:H;
      last={...e,explore:e.type==='explore'};return last;
    }
    if(totals.steps%50===0){fresh();b=budget;}
    const d=rand(),u=rand(),sel=pick(dp,h,s,b),explore=d<eps;
    const fallback=!dp[h][s*(L+1)+b], a=explore?Math.floor(4*u):sel.a;
    const die=noise(),random=noise(),actual=die<board.slip?Math.floor(4*random):a;
    const j=env.next(s,actual),i=4*s+a; ++n[i]; --h;
    const m=counts[i],old=m.get(j)??0;m.set(j,old+1);dirty||=n[i]===1||old!==n[i]-1;
    totals.steps++;
    const outcome=j===F?'crash':j===G?'win':!h?'timeout':'move';
    last={from:s,next:j,a,actual,outcome,explore,fallback,recommended:sel.a,unknown:pn[i]===0,beforeBudget:b};
    if(outcome!=='move'){totals[outcome]++;s=board.start;h=H;b=budget;}
    else{b=a===sel.a?allocate(sel,j,b):b;s=j;}
    return last;
  }
  function view(s0){
    if(classic){
      const k=s0*4, q=classic.lab.q,c=classic.cost;const best=greedy(q,s0);
      return {a:best[0],v:q[k+best[0]],r:c[k+best[0]],unknown:!n[k+best[0]],fallback:false};
    }
    const e=pick(dp,h,s0,b);
    return {...e,unknown:!pn[s0*4+e.a],fallback:!dp[h][s0*(L+1)+b]};
  }
  function inspect(s0,a){
    if(classic){const i=4*s0+a;return {a,v:classic.lab.q[i],r:classic.cost[i],n:n[i],unknown:!n[i],ok:true};}
    const i=s0*4+a, options=actionFrontier(P,dp[h-1],s0,a);
    const byValue=(x,y)=>y.v-x.v||x.r-y.r;
    const feasible=options.filter(x=>x.r<=b/L+1e-10).sort(byValue);
    const chosen=view(s0), selected=chosen.a===a;
    const e=selected?chosen:(feasible[0]??options.sort((x,y)=>x.r-y.r||byValue(x,y))[0]);
    return {...e,n:n[i],modelN:pn[i],unknown:!pn[i],ok:feasible.length>0, branches:P[i].map(([j,p])=>{
      if(j===F)return {j,p,budget:null,r:p,v:0};
      if(j===G)return {j,p,budget:null,r:0,v:p};
      const bb=allocate(e,j,b), entry=dp[h-1][j*(L+1)+bb];
      return {j,p,budget:bb,childR:entry.r,childV:entry.v,r:p*entry.r,v:GAM*p*entry.v};
    })};
  }
  fresh();
  return {step,view,inspect,n,totals,get s(){return s},get h(){return h},get b(){return b},get last(){return last},get modelStep(){return modelStep}};
}
