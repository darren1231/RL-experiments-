export const boards={
  grid:{w:5,h:5,start:0,goal:24,walls:[],slip:0},
  cliff:{w:8,h:5,start:32,goal:39,walls:[33,34,35,36,37,38],slip:0},
  slip:{w:8,h:5,start:32,goal:39,walls:[33,34,35,36,37,38],slip:.15}
};
const AS=[0,1,2,3], DIRS=[[-1,0],[1,0],[0,-1],[0,1]];
export const defaults=Object.freeze({alpha:.9,alphaPower:.65,gamma:.95,goalReward:1,crashReward:-10,moveReward:0,maxSteps:200,horizon:5,riskAlpha:1,riskPower:1,epsilon:.1,uniform:.2,beta:4,stallSteps:6,boost:.25,minSamples:4,pseudo:1,oneLimit:.2,margin:.25,visitPower:2});
function generator(z){return ()=>{z=(Math.imul(z,1664525)+1013904223)>>>0;return z/4294967296}}
function sample(actions,weights,u){
  const target=weights.reduce((a,b)=>a+b,0)*u;let cumulative=0;
  for(let i=0;i<actions.length;i++){cumulative+=weights[i];if(target<cumulative)return actions[i];}
  return actions.at(-1);
}
export function createLab(board,mode='guard',seed=1947,options={}){
  const p={...defaults,...options},H=p.horizon;
  const {w,h,start,goal,slip}=board, walls=new Set(board.walls);
  const rand=generator(seed), env=generator(seed^0xabc743af),size=w*h*4;
  const q=new Float64Array(size), n=new Uint32Array(size), ep=new Uint16Array(size);
  const risk=Array.from({length:H+1},()=>new Float64Array(size)), seen=new Uint8Array(w*h);
  const stats={steps:0,reward:0,crash:0,win:0,timeout:0,reversal:0,guard:0};
  let state=start, prior=-1, length=0, stall=0, last=null,lastGuard=null;
  seen[start]=1;
  function step(){
    const from=state,k=4*state, useRisk=mode!=='q';
    const max=Math.max(q[k],q[k+1],q[k+2],q[k+3]);
    const tied=AS.filter(a=>q[k+a]===max);
    const bestRisk=useRisk?Math.min(...tied.map(a=>risk[H][k+a])):0;
    const best=useRisk?tied.filter(a=>risk[H][k+a]===bestRisk):tied;
    const d=rand(),u=rand(), before=stall;
    let a,nominal=null, candidates=[],type='greedy';
    if(d<p.epsilon){
      type='explore';
      if(!useRisk)a=Math.floor(4*u);
      else{
        const w=AS.map(a=>Math.exp(-p.beta*risk[H][k+a])), sum=w.reduce((a,b)=>a+b,0);
        a=sample(AS,w.map(v=>p.uniform/4+(1-p.uniform)*v/sum),u);
      }
    }else{
      a=best[Math.floor(u*best.length)];nominal=a;
      if(mode==='guard'&&stall>=p.stallSteps&&d<p.epsilon+p.boost){
        candidates=AS.filter(j=>j!==a&&n[k+j]>=p.minSamples&&(risk[1][k+j]*n[k+j]+p.pseudo)/(n[k+j]+p.pseudo)<=p.oneLimit&&risk[H][k+j]<=bestRisk+p.margin&&ep[k+j]<ep[k+a]);
        if(candidates.length){
          a=sample(candidates,candidates.map(j=>Math.exp(-p.beta*risk[H][k+j])/(1+ep[k+j])**p.visitPower),u);
          type='guard';
        }
      }
    }
    const slipDie=env(), randomMove=env(), actual=slipDie<slip?Math.floor(4*randomMove):a;
    const [dx,dy]=DIRS[actual], x=from%w+dx,y=Math.floor(from/w)+dy,next=y*w+x,t=next*4;
    const crash=x<0||x>=w||y<0||y>=h||walls.has(next),win=!crash&&next===goal;
    const timeout=++length===p.maxSteps&&!crash&&!win, done=crash||win||timeout;
    const r=crash?p.crashReward:win?p.goalReward:p.moveReward,back=!crash&&!win&&next===prior;
    stats.steps++;stats.reward+=r;stats.crash+=+crash;stats.win+=+win;stats.timeout+=+timeout;stats.reversal+=+back;stats.guard+=+(type==='guard');
    const key=k+a,count=++n[key];ep[key]++;
    const target=r+(done?0:p.gamma*Math.max(q[t],q[t+1],q[t+2],q[t+3]));
    q[key]+=p.alpha/count**p.alphaPower*(target-q[key]);
    if(useRisk)for(let m=H;m>=1;m--){
       const low=risk[m-1],target=crash?1:win?0:(low[t]+low[t+1]+low[t+2]+low[t+3])/4;
       risk[m][key]+=p.riskAlpha*(target-risk[m][key])/count**p.riskPower;
    }
    last={step:stats.steps,from,next:crash?null:next,a,actual,nominal,before,type,outcome:crash?'crash':win?'win':timeout?'timeout':'move',candidates};
    if(type==='guard')lastGuard=last;
    if(done){state=start;prior=-1;stall=length=0;seen.fill(0);seen[start]=1;ep.fill(0)}
    else{prior=from;state=next;stall=seen[state]?stall+1:0;seen[state]=1}
    return last;
  }
  return {q,n,risk,stats,walls,step,get state(){return state},get stall(){return stall},get last(){return last},get lastGuard(){return lastGuard}};
}
