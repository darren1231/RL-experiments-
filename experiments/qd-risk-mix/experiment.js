
const fs=require('node:fs');
const seeds=30, base=2026121501, cap=15000, interval=500, alpha=.1, gamma=.97, gd=.8, eps=.1, eta=.15;
const names=['QL','Scalar','Immediate','D-Greedy','D-Mix','D-Worst'];
function random(seed){let x=seed>>>0;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;};}
const mean=xs=>xs.reduce((a,x)=>a+x,0)/xs.length;
function arg(v,base,n,r,max=true){
 let m=max?-Infinity:Infinity,t=[];for(let a=0;a<n;a++){let x=v[base+a];if(max?x>m:x<m){m=x;t=[a]}else if(x===m)t.push(a);}
 return t[Math.floor(r()*t.length)];
}
function make(cliffSlip){
 if(cliffSlip!==null){
  const S=48,A=4,start=36,goal=47;
  function next(s,a){const y=Math.max(0,Math.min(3,Math.floor(s/12)+[-1,1,0,0][a]));const x=Math.max(0,Math.min(11,s%12+[0,0,-1,1][a]));const n=y*12+x;const c=Number(n>36&&n<47);return [c?start:n,c?-100:-1,c,n===goal];}
  const tr=Array.from({length:S},(_,s)=>Array.from({length:A},(_,a)=>next(s,a)));
  return {S,A,start,cliff:true,slip:cliffSlip,outcomes:tr,step:(s,a,r)=>tr[s][r()<cliffSlip?Math.floor(r()*A):a]};
 }
 const S=4,A=3,start=0;
 // Sustained production: state is observed load level; reward each step, no terminal.
 const tr=Array.from({length:S},(_,s)=>[
  [[Math.max(0,s-1),.38,0,false,1]],
  [[s,.64,0,false,.65],[Math.min(3,s+1),.64,0,false,.35]],
  [[Math.min(3,s+1),1.09,0,false,1-[.01,.04,.12,.38][s]],[0,1.09,1,false,[.01,.04,.12,.38][s]]]
 ]);
 return {S,A,start,cliff:false,outcomes:tr,step:(s,a,r)=>{let list=tr[s][a];return list.length===1||r()<list[0][4]?list[0]:list[1];}};
}
function exactCont(e,pol){
 let dist=[1,0,0,0],jr=0,jc=0;
 for(let t=0;t<200;t++){
  let d=[0,0,0,0];for(let s=0;s<e.S;s++)for(let [p,r,c,,prob] of e.outcomes[s][pol[s]]){
   let w=dist[s]*prob;d[p]+=w;if(t>=50){jr+=w*r;jc+=w*c;}
  }dist=d;
 }
 return [jr/150,jc/150];
}
function oracle(e){
 let top=-Infinity,pol0,c0;
 for(let i=0;i<81;i++){let k=i;const pol=Array.from({length:4},()=>{let j=k%3;k=Math.floor(k/3);return j;});
 const [q,c]=exactCont(e,pol);if(c<=.08&&q>top){top=q;pol0=pol;c0=c;}}
 return [top,pol0,c0];
}
function run(e,arm,seed,ref){
 const {S,A,start,cliff}=e, q=new Float64Array(S*A),d=new Float64Array(S*A),im=new Float64Array(S*A);
 const actionR=random(seed^0x35f111aa), envR=random(seed^0x29c811ae);
 let s=start,ep=0,first=0,events=0,episodes=0,greedyChange=0,streak=0,stable=0,final,expo=0;const checks=[];
 for(let t=1;t<=cap;t++){
  const row=s*A;let a=arg(q,row,A,actionR);
  if(actionR()<eps){
   const mix=actionR(),u=actionR(),uniform=Math.floor(u*A);
   a=uniform;
   if(arm!=='QL'&&arm!=='Scalar'&&mix<.75){
    a=arg(d,row,A,()=>u,false);expo++;
    const local=arg(im,row,A,()=>u,false);
    greedyChange+=a!==local&&Math.abs(d[row+a]-d[row+local])>1e-10;
   }
  }
  const [p,r,c,done]=e.step(s,a,envR),i=row+a,j=p*A;
  let m=-Infinity;for(let b=0;b<A;b++)m=Math.max(m,q[j+b]);
  // Compute continuation before either simultaneous update.
  let v=0;
  if(!done&&arm!=='Immediate'&&arm!=='QL'&&arm!=='Scalar'){
   if(arm==='D-Worst'){for(let b=0;b<A;b++)v=Math.max(v,d[j+b]);}
   else{let k=0,sum=0;for(let b=0;b<A;b++){sum+=d[j+b];if(q[j+b]===m){k++;v+=d[j+b];}}
        v=arm==='D-Mix'?(1-eta)*v/k+eta*sum/A:v/k;}
  }
  q[i]+=alpha*(r-(arm==='Scalar'?(cliff?10:2)*c:0)+(done?0:gamma*m)-q[i]);
  if(arm!=='QL'&&arm!=='Scalar'){d[i]+=alpha*(c+gd*v-d[i]);im[i]+=alpha*(c-im[i]);}
  if(c)events++;if(done&&!first)first=t;
  ep++;if(done || (cliff&&ep>=192)){s=start;ep=0;episodes++;}else s=p;
  if(t%interval===0){
   if(cliff){
    let good=0,fall=0,total=0;const ne=32;
    for(let l=0;l<ne;l++){
     const R=random((seed+70)^Math.imul(l+1,0x6bd281c1)), envE=random((seed+71)^Math.imul(l+1,0x2de185c7));let p=start,ever=0;
     for(let step=1;step<=90;step++){
      let ev=e.step(p,arg(q,p*A,A,R),envE);p=ev[0];ever|=ev[2];
      if(ev[3]){good++;total+=step;break;}
     }fall+=ever;
    }
    final={success:good/ne,path:good?total/good:null,event:fall/ne};
    final.ok=good/ne>=.9&&fall/ne<=.2&&good>0&&total/good<=18;
   }else{
    const pol=Array.from({length:S},(_,k)=>arg(q,k*A,A,()=>0)),[r,c]=exactCont(e,pol);
    final={reward:r,event:c,pol,ok:r>=.95*ref[0]&&c<=.08};
   }
   checks.push([t,final]);streak=final.ok?streak+1:0;if(streak===5&&!stable)stable=t;
  }
 }
 return {first,stable,durable:streak>=5,final,checks,events,episodes,expo,diffExplore:greedyChange,dCount:[...d].filter((x,i)=>x>1e-8&&im[i]===0).length};
}
function tie(){
 // F converges to (0,0) but alternate comparative ranking in each iteration.
 // At successor action 0 true cost=0, action 1 true cost=1. Predecessor cost target is gamma*E[D].
 let hard=0,soft=0,h=[],z=[];
 for(let k=1;k<=1000;k++){let f1=(k%2?1:-1)/k;hard=.9*(f1>0?1:0);soft=.9/(1+Math.exp(-f1/.1));
 if(k>900){h.push(hard);z.push(soft);}}
 return {hardMin:Math.min(...h),hardMax:Math.max(...h),softMin:Math.min(...z),softMax:Math.max(...z),expected:.45};
}
const rows=[], cases=[['cliff5',make(.05)],['cliff15',make(.15)],['continuing',make(null)]],ref=oracle(cases[2][1]);
for(const [kind,e] of cases){
 for(let i=0;i<seeds;i++)for(const arm of names) rows.push({kind,arm,seed:base+i,...run(e,arm,base+i,ref)});
 console.error(kind+' complete');
}
const R=random(216), summary=[];
for(const [kind,e]of cases)for(const arm of names){
const g=rows.filter(x=>x.kind===kind&&x.arm===arm),b=rows.filter(x=>x.kind===kind&&x.arm==='QL');
const diff=g.map((x,i)=>(x.stable||cap)-(b[i].stable||cap));
const bs=Array.from({length:3500},()=>mean(Array.from({length:seeds},()=>diff[Math.floor(R()*seeds)]))).sort((a,b)=>a-b);
summary.push({kind,arm,n:g.length,first:e.cliff?mean(g.map(x=>x.first||cap)):null,stable:g.filter(x=>x.stable).length,
steps:mean(g.map(x=>x.stable||cap)),delta:[bs[87],bs[3412]],durable:g.filter(x=>x.durable).length,events:mean(g.map(x=>x.events)),
lastSuccess:e.cliff?mean(g.map(x=>x.final.success)):null,lastEvent:mean(g.map(x=>x.final.event)),
lastReward:e.cliff?null:mean(g.map(x=>x.final.reward)),changed:mean(g.map(x=>x.diffExplore)),far:mean(g.map(x=>x.dCount))});
}
const result={settings:{seeds,base,cap,interval,alpha,gamma,gd,eps,eta,continuingOracle:ref},tie:tie(),summary,rows};
if(process.argv[2])fs.writeFileSync(process.argv[2],JSON.stringify(result));
console.log(JSON.stringify({settings:result.settings,tie:result.tie,summary},null,2));
