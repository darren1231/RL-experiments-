
function rng(seed) { let x=seed>>>0;return ()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296}; }
function map(h,w,kind,seed) {
 let n=h*w,goal=n-1,start=kind.startsWith("cliff")?n-w:0,R=rng(seed),wall,t;
 for(let k=0;k<1000;k++){
  wall=new Set();if(kind==="maze")while(wall.size<20){wall.add(1+Math.floor(R()*(n-2)))}
  t=Array.from({length:n*4},(_,i)=>{
   let s=i>>2,a=i%4,y=Math.floor(s/w)+[-1,1,0,0][a],x=s%w+[0,0,-1,1][a],p=y*w+x;
   return x<0||x>=w||y<0||y>=h||wall.has(p)?[s,kind==="cliffClassic"?-1:-100,1]:kind.startsWith("cliff")&&p>start&&p<goal?[start,-100,2]:p===goal?[goal,kind==="cliffClassic"?-1:100,3]:[p,kind==="cliffClassic"?-1:0,0]
  });
  const qu=[[start,0]], v=new Set([start]);
  for (const [s,d] of qu) for(let a=0;a<4;a++){const [p,,ev]=t[s*4+a];if(ev===3)return {n,goal,start,t,best:d+1,horizon:4*n};if(!ev&&!v.has(p)){v.add(p);qu.push([p,d+1]);}}
 }
 throw Error("unreachable");
}
const arms=['QL','RiskImmediate','RiskPolicy','RiskWorst'];
function repeat(path,p){if(path.length<3*p)return false;for(let i=1;i<=2*p;i++)if(path.at(-i)!==path.at(-i-p))return false;return true;}
function run(env,seed,arm,cap){
 const {n,start,t,best,horizon}=env,Q=new Float64Array(n*4),D=new Float64Array(n*4),R=rng(seed^0x14af113);
 let s=start,ep=0,first=0,stable=0,streak=0,final,hitHash=0,bc=0,fc=0,before;
 const full=true, gammaD=arm==="RiskImmediate"?0:.5;
 function greedy(s,r,type){
  let base=s*4,m=-Infinity,mask=0,k=0,idx=0;
  for(let a=0;a<4;a++){const i=base+a,v=type===2?D[i]:type===1?Q[i]+D[i]:Q[i];if(v>m){m=v;mask=1<<a;k=1;}else if(v===m){mask|=1<<a;k++;}}
  let d=Math.floor(r()*k);while(!(mask&(1<<idx))||d-- > 0)idx++;return idx;
 }
 function ev(){
  let good=0,length=0,falls=0,cycle=0,self=0,badChoice=0;
  for(let j=0;j<20;j++){
   const r=rng((seed+1)^Math.imul(j+7,0x2c1b3c6d));let p=start,f=false,ok=false;const path=[p];
   for(let i=1;i<=horizon;i++){
    let a=greedy(p,r,0),ev;
    [p,,ev]=t[p*4+a]; path.push(p);f||=ev===2;
    if(ev===3){good++;length+=i;ok=true;break;}
   }
   falls+=f;
   if(!ok) {
    if(repeat(path,1))self++;
    else for(let d=2;d<=8;d++)if(repeat(path,d)){cycle++;break;}
   }
  }
  return {good,length:good?length/good:null,falls,cycle,self,ok:good>=19&&length/good<=1.05*best&&falls<=1};
 }
 for(let step=1;step<=cap;step++){
  let a;
  if(R()<.1) a=arm!=="QL"&&R()<.75?greedy(s,R,2):Math.floor(R()*4);
  else a=greedy(s,R,0);
  const i=s*4+a,[p,r,event]=t[i],j=p*4,done=event===3;
  if(!first)hitHash=(Math.imul(hitHash,31)+i+1)|0;
  let qq=(full?r:Math.max(r,0))+(done?0:.95*Math.max(Q[j],Q[j+1],Q[j+2],Q[j+3]));
  Q[i]+=.1*(qq-Q[i]);
  if(arm!=="QL"){let v=0;if(!done&&gammaD){if(arm==="RiskWorst"){v=Math.min(D[j],D[j+1],D[j+2],D[j+3]);}else{const b=Math.max(Q[j],Q[j+1],Q[j+2],Q[j+3]);let k=0;for(let a=0;a<4;a++)if(Q[j+a]===b){k++;v+=D[j+a];}v/=k;}}let dd=-Number(event===2||(event===1&&r<-1))+(done?0:gammaD*v);D[i]+=.1*(dd-D[i]);}
  bc+=event===1;fc+=event===2;
  if(done&&!first){first=step;before=[bc,fc];}
  ep++;
  if(done||ep>=horizon){s=start;ep=0;}else s=p;
  if(step%250===0){
   final=ev();streak=final.ok?streak+1:0;
   if(streak===5&&!stable)stable=step;
  }
 }
 return {first,stable,final,durable:streak>=5,hitHash,wall:bc,fall:fc,before};
}
function main(){
 const data=[];const start=Date.now();const cap=15000;
 for(const [kind,h,w] of [['maze',10,10],['cliff',4,12],['cliffClassic',4,12]])for(let seed=2026121401;seed<2026121431;seed++){
  const e=map(h,w,kind,seed);let m;
  for(const arm of arms){const r=run(e,seed,arm,cap);data.push({kind,seed,arm,best:e.best,...r});}
 }
 const out=[]; const rr=rng(114);const mean=(v)=>v.reduce((a,x)=>a+x,0)/v.length;
 for(const kind of ['maze','cliff','cliffClassic'])for(const arm of arms){
  const g=data.filter(x=>x.kind===kind&&x.arm===arm),base=data.filter(x=>x.kind===kind&&x.arm==='QL');
  const delta=g.map((x,i)=>(x.stable||cap)-(base[i].stable||cap));
  const b=Array.from({length:5000},()=>mean(Array.from({length:30},()=>delta[Math.floor(rr()*30)]))).sort((a,b)=>a-b);
  out.push({kind,arm,first:mean(g.map(x=>x.first||cap)),found:g.filter(x=>x.first).length,stable:g.filter(x=>x.stable).length,capMean:mean(g.map(x=>x.stable||cap)),stableDeltaCI:[b[125],b[4875]],durable:g.filter(x=>x.durable).length,last:mean(g.map(x=>x.final.good/20)),loop:mean(g.map(x=>x.final.cycle/20)),self:mean(g.map(x=>x.final.self/20)),avgFalls:mean(g.map(x=>x.fall))});
 }
 return {data,out,seconds:(Date.now()-start)/1000};
}

console.log(JSON.stringify(main(),null,2));
