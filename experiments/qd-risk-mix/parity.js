let x=20191212;
function u(){x^=x<<13;x^=x>>>17;x^=x<<5;return (x>>>0)/4294967296;}
let maxError=0,greedyMismatch=0;
for(const soft of [false,true]){
const Q=new Float64Array(21),D=new Float64Array(21),F=new Float64Array(21);
const lam=.7,g=.95,alpha=.1,tau=.1;
function prob(v){
 let m=Math.max(...v);
 if(!soft){let n=v.filter(x=>x===m).length;return v.map(x=>x===m?1/n:0);}
 let w=v.map(x=>Math.exp((x-m)/tau)),z=w.reduce((a,b)=>a+b,0);return w.map(x=>x/z);
}
for(let k=0;k<50000;k++){
 const i=Math.floor(u()*21),j=Math.floor(u()*7)*3,r=u()-.3,c=Number(u()<.2),term=u()<.07;
 const v=[0,1,2].map(a=>Q[j+a]-lam*D[j+a]),sf=[...F.slice(j,j+3)],p=prob(v),ps=prob(sf);
 if(!soft&&p.some((a,i)=>a!==ps[i]))greedyMismatch++;
 let H=0,Hs=0,left=0,right=0,scalar=0;
 for(let a=0;a<3;a++){
  if(p[a]>0)H-=p[a]*Math.log(p[a]);if(ps[a]>0)Hs-=ps[a]*Math.log(ps[a]);
  left+=p[a]*Q[j+a];right+=p[a]*D[j+a];scalar+=ps[a]*sf[a];
 }
 Q[i]+=alpha*(r+(term?0:g*(left+(soft?tau*H:0)))-Q[i]);
 D[i]+=alpha*(c+(term?0:g*right)-D[i]);
 F[i]+=alpha*(r-lam*c+(term?0:g*(scalar+(soft?tau*Hs:0)))-F[i]);
 maxError=Math.max(maxError,Math.abs(F[i]-(Q[i]-lam*D[i])));
}}
if(maxError>1e-12||greedyMismatch)throw Error('parity failure');
console.log(JSON.stringify({matchedUpdates:100000,greedyMismatch,maxError}));
