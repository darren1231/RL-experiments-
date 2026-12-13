import {series} from './engine.mjs';
export const COLORS=['#08766d','#a94424','#3e54a6','#934680','#596820','#795c35'];
const NS='http://www.w3.org/2000/svg';
const E=(tag,attrs={},str)=>{let n=document.createElementNS(NS,tag);for(let [p,v] of Object.entries(attrs))n.setAttribute(p,String(v));if(str!==undefined)n.textContent=str;return n;};
export function average(values,win=100){let sum=0;return values.map((v,i)=>{sum+=v;if(i>=win)sum-=values[i-win];return sum/Math.min(i+1,win)})}
export function extrema(data,start,end,max=550){
 const k=Math.max(1,Math.ceil((end-start+1)/max)),out=[];
 for(let i=start;i<=end;i+=k){
  let lo=i,hi=i,j=i+1,lim=Math.min(end,i+k-1);
  for(;j<=lim;j++){if(data[j-1]<data[lo-1])lo=j;if(data[j-1]>data[hi-1])hi=j;}
  for(let a of [...new Set([i,lo,hi,lim])].sort((a,b)=>a-b))out.push([a,data[a-1]]);
 }
 return out;
}
export function draw(box,kind,records,from,to,smooth){
 const lines=records.map((r,i)=>({label:r.name,values:kind==='reward'&&smooth?average(series(r,kind)):series(r,kind),color:COLORS[i]}));
 const length=Math.max(0,...lines.map(a=>a.values.length));
 const a=Math.max(1,Math.trunc(from)||1), b=to?Math.min(length,Math.trunc(to)):length;
 box.replaceChildren();
 if(!length||b<a){const p=document.createElement('div');p.className='chart-empty';p.textContent=!records.length?'先勾選已儲存的實驗':!length?'這些紀錄還沒有此指標':'這段範圍內沒有資料';box.append(p);return}
 const picks=lines.map(l=>({...l,p:extrema(l.values,a,Math.min(b,l.values.length))}));
 let lo=kind==='episode'?0:Infinity,hi=kind==='episode'?1:-Infinity;
 for(const x of picks)for(const [,v] of x.p){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 if(lo===hi){lo-=1;hi+=1}
 const W=530,H=226,left=58,right=509,top=12,bottom=183;
 const x=t=>left+(t-a)/Math.max(1,b-a)*(right-left), y=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
 const svg=E('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':kind==='episode'?'Episode 對每回合步數':'Step 對實得回報'});
 for(let i=0;i<=4;i++){
  const v=lo+(hi-lo)*i/4, yy=y(v), t=Math.round(a+(b-a)*i/4);
  svg.append(E('line',{x1:left,y1:yy,x2:right,y2:yy,stroke:'#d8e5e2'}),E('text',{x:left-5,y:yy+4,'text-anchor':'end'},Number(v.toFixed(1))));
  if(i===0||t!==Math.round(a+(b-a)*(i-1)/4))svg.append(E('text',{x:x(t),y:bottom+19,'text-anchor':'middle'},t.toLocaleString('en')));
 }
 svg.append(E('text',{x:(left+right)/2,y:bottom+37,'text-anchor':'middle'},kind==='episode'?'Episode':'Step'));
 for(const l of picks){
  if(!l.p.length)continue;
  const shape=l.p.length===1?E('circle',{cx:x(l.p[0][0]),cy:y(l.p[0][1]),r:3,fill:l.color}):E('polyline',{points:l.p.map(([t,v])=>`${x(t).toFixed(2)},${y(v).toFixed(2)}`).join(' '),fill:'none',stroke:l.color,'stroke-width':2,'stroke-opacity':.85,'stroke-linejoin':'round'});
  shape.append(E('title',{},l.label));svg.append(shape);
 }
 box.append(svg);
}
