#define main ace_batch_main
#include "ace.cpp"
#undef main
struct Eval{int length;vector<pair<int,int>> path;};
Eval eval(const Env&e,const Learner&ag,const vector<float>&q,bool masked){
 int s=e.start;vector<pair<int,int>> path;RNG rng(17);vector<int> visited(e.S);
 for(int i=0;i<400;i++){
  if(visited[s]++)return {0,path};
  auto k=masked?ag.candidates(s):vector<int>{};
  if(!masked){k.resize(e.A);iota(k.begin(),k.end(),0);}
  int a=-1;for(int b:k)if(a<0||q[s*e.A+b]>q[s*e.A+a])a=b;
  if(a<0)return {0,path};
  path.emplace_back(s,a);auto o=e.step(s,a,rng);
  if(o.goal)return {i+1,path};
  s=o.p;
 }
 return {0,path};
}
string one(int width,int seed,int cap,int arm){
 Cfg c{"q_only",width,4,1,400,1,1,.2,0,false,false};Env e(c,seed);Learner l(e.S,e.A,arm,true,false);
 RNG r(seed^1973),ar(seed^6721);
 vector<float> reward(l.q.size());
 int s=e.start,ep=0;ostringstream out;array<int,5> streak{},stable{};
 auto take=[&](int t,string timing){
  auto masked=eval(e,l,l.q,true);
  auto raw=eval(e,l,l.q,false);
  const auto near=[&](int x){return x>0&&x<=1.05*e.L;};
  vector<int> ids;
  for(int j=0;j<int(l.q.size());j++)if(l.n[j]>0&&l.n[j]==l.f[j])ids.push_back(j);
  auto replay=[&](int rounds){auto q=l.q;
   for(int n=0;n<rounds;n++)for(int j:ids){int off=j-j%e.A;auto best=*max_element(q.begin()+off,q.begin()+off+e.A);
   q[j]+=.22*(reward[j]+ge*best-q[j]);}
   return eval(e,l,q,false).length;
  };
  auto q=l.q;
  // Known walls in a row all have the same observed -1 reward, so solve their shared fixed point.
  for(int j:ids){
   int off=j-j%e.A;double A=-1e20;
   for(int k=off;k<off+e.A;k++)if(l.n[k]==0||l.n[k]!=l.f[k])A=max(A,double(l.q[k]));
   q[j]=max(reward[j]/(1-ge),reward[j]+ge*A);
  }
  auto exact=eval(e,l,q,false);
  auto diff=[&](Eval candidate){
   if(near(candidate.length))return string("near");
   for(int k=0;k<int(min(candidate.path.size(),masked.path.size()));k++){
    if(candidate.path[k]!=masked.path[k]){
     auto [s,a]=candidate.path[k];int j=s*e.A+a;
     return l.n[j]==0?string("untried"):l.n[j]==l.f[j]?string("observed_wall"):string("observed_move");
    }
   }
   return string("no_divergence");
  };
  array<int,5> v{masked.length,raw.length,replay(1),replay(8),exact.length};
  for(int j=0;j<5;j++){streak[j]=near(v[j])?streak[j]+1:0;if(streak[j]==5&&!stable[j])stable[j]=t;}
  if(timing=="check")return near(masked.length);
  out<<width<<','<<seed<<','<<timing<<','<<t<<','<<e.L<<','<<masked.length<<','<<raw.length<<','<<replay(1)<<','<<replay(8)<<','<<exact.length<<','<<ids.size()<<','<<diff(raw)<<','<<diff(exact)<<'\n';
  return near(masked.length);
 };
 for(int t=1;t<=cap;t++){
  auto k=l.candidates(s);int a=l.choose(s,k,ar,.1);auto o=e.step(s,a,r);int j=s*e.A+a;
  l.n[j]++;l.ns[s]++;l.f[j]+=o.wall;
  double r0=o.goal?0:-1.;if(o.wall)reward[j]=r0;
  double best=0;if(!o.goal){auto nk=l.candidates(o.p);best=-1e20;for(int x:nk)best=max(best,double(l.q[o.p*e.A+x]));}
  l.q[j]+=.22*(r0+(o.goal?0:ge*best)-l.q[j]);
  ep++;if(o.goal||ep==400){s=e.start;ep=0;}else s=o.p;
  if(t%5000==0){
    take(t,"check");
  }
 }
 out<<width<<','<<seed<<','<<names[arm]<<','<<cap<<','<<e.L; for(int j:stable)out<<','<<j; for(int j:streak)out<<','<<(j>=5);out<<'\n';
 return out.str();
}
int main(){
 vector<string> rows(120);
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<120;i++)rows[i]=one((i/2)<30?10:20,1212600+(i/2)%30,(i/2)<30?90000:600000,i%2?Direct:QL);
 cout<<"width,seed,arm,cap,L,st_mask,st_raw,st_replay1,st_replay8,st_exact,end_mask,end_raw,end_replay1,end_replay8,end_exact\n";
 for(const auto&x:rows)cout<<x;
}
