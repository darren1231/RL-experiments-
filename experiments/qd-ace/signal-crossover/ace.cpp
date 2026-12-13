#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <vector>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x?x:1;}
struct RNG{uint32_t x; RNG(uint32_t s):x(mix(s)){} uint32_t u(){x^=x<<13;x^=x>>17;x^=x<<5;return x;} double f(){return u()/4294967296.;} int pick(int n){return (uint64_t(u())*n)>>32;}};
struct Cfg{string id;int n,k,v,h; double good,bad,density,noise;bool paper,label;int loc=0;};
const int dy[]={-1,1,0,0},dx[]={0,0,-1,1};
const double ge=.98;
struct Env{
 Cfg c; int start,goal,S,A,L; vector<uint8_t> wall,cat; vector<array<int,4>> dst; vector<array<double,8>> oracle;
 double opt;
 bool valid(int s,int a)const{return (a/4+ c.k-cat[s])%c.k < c.v;}
 double prob(int s,int a)const{return valid(s,a)?c.good:c.bad;}
 int type(int s,int a)const{return a%4+4*!valid(s,a);}
 Env(Cfg cfg,int seed):c(cfg),S(c.n*c.n),A(c.k*4),wall(S),cat(S),dst(S),oracle(S){
  RNG r(seed); const int n=c.n; start=c.paper?(n/2)*n+n/2:(c.loc==1?(n/3)*n+n/3:c.loc==2?(n-1)*n+n-1:(n/2)*n+n/2);goal=c.paper?n+1:0;
  const int near=(n/3)*n+n/3, middle=(n/2)*n+n/2, far=S-1;
  vector<int> potential;for(int s=0;s<S;s++)if(s!=goal&&s!=near&&s!=middle&&s!=far)potential.push_back(s);
  for(int trial=0;trial<2000;trial++){
   fill(wall.begin(),wall.end(),0);
   if(c.paper){
    for(int s=0;s<S;s++){int y=s/n,x=s%n;int a=n/3,b=2*n/3;
     bool v=(x==a||x==b)&&!(y>=a-2&&y<=a+1)&&!(y>=b-2&&y<=b+1);
     bool h=(y==a||y==b)&&!(x>=a-2&&x<=a+1)&&!(x>=b-2&&x<=b+1);
     wall[s]=x==0||y==0||x==n-1||y==n-1||v||h;
    }
   }else for(int j=0;j<lround(c.density*potential.size());j++){int p=j+r.pick(potential.size()-j);swap(potential[j],potential[p]);wall[potential[j]]=1;}
   wall[start]=wall[goal]=0;
   for(int s=0;s<S;s++)for(int a=0;a<4;a++){
    int y=s/n+dy[a],x=s%n+dx[a];dst[s][a]=(y<0||y>=n||x<0||x>=n||wall[y*n+x])?s:y*n+x;}
   vector<int> d(S,-1);queue<int> q;q.push(goal);d[goal]=0;
   while(!q.empty()){int s=q.front();q.pop();for(int p:dst[s])if(d[p]<0){d[p]=d[s]+1;q.push(p);}}
   L=d[start]; if(L>=0&&(c.paper||(d[near]>=0&&d[middle]>=0&&d[far]>=0)))break; if(trial==1999)throw runtime_error("unreachable map");
  }
  for(auto& x:cat)x=r.pick(c.k);
  auto ret=[&](int p,vector<double>&V){return p==goal?0.:-1.+ge*V[p];};
  vector<double> V(S,0);
  double err=0;
  for(int iter=0;iter<1800;iter++){
   err=0;
   for(int s=0;s<S;s++)if(!wall[s]&&s!=goal){
    array<double,4> z;double sum=0;for(int a=0;a<4;a++){z[a]=ret(dst[s][a],V);sum+=z[a];}
    double m=-1e20;
    for(int b=0;b<(c.k>c.v?2:1);b++)for(int a=0;a<4;a++){
     double p=b?c.bad:c.good;m=max(m,p*z[a]+(1-p)*(sum-z[a])/3);}
    err=max(err,abs(m-V[s]));V[s]=m;
   }
   if(err<1e-8)break;
  }
  if(err>1e-6)throw runtime_error("oracle not converged");
  opt=V[start];
  if(c.good==1&&c.bad==1 && abs(opt+(1-pow(ge,L-1))/(1-ge))>1e-6)throw runtime_error("BFS and Bellman disagree");
  for(int s=0;s<S;s++)if(!wall[s]&&s!=goal){
   array<double,4> z;double sum=0;for(int a=0;a<4;a++){z[a]=ret(dst[s][a],V);sum+=z[a];}
   for(int b=0;b<2;b++)for(int a=0;a<4;a++){double p=b?c.bad:c.good;oracle[s][b*4+a]=p*z[a]+(1-p)*(sum-z[a])/3;}
  }
 }
 struct Obs{int p;bool wall,e,goal;};
 Obs step(int s,int a,RNG& r)const{
  bool bad=!valid(s,a); const double q=prob(s,a);int dir=a%4;
  double u=r.f();int k=r.pick(3); if(u>=q)dir=k+(k>=dir);
  int p=dst[s][dir];bool hit=p==s;bool label=bad^(r.f()<c.noise);
  return{p,hit,c.label?label:hit,p==goal};
 }
};
enum Arm{QL,Direct,Soft,Hybrid,AE,Assured,Oracle4,Literal,ExploreOnly};
const char* names[]={"QL","Direct","Soft","Hybrid","AE-UCT","Assured","Oracle4","AE-literal","Explore-only"};
struct Learner{
 int S,A,arm; bool deterministic,paper;vector<float> q;vector<int> n,f,ns;vector<uint8_t> dead;vector<int> banned;
 Learner(int s,int a,int m,bool det,bool pa):S(s),A(a),arm(m),deterministic(det),paper(pa),q(S*A),n(S*A),f(S*A),ns(S),dead(S*A),banned(S){}
 bool hard(int s,int a,double rad)const{
   int j=s*A+a,k=n[j];if(arm==Assured)return dead[j];
   if(!k)return false;
   if(arm==AE)return f[j]/double(k) - sqrt(rad/k)>.5;
   if(arm==Direct||arm==Hybrid){
    // Wilson lower bound > .60 is equivalent to this one-sided score test.
    return k>=6&& f[j]>.6*k+1.96*sqrt(.6*.4*k);
   }
   return false;
 }
 double score(int j)const{if(arm==Soft||arm==Hybrid)return q[j]-4.*f[j]/(n[j]+2.);return q[j];}
 vector<int> candidates(int s)const{
  vector<int> keep;keep.reserve(A);const double rad=arm==AE?2*log(max(2,ns[s])):0;float best=-1e20;
  if(arm==Hybrid)for(int a=0;a<A;a++)if(!hard(s,a,rad))best=max(best,q[s*A+a]);
  for(int a=0;a<A;a++)if(!hard(s,a,rad)||(arm==Hybrid&&best>-1e19&&q[s*A+a]>best+.25))keep.push_back(a);
  if(keep.empty()&&arm!=Assured){keep.resize(A);iota(keep.begin(),keep.end(),0);}
  return keep;
 }
 int choose(int s,const vector<int>&k,RNG&r,double eps)const{
  if(k.empty())return -1;
  double u=r.f();if(u<eps){
   if(arm!=Soft&&arm!=Hybrid&&arm!=ExploreOnly)return k[r.pick(k.size())];
   double z=0;array<double,128>w{};for(int a:k){w[a]=exp(-2.*f[s*A+a]/(n[s*A+a]+2.));z+=w[a];}
   double b=r.f()*z;for(int a:k){b-=w[a];if(b<=0)return a;}return k.back();
  }
  int a0=-1,t=0;double b=-1e20;for(int a:k){double v=score(s*A+a);if(v>b){b=v;a0=a;t=1;}else if(v==b&&r.pick(++t)==0)a0=a;}return a0;
 }
};
struct Result{string summary,episodes,eval;};
Result run(Cfg c,int seed,int arm,int cap){
 auto begin=Clock::now();Env e(c,seed); // Oracle build time excluded from per-run benchmark.
 begin=Clock::now();Learner l(e.S,arm==Oracle4?4:e.A,arm,c.good==1&&c.bad==1,c.paper);RNG rng(seed^1973),act(seed^6721);
 int first=0,stable=0,streak=0,ep=0,elen=0,s=e.start,hit=0,wins=0,spent=0;double R=0;
 double lastret=-100,lastok=0,lastgap=0,cd=0,fd=0,all=0;
 const int evalEvery=5000,numEval=24,evalH=400;
 ostringstream episodes,ev,out;episodes<<setprecision(8);episodes<<fixed;
 auto EVAL=[&](int t){
   vector<vector<int>> cand(e.S);
   for(int st=0;st<e.S;st++)if(!e.wall[st]&&st!=e.goal)cand[st]=l.candidates(st);
   double re=0;int ok=0;
   for(int j=0;j<numEval;j++){
    RNG rr(seed+123456+j*13), ar(seed+221837+j*17);int st=e.start;
    double power=1,ret=0;bool done=false;
    for(int z=0;z<evalH;z++){
     int a=l.choose(st,cand[st],ar,0);
     if(a<0){ret-=power*(1-pow(ge,evalH-z))/(1-ge);break;}
     auto ob=e.step(st,arm==Oracle4?4*e.cat[st]+a:a,rr);
     if(ob.goal){done=true;break;}
     ret-=power;power*=ge;st=ob.p;
    }
    re+=ret;ok+=done;
   }
   lastret=re/numEval;lastok=ok/double(numEval);lastgap=e.opt-lastret;
   // Frozen, approximate expected value; 24 evaluation replications. Five-percent optimum-loss tolerance.
   bool qual=lastok>=.95&&lastgap<=max(.5,.05*abs(e.opt));
   streak=qual?streak+1:0;if(streak>=5&&!stable)stable=t;
   ev<<c.id<<','<<seed<<','<<names[arm]<<','<<t<<','<<lastret<<','<<lastok<<','<<lastgap<<','<<qual<<'\n';
   double conflicts=0,best=0,removed=0,allr=0,states=0;
   for(int st=0;st<e.S;st++)if(l.ns[st]>0 && st!=e.goal){
    states++;
    double m=-1e20,b=-1e20;for(int i=0;i<l.A;i++){m=max(m,e.oracle[st][arm==Oracle4?i:e.type(st,i)]);b=max(b,double(l.q[st*l.A+i]));}
    array<uint8_t,128> kept{};for(int a:cand[st])kept[a]=1;
    int tot=0;double mx=-1e20;for(int i:cand[st])mx=max(mx,l.score(st*l.A+i));
    bool qagree=false;
    for(int i=0;i<l.A;i++){
     if(e.oracle[st][arm==Oracle4?i:e.type(st,i)]>=m-1e-6){tot++;best++;if(!kept[i])removed++;}
     if(l.q[st*l.A+i]>=b-1e-7){if(kept[i]&&l.score(st*l.A+i)>=mx-1e-7)qagree=true;}
    }
    conflicts+=!qagree;
    bool any=false;for(int i:cand[st])if(e.oracle[st][arm==Oracle4?i:e.type(st,i)]>=m-1e-6)any=true;
    allr+=tot&&!any;
   }
   cd=states?conflicts/states:0;fd=best?removed/best:0;all=states?allr/states:0;
 };
 for(int t=1;t<=cap;t++){
  auto k=l.candidates(s);int a=l.choose(s,k,act,.1);if(a<0){s=e.start;elen=0;k=l.candidates(s);a=l.choose(s,k,act,.1);if(a<0)break;}
  int j=s*l.A+a;auto ob=e.step(s,arm==Oracle4?4*e.cat[s]+a:a,rng);int p=ob.p;
  double r=ob.goal?0:-1;
  l.n[j]++;l.ns[s]++;if(arm!=QL&&arm!=Oracle4&&arm!=Literal)l.f[j]+=(arm==Assured?ob.wall:ob.e);
  if(arm==Assured&&!l.dead[j]){
   int cnt=l.n[j],f=l.f[j];
   bool evidence=l.deterministic?ob.wall:(cnt>=6&&f>.6*cnt+1.96*sqrt(.6*.4*cnt));
   if(evidence||(!ob.goal&&l.banned[p]==l.A)){l.dead[j]=1;l.banned[s]++;}
  }
  double next=0;
  if(!ob.goal&&!l.dead[j]){
   auto kk=l.candidates(p);if(!kk.empty()){next=-1e20;for(int x:kk)next=max(next,double(l.q[p*l.A+x]));}
   double alpha=c.paper?pow(l.n[j],-.8):.22;
   l.q[j]+=alpha*(r+(c.paper?1.:ge)*next-l.q[j]);
  } else if(ob.goal) l.q[j]+=(c.paper?pow(l.n[j],-.8):.22)*(r-l.q[j]);
  spent=t;hit+=ob.wall;R+=r;elen++;
  if(ob.goal){wins++;if(!first)first=t;}
  if(ob.goal||elen>=c.h||(arm==Assured&&l.banned[p]==l.A)){
   ep++;episodes<<c.id<<','<<seed<<','<<names[arm]<<','<<ep<<','<<t<<','<<elen<<','<<ob.goal<<'\n';s=e.start;elen=0;
  }else s=p;
  if(t%evalEvery==0)EVAL(t);
 }
 if(spent!=cap||spent%evalEvery)EVAL(spent);
 out<<setprecision(10)<<c.id<<','<<seed<<','<<(arm==Assured&&!l.deterministic?"Assured-conf":names[arm])<<','<<c.n<<','<<e.A<<','<<c.density<<','<<c.good<<','<<c.bad<<','<<1-c.v/double(c.k)<<','<<c.h<<','<<c.label<<','<<c.noise<<','<<e.L<<','<<e.opt<<','<<cap<<','<<spent<<','<<first<<','<<stable<<','<<R<<','<<hit<<','<<wins<<','<<ep<<','<<lastret<<','<<lastok<<','<<lastgap<<','<<cd<<','<<fd<<','<<all<<','<<(streak>=5)<<','<<chrono::duration<double>(Clock::now()-begin).count()<<'\n';
 string es=episodes.str(), ee=ev.str();
 if(arm==Assured&&!l.deterministic){
  auto replace=[](string&x){size_t p=0;while((p=x.find(",Assured,",p))!=string::npos){x.replace(p,9,",Assured-conf,");p+=14;}};replace(es);replace(ee);
 }
 return {out.str(),move(es),move(ee)};
}
int main(int argc,char**argv){
 string mode=argc>1?argv[1]:"paper";
 int seeds=argc>2?stoi(argv[2]):30,cap=argc>3?stoi(argv[3]):120000,base=argc>4?stoi(argv[4]):1212200;
 vector<Cfg> conf;
 if(mode=="paper"||mode=="paper_long"){
  auto p=[&](string id,int n,int k,int h,double u=.75,double v=.5,double noise=0,bool label=true){conf.push_back({id,n,k,1,h,u,v,0,noise,true,label});};
  p("fig6c",20,10,150);p("fig6a",30,10,150);p("fig6b",30,25,300);p("fig7a",40,10,300);
  p("size20_H300",20,10,300);p("size30_H300",30,10,300);
  p("fig7b_noise20",30,10,150,.75,.5,.2);p("fig7b_noise40",30,10,150,.75,.5,.4);
  p("fig7c",30,10,150,.9,.1);p("signal_collision",30,10,300,.75,.5,0,false);
 if(mode=="paper_long"){vector<Cfg> more;for(auto c:conf)if(c.id=="size20_H300"||c.id=="size30_H300"||c.id=="fig7a"||c.id=="signal_collision")more.push_back(c);conf.swap(more);}
 }else if(mode=="ablate"){
  for(int n:{10,20,30})conf.push_back({"tuned_det_"+to_string(n),n,4,1,400,1,1,.2,0,false,false});
 }else{
  auto p=[&](string id,int n,int k,int v,double den,double p,int loc=0){conf.push_back({id,n,k,v,400,p,p==1?1:max(.1,p-.25),den,0,false,false,loc});};
  p("anchor",30,4,1,.2,.75);
  for(int n:{10,20,40,50})p("size"+to_string(n),n,4,1,.2,.75);
  for(int A:{4,8,40})p("actions"+to_string(A),30,A/4,1,.2,.75);
  for(double d:{0.,.1,.3,.4})p("density"+to_string(int(d*100)),30,4,1,d,.75);
  for(double P:{1.,.9,.5,.3})p("rel"+to_string(int(P*100)),30,4,1,.2,P);
  p("rho0_A4",30,1,1,.2,.75);p("rho0_A8",30,2,2,.2,.75);p("rho0_A16",30,4,4,.2,.75);p("rho0_A40",30,10,10,.2,.75);p("rho50_A8",30,2,1,.2,.75);p("rho50_A40",30,10,5,.2,.75);p("rho50_A16",30,4,2,.2,.75);
  p("shortL",30,4,1,.2,.75,1);p("longL",30,4,1,.2,.75,2);
  p("size10_det",10,4,1,.2,1);p("size20_det",20,4,1,.2,1);p("size40_det",40,4,1,.2,1);p("size50_det",50,4,1,.2,1);
 }
 struct Job{Cfg c;int s,a;};vector<Job> jobs;
 for(auto c:conf)for(int s=base;s<base+seeds;s++){
   vector<int> ids= mode=="paper"?vector<int>{QL,AE,Oracle4}:mode=="paper_long"?vector<int>{QL,AE}:mode=="ablate"?vector<int>{QL,Direct,Soft,ExploreOnly}:vector<int>{QL,Direct,Soft,Hybrid,AE,Assured};
   // Literal Appendix negative control on one condition; printed formula cannot eliminate.
   if(c.id=="fig6a")ids.push_back(Literal);
   for(int a:ids)jobs.push_back({c,s,a});
 }
 vector<Result> results(jobs.size());
 #pragma omp parallel for schedule(dynamic)
 for(int j=0;j<int(jobs.size());j++)results[j]=run(jobs[j].c,jobs[j].s,jobs[j].a,cap);
 ofstream f(mode+"_runs.csv"),ep(mode+"_episodes.csv"),ev(mode+"_eval.csv");
 f<<"case,seed,algorithm,size,actions,density,good,bad,rho,horizon,category_signal,signal_noise,L,oracle,cap,spent,first,stable,reward,collisions,goals,episodes,final_return,final_success,final_gap,conflict,false_delete,all_opt_removed,durable,wall_seconds\n";
 ep<<"case,seed,algorithm,episode,step,length,success\n";
 ev<<"case,seed,algorithm,step,eval_return,success,gap,qualifies\n";
 for(auto& r:results){f<<r.summary;ep<<r.episodes;ev<<r.eval;}
 cerr<<mode<<" completed "<<jobs.size()<<" runs\n";
 return 0;
}
