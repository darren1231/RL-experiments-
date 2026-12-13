#define main previous_ace_main
#include "ace.cpp"
#undef main
#include <cassert>
struct Frozen {
 double success,ret;
};
Frozen exact(const Env& e,const vector<vector<int>>& ks,const Learner& l,int H){
 vector<array<double,4>> prob(e.S);
 for(int s=0;s<e.S;s++) if(s!=e.goal&&!e.wall[s]){
  float q=-1e20;for(int a:ks[s])q=max(q,l.q[s*l.A+a]);
  int n=0;for(int a:ks[s])if(l.q[s*l.A+a]==q){
   n++;
   const double p=e.prob(s,a);
   for(int d=0;d<4;d++)prob[s][d]+=d==a%4?p:(1-p)/3.;
  }
  assert(n); for(double &v:prob[s])v/=n;
 }
 vector<double> x(e.S),y(e.S);x[e.start]=1;
 double ret=0,power=1;
 for(int t=0;t<H;t++){
  fill(y.begin(),y.end(),0.);
  for(int s=0;s<e.S;s++)if(s!=e.goal&&x[s]>0)
   for(int d=0;d<4;d++)y[e.dst[s][d]]+=x[s]*prob[s][d];
  y[e.goal]+=x[e.goal];x.swap(y);
  ret-=power*(1-x[e.goal]);power*=ge;
 }
 return {x[e.goal],ret};
}
Result cross(int width,int seed,int label,int cap,int every){
 // -1: baseline (ignore signal); 0: category; 1: actual wall; 2: 20% category flips.
 Cfg c{"crossover",width,10,1,300,.75,.5,0,label==2?.2:0.,true,label!=1};
 Env e(c,seed);
 auto mode=label<0?QL:AE; const string tag=label<0?"QL":label==0?"Category":label==1?"Collision":"Category-flip20";
 Learner l(e.S,e.A,mode,false,true);
 RNG rng(seed^1973),act(seed^6721);
 int s=e.start,elen=0,ep=0,first=0,hit=0,wins=0,stable=0,stableRaw=0,streak=0,streakRaw=0; double reward=0;
 Frozen fm{},fr{}; double badDel=0,validDel=0,bestDel=0,allBestDel=0,conflict=0;
 int goodObs=0,badObs=0,obs=0,unique=0,weak=0,proposed=0,visited=0;
 ostringstream out,ev,eps;ev<<setprecision(10);
 auto EVAL=[&](int t){
  vector<vector<int>> masked(e.S),raw(e.S);
  vector<int> full(e.A);iota(full.begin(),full.end(),0);
  badDel=validDel=bestDel=allBestDel=conflict=0;
  int bn=0,vn=0,an=0; goodObs=badObs=obs=unique=weak=proposed=visited=0;
  for(int st=0;st<e.S;st++)if(st!=e.goal&&!e.wall[st]){
   masked[st]=l.candidates(st);raw[st]=full;if(!l.ns[st])continue;
   visited++;
   double m=-1e20;float bestQ=-1e20;
   for(int a:full){m=max(m,e.oracle[st][e.type(st,a)]);bestQ=max(bestQ,l.q[st*e.A+a]);}
   array<bool,40> keep{};for(int a:masked[st])keep[a]=true;
   bool optKept=false,qKept=false;
   for(int a:full){
    int j=st*e.A+a;obs+=l.n[j];unique+=l.n[j]>0;
    if(e.valid(st,a))goodObs+=l.n[j];else badObs+=l.n[j];
    if(!keep[a]){proposed++;weak+=l.n[j]<2;}
    if(e.valid(st,a)){vn++;validDel+=!keep[a];}else{bn++;badDel+=!keep[a];}
    if(e.oracle[st][e.type(st,a)]>=m-1e-6){an++;bestDel+=!keep[a];optKept|=keep[a];}
    qKept|=keep[a]&&l.q[j]==bestQ;
   }
   allBestDel+=!optKept; conflict+=!qKept;
  }
  assert(!weak);
  badDel/=max(1,bn);validDel/=max(1,vn);bestDel/=max(1,an);allBestDel/=max(1,visited);conflict/=max(1,visited);
  // Exact finite-horizon performance of the frozen random-tie greedy policy.
  fm=exact(e,masked,l,400);
  fr=label<0?fm:exact(e,raw,l,400);
  auto qual=[&](Frozen f){return f.success>=.95&&e.opt-f.ret<=max(.5,.05*abs(e.opt));};
  bool qm=qual(fm),qr=qual(fr);
  if(t%every==0){streak=qm?streak+1:0;streakRaw=qr?streakRaw+1:0;
  if(streak>=5&&!stable)stable=t;
  if(streakRaw>=5&&!stableRaw)stableRaw=t;}
  ev<<width<<','<<seed<<','<<tag<<','<<t<<','<<fm.success<<','<<fm.ret<<','<<fr.success<<','<<fr.ret<<','<<qm<<','<<qr<<','<<badDel<<','<<validDel<<','<<bestDel<<','<<allBestDel<<','<<conflict<<','<<goodObs<<','<<badObs<<','<<unique<<','<<visited<<','<<proposed<<'\n';
 };
 auto start=Clock::now(); double train=0;auto seg=start;
 for(int t=1;t<=cap;t++){
  auto k=l.candidates(s); int a=l.choose(s,k,act,.1);auto ob=e.step(s,a,rng);
  int j=s*e.A+a;l.n[j]++;l.ns[s]++;if(label>=0)l.f[j]+=ob.e;
  double r=ob.goal?0:-1,next=0;
  if(!ob.goal){next=-1e20;for(int b:l.candidates(ob.p))next=max(next,double(l.q[ob.p*e.A+b]));}
  l.q[j]+=pow(l.n[j],-.8)*(r+next-l.q[j]);
  hit+=ob.wall;reward+=r;elen++;
  if(ob.goal){if(!first)first=t;wins++;}
  if(ob.goal||elen>=c.h){eps<<width<<','<<seed<<','<<tag<<','<<++ep<<','<<t<<','<<elen<<','<<ob.goal<<'\n';s=e.start;elen=0;}
  else s=ob.p;
  if(t%every==0||t==cap){train+=chrono::duration<double>(Clock::now()-seg).count();EVAL(t);seg=Clock::now();}
 }
 out<<setprecision(10)<<width<<','<<seed<<','<<tag<<','<<cap<<','<<e.L<<','<<e.opt<<','<<first<<','<<stable<<','<<stableRaw<<','<<reward<<','<<hit<<','<<wins<<','<<ep<<','<<fm.success<<','<<fm.ret<<','<<fr.success<<','<<fr.ret<<','<<badDel<<','<<validDel<<','<<bestDel<<','<<allBestDel<<','<<conflict<<','<<goodObs<<','<<badObs<<','<<unique<<','<<visited<<','<<proposed<<','<<train<<','<<chrono::duration<double>(Clock::now()-start).count()<<'\n';
 return{out.str(),eps.str(),ev.str()};
}
int main(int argc,char**argv){
 int N=argc>1?stoi(argv[1]):30,cap=argc>2?stoi(argv[2]):1500000,every=argc>3?stoi(argv[3]):50000,base=argc>4?stoi(argv[4]):1212800;
 string prefix=argc>5?argv[5]:"cross";
 // Verify category and collision branches have identical dynamics for fixed (s,a,RNG),
 // and exact evaluator matches a geometric closed form on a one-step-to-goal state.
 Cfg c{"test",20,10,1,300,.75,.5,0,0,true,true};
 Env z(c,base);c.label=false;c.noise=.2;Env zz(c,base);
 RNG x(12),y(12),sel(19);
 for(int i=0;i<10000;i++){int s=sel.pick(z.S),a=sel.pick(z.A);auto u=z.step(s,a,x),v=zz.step(s,a,y);assert(u.p==v.p&&u.wall==v.wall&&u.goal==v.goal);assert(v.e==v.wall);assert(u.e==!z.valid(s,a));}
 Env g(c,base);g.wall.assign(g.S,1);g.wall[g.start]=g.wall[g.goal]=0;
 for(int d=0;d<4;d++)g.dst[g.start][d]=d==0?g.goal:g.start;
 vector<vector<int>> ks(g.S);ks[g.start]={int(g.cat[g.start])*4};
 Learner l(g.S,g.A,QL,false,true);
 auto q=exact(g,ks,l,4);
 assert(abs(q.success-(1-pow(.25,4)))<1e-12);
 assert(abs(q.ret-(-.25*(1-pow(.25*ge,4))/(1-.25*ge)))<1e-12);
 vector<Result> r(8*N);
 #pragma omp parallel for schedule(dynamic)
 for(int j=0;j<8*N;j++)r[j]=cross(j/(4*N)==0?20:30,base+(j/4)%N,j%4-1,cap,every);
 ofstream run(prefix+"_runs.csv"),ev(prefix+"_eval.csv"),ep(prefix+"_episodes.csv");
 string init="size,seed,algorithm,";
 run<<init<<"cap,L,oracle,first,stable,stable_raw,reward,collisions,goals,episodes,success,return,raw_success,raw_return,bad_delete,valid_delete,optimal_delete,all_optimal_deleted,conflict,valid_observations,invalid_observations,visited_pairs,visited_states,masked_pairs,train_seconds,total_seconds\n";
 ev<<init<<"step,success,return,raw_success,raw_return,qual,raw_qual,bad_delete,valid_delete,optimal_delete,all_optimal_deleted,conflict,valid_observations,invalid_observations,visited_pairs,visited_states,masked_pairs\n";
 ep<<init<<"episode,step,length,success\n";
 for(auto& z:r){run<<z.summary;ev<<z.eval;ep<<z.episodes;}
 cerr<<"Validated fixed state/action dynamics and exact geometric evaluator. "<<r.size()<<" runs complete.\n";
 return 0;
}
