#include "crossover_common.inc"
int main(){
 constexpr int N=30, A=3, cap=4000000, every=50000;
 vector<Result> r(N*A);
 #pragma omp parallel for schedule(dynamic)
 for(int j=0;j<N*A;j++)r[j]=cross(30,1212800+j/A,j%A-1,cap,every);
 auto write=[&](string suffix,auto get){
  ifstream old("cross_"+suffix+".csv");
  string line;
  if(!getline(old,line))throw runtime_error("Missing schema "+suffix);
  ofstream dest("extend_"+suffix+".csv");dest<<line<<'\n';
  for(const auto& z:r)dest<<get(z);
 };
 write("runs",[](const Result& z)->const string&{return z.summary;});
 write("episodes",[](const Result& z)->const string&{return z.episodes;});
 write("eval",[](const Result& z)->const string&{return z.eval;});
 cerr<<r.size()<<" paired arms complete (30 seeds, 4M per arm).\n";
}
