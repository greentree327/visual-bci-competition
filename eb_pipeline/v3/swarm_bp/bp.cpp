// Joint belief propagation with exact cavities. Unknowns: pred/succ in every round (matching constraint, dense) and for each (recording k, char a) the permutation trial->round.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <string>
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
using namespace std; typedef int8_t i8; typedef float f;
int N,K=8,P5[120][5]; long S; vector<const i8*> D; vector<f> clk; mt19937_64 g; normal_distribution<double> G; double U(){return (g()>>11)*0x1.0p-53;}
int main(int argc,char**argv){ auto arg=[&](const char*n,const char*d){for(int i=1;i+1<argc;i++) if(!strcmp(argv[i],n)) return string(argv[i+1]); return string(d);}; auto A=[&](const char*n,double d){return atof(arg(n,to_string(d).c_str()).c_str());};
 int p[5]={0,1,2,3,4},qq=0; do{memcpy(P5[qq++],p,20);}while(next_permutation(p,p+5)); g.seed(A("-seed",1)); auto t0=chrono::steady_clock::now(); auto el=[&]{return chrono::duration<double>(chrono::steady_clock::now()-t0).count();};
 string mode=arg("-mode","sim"),init=arg("-init","rand"); double m1=A("-m1",2.9),m2=A("-m2",1.6),ck=A("-ck",0),damp=A("-damp",.3),noise=A("-noise",.05),be=A("-be",1),tau=A("-tau",1),ckp=A("-ckp",1); int K1=A("-k1",4); K=K1+(int)A("-k2",4); int IT=A("-it",30),t3=A("-t3",0); vector<int> su[5],tr; // tr[k][a][r]=repeat
 int J5=t3?5:4; f LT[256]; for(int i=0;i<256;i++) LT[i]=exp(be*(i8)i*.1);
 if(mode=="sim"){ N=A("-N",300); S=5L*N; clk.assign(K*25L*N,0); tr.resize(K*5L*N); for(int r=0;r<5;r++){su[r].resize(N); vector<int> o(N); for(int i=0;i<N;i++)o[i]=i; shuffle(o.begin(),o.end(),g); for(int i=0;i<N;i++) su[r][o[i]]=o[(i+1)%N];}
  for(int k=0;k<K;k++){ double mu=k<K1?m1:m2; i8*d=(i8*)mmap(0,S*S,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); D.push_back(d); vector<i8> tab(1<<16); for(auto&v:tab){double x=-mu+sqrt(2*mu)*G(g); v=(i8)max(-127.,min(127.,round(10*x)));}
   for(long i=0;i<4L*N;i++){long j=0; while(j<4L*N){uint64_t u=g(); for(int q=0;q<4&&j<4L*N;q++,j++,u>>=16) d[i*S+j]=tab[u&65535];} for(int q=0;q<4;q++) d[i*S+i/4*4+q]=-127;}
   for(int a=0;a<N;a++){int q=g()%120; for(int r=0;r<5;r++) tr[(k*(long)N+a)*5+r]=P5[q][r];} auto T=[&](int a,int r){return tr[(k*(long)N+a)*5+r];};
   for(int r=0;r<5;r++)for(int a=0;a<N;a++){int b=su[r][a],i=T(a,r),j=T(b,r); if(i<4&&j<4){double x=mu+sqrt(2*mu)*G(g); d[(4L*a+i)*S+4*b+j]=(i8)max(-127.,min(127.,round(10*x)));} if(ck>0&&i<4) for(int q=0;q<5;q++) clk[(k*(long)N+a)*25+i*5+q]=ck*((q==r)*ck+G(g)); }
  }}
 else { N=A("-N",2748); S=5L*N; K=0; string fs=arg("-files",""); size_t i=0; while(i<fs.size()){size_t j=fs.find(',',i); if(j==string::npos)j=fs.size(); string q=fs.substr(i,j-i); i=j+1; int fd=open(q.c_str(),O_RDONLY); if(fd<0) return 1; struct stat st; fstat(fd,&st); i8*m=(i8*)mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0); D.push_back(m+(st.st_size-S*S)); K++;} clk.assign(K*25L*N,0); FILE*h=fopen(arg("-clk","").c_str(),"rb"); if(h){if(fread(clk.data(),4,clk.size(),h)!=clk.size()) return 3; fclose(h);} }
 for(auto&v:clk) v*=ckp; vector<f> PR; {FILE*h=fopen(arg("-prior","").c_str(),"rb"); if(h){PR.resize((size_t)N*N); if(fread(PR.data(),4,PR.size(),h)!=PR.size()) return 4; fclose(h);}}
 // M[k][a][r][dir][i]: log message to "trial i of a sits in round r" from its successor (0) / predecessor (1)
 auto IX=[&](int k,int a,int r,int dir){return (((k*(long)N+a)*5+r)*2+dir)*5;}; vector<f> M(K*50L*N),Q(K*50L*N); for(auto&v:M) v=noise*G(g);
 if(init=="truth") for(int k=0;k<K;k++)for(int a=0;a<N;a++)for(int r=0;r<5;r++)for(int d=0;d<2;d++) M[IX(k,a,r,d)+tr[(k*(long)N+a)*5+r]]=4;
 vector<f> L((size_t)K*N*N),E((size_t)N*N),mu(N*(size_t)N),nu(N*(size_t)N),PS((size_t)N*N,0),acc(5*N),W(5*N);
 for(int it=0;it<IT;it++){
  double cert=0; for(int k=0;k<K;k++)for(int a=0;a<N;a++){ double Fd[5][5],w[120],m=-1e9; for(int i=0;i<5;i++)for(int r=0;r<5;r++) Fd[i][r]=clk[(k*(long)N+a)*25+i*5+r]+M[IX(k,a,r,0)+i]+M[IX(k,a,r,1)+i];
    for(int q=0;q<120;q++){w[q]=0; for(int r=0;r<5;r++) w[q]+=Fd[P5[q][r]][r]; m=max(m,w[q]);} double mg[5][5]={},s=0; for(int q=0;q<120;q++){double e=exp(w[q]-m); s+=e; for(int r=0;r<5;r++) mg[P5[q][r]][r]+=e;}
    for(int r=0;r<5;r++){double mx=0; for(int i=0;i<5;i++) mx=max(mx,mg[i][r]/s); cert+=mx; for(int d=0;d<2;d++){double z=0,o[5]; for(int i=0;i<5;i++){o[i]=mg[i][r]*exp(-(double)M[IX(k,a,r,d)+i]); z+=o[i];} for(int i=0;i<5;i++) Q[IX(k,a,r,d)+i]=max(1e-7,o[i]/z);}} }
  fill(PS.begin(),PS.end(),0); double ok=0,s2=0; FILE*hr=0; if(it==IT-1&&arg("-rounds","").size()) hr=fopen(arg("-rounds","").c_str(),"wb");
  for(int r=0;r<5;r++){ if(PR.size()) E=PR; else fill(E.begin(),E.end(),0);
   for(int k=0;k<K;k++){ f*Lk=&L[(size_t)k*N*N]; const i8*d=D[k]; 
    for(int a=0;a<N;a++){ const f*qa=&Q[IX(k,a,r,0)]; memset(acc.data(),0,5*N*4); f*ac=acc.data(); for(int i=0;i<J5;i++){ const uint8_t*row=(const uint8_t*)d+(i<4?4L*a+i:4L*N+a)*S; f w=qa[i]; if(w<1e-4) continue; for(int j=0;j<4*N;j++) ac[j]+=w*LT[row[j]]; if(t3) for(int j=4*N;j<5*N;j++) ac[j]+=w*LT[row[j]];}
     f*o=Lk+(size_t)a*N; f ma=qa[4]; for(int b=0;b<N;b++){const f*qb=&Q[IX(k,b,r,1)]; f v=0; for(int j=0;j<4;j++) v+=qb[j]*ac[4*b+j]; if(t3) v+=qb[4]*ac[4*N+b]; else v+=ma*(1-qb[4])+qb[4]; o[b]=v+1e-6f;} } 
    for(size_t x=0;x<(size_t)N*N;x++) E[x]+=logf(Lk[x]); }
   for(int a=0;a<N;a++) E[(size_t)a*N+a]=-60; for(int a=0;a<N;a++){f*e=&E[(size_t)a*N]; f m=-1e9; for(int b=0;b<N;b++) m=max(m,e[b]); for(int b=0;b<N;b++) e[b]=expf(max((f)tau*(e[b]-m),-60.f));}
   // sum-product for the perfect matching
   if(it==0||1){fill(nu.begin(),nu.end(),1.f/N);} vector<double> C(N); for(int q=0;q<25;q++){ for(int a=0;a<N;a++){double s=0; size_t o=(size_t)a*N; for(int b=0;b<N;b++) s+=E[o+b]*nu[o+b]; for(int b=0;b<N;b++) mu[o+b]=1/max(s-(double)E[o+b]*nu[o+b],1e-20);} fill(C.begin(),C.end(),0); for(int a=0;a<N;a++){size_t o=(size_t)a*N; for(int b=0;b<N;b++) C[b]+=E[o+b]*mu[o+b];} for(int a=0;a<N;a++){size_t o=(size_t)a*N; for(int b=0;b<N;b++) nu[o+b]=1/max(C[b]-(double)E[o+b]*mu[o+b],1e-20);} }
   for(int a=0;a<N;a++)for(int b=0;b<N;b++){size_t x=(size_t)a*N+b; double t=(double)E[x]*mu[x]*nu[x]; PS[x]+=t/(1+t); s2+=t/(1+t)*(t/(1+t)); }
   if(hr){vector<f> o(N); for(int a=0;a<N;a++){for(int b=0;b<N;b++){size_t x=(size_t)a*N+b; double t=(double)E[x]*mu[x]*nu[x]; o[b]=t/(1+t);} fwrite(o.data(),4,N,hr);} if(r==4) fclose(hr);}
   if(mode=="sim") for(int a=0;a<N;a++){size_t x=(size_t)a*N+su[r][a]; double t=(double)E[x]*mu[x]*nu[x]; ok+=t/(1+t);}
   vector<double> cs(N); for(int k=0;k<K;k++){ f*Lk=&L[(size_t)k*N*N]; const i8*d=D[k]; fill(cs.begin(),cs.end(),0); vector<f> w1((size_t)N),mb(5*N,0); vector<double> ms(N,0);
    for(int a=0;a<N;a++){size_t o=(size_t)a*N; const f*qa=&Q[IX(k,a,r,0)]; double s=0; for(int b=0;b<N;b++){w1[b]=E[o+b]*nu[o+b]/Lk[o+b]; s+=w1[b];} f is=1/s; double miss=0; for(int b=0;b<N;b++){f w=w1[b]*is; if(w<1e-6f) w=0; const f*qb=&Q[IX(k,b,r,1)]; for(int j=0;j<4;j++) W[4*b+j]=w*qb[j]; W[4*N+b]=w*qb[4]; miss+=w*qb[4];}
     f mo[5]; memset(acc.data(),0,5*N*4); f*ac=acc.data(); for(int i=0;i<5;i++){ if(i==4&&!t3){double q=0; for(int j=0;j<5*N;j++) q+=W[j]; mo[4]=q; continue;} const uint8_t*row=(const uint8_t*)d+(i<4?4L*a+i:4L*N+a)*S; double q=0; f wq=qa[i]; int J=t3?5*N:4*N; for(int j=0;j<J;j++){f v=LT[row[j]]; q+=W[j]*v; ac[j]+=wq*v;} mo[i]=q+(t3?0:miss);}
     f mm=0; for(int i=0;i<5;i++){mo[i]=logf(mo[i]+1e-4f); mm+=mo[i]/5;} f*Mo=&M[IX(k,a,r,0)]; // message from successor
     for(int i=0;i<5;i++) Mo[i]=damp*Mo[i]+(1-damp)*(mo[i]-mm);
     for(int b=0;b<N;b++){f w=E[o+b]*mu[o+b]/Lk[o+b]; ms[b]+=w; if(w<1e-9f) continue; for(int j=0;j<4;j++) mb[5*b+j]+=w*(ac[4*b+j]+(t3?0:qa[4])); mb[5*b+4]+=w*(t3?ac[4*N+b]:1);} }
    for(int b=0;b<N;b++){f mm=0,mo[5]; for(int j=0;j<5;j++){mo[j]=log(mb[5*b+j]/ms[b]+1e-4); mm+=mo[j]/5;} f*Mo=&M[IX(k,b,r,1)]; for(int j=0;j<5;j++) Mo[j]=damp*Mo[j]+(1-damp)*(mo[j]-mm);} }
  }
  double tl=0,pp=0; if(mode=="sim") for(int r=0;r<5;r++)for(int a=0;a<N;a++) tl+=min(1.f,PS[(size_t)a*N+su[r][a]]); for(auto v:PS) pp+=v*v; if(it<4||it%5==4||it==IT-1){printf("it %d sum p2 %.0f of %d, per round %.0f; assignment certainty %.3f",it+1,pp,5*N,s2,cert/(5.*N*K)); if(mode=="sim") printf(" | mass on true links %.3f (right round %.3f)",tl/(5*N),ok/(5*N)); printf(" %.0fs\n",el()); fflush(stdout);} }
 string out=arg("-out",""); if(out.size()){FILE*h=fopen(out.c_str(),"wb"); fwrite(PS.data(),4,PS.size(),h); fclose(h);} out=arg("-assign",""); if(out.size()){FILE*h=fopen(out.c_str(),"wb"); fwrite(M.data(),4,M.size(),h); fclose(h);} }
