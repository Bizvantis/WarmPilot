/* Minute-resolution replay of the Azure Functions 2019 trace.
 *
 * Convention shared by every policy: before minute s the controller, using only
 * information up to minute s-1, decides whether application a is resident in s.
 *   cold start   : a is invoked in s and is not resident
 *   wasted minute: a is resident in s and is not invoked
 *   background load: resident in s, not resident and not invoked in s-1
 *
 * sim policies <ptr> <minute> <S0> <S1> <out>      baseline policies, per app
 * sim rows <ptr> <minute> <trig> <S0> <S1> <pp> <pn> <seed> <stats>  feature rows on stdout
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <io.h>
#define T 20160
#define GMAX 2880
#define HB 1441
#ifndef DOW
#define DOW 0   /* weekday of day 1, 0 = Monday; the 2021 trace starts on a Sunday (-DDOW=6) */
#endif
typedef long long ll;
static void die(const char*m){fprintf(stderr,"%s\n",m);exit(1);}
static FILE*xopen(const char*p,const char*m){FILE*f=fopen(p,m);if(!f)die(p);return f;}
static int napps; static int *ptr; static FILE*fm;
static unsigned char act[T]; static int C[T+1]; static int ev[T]; static int nev;
static void load_ptr(const char*p){FILE*f=xopen(p,"rb");fseek(f,0,SEEK_END);napps=ftell(f)/4-1;
  rewind(f);ptr=malloc(4*(napps+1));fread(ptr,4,napps+1,f);fclose(f);}
static void load_app(int a){int i;nev=ptr[a+1]-ptr[a];if((int)fread(ev,4,nev,fm)!=nev)die("read");
  memset(act,0,T);for(i=0;i<nev;i++)act[ev[i]]=1;C[0]=0;for(i=0;i<T;i++)C[i+1]=C[i]+act[i];}
/* applications active from this minute on are replayed; set ACTIVE_FROM to evaluate single days of the test period */
static int active_from(int S0){const char*e=getenv("ACTIVE_FROM");return e?atoi(e):S0;}
static int cmpi(const void*a,const void*b){return *(int*)a-*(int*)b;}

/* ---------- SPES-style rule-based categorisation (application level) ---------- */
typedef struct{int type;int np;int pred[8];int lo,hi;}Spes; /* pred are offsets (WT+1) */
enum{UNK,ALWAYS,REG,APPRO,DENSE,SUCC,PULSED,POSS};
static int tmp[T],wt[T];
static int topmodes(int*s,int n,int k,int minc,int*out,int*cov){ /* s sorted */
  int vals[8],cnts[8],m=0,i=0,j;*cov=0;
  while(i<n){int c=1;while(i+c<n&&s[i+c]==s[i])c++;
    if(c>=minc){for(j=m;j>0&&cnts[j-1]<c;j--)if(j<k){vals[j]=vals[j-1];cnts[j]=cnts[j-1];}
      if(j<k){vals[j]=s[i];cnts[j]=c;if(m<k)m++;}}
    i+=c;}
  for(j=0;j<m;j++){out[j]=vals[j];*cov+=cnts[j];}return m;}
static int regular(int*w,int n,int*med){int i;double s=0,q=0;if(n<3)return 0;
  memcpy(tmp,w,4*n);qsort(tmp,n,4,cmpi);*med=tmp[n/2];
  for(i=0;i<n;i++){s+=w[i];q+=(double)w[i]*w[i];}
  s/=n;q=sqrt(fmax(0,q/n-s*s))/s;
  return tmp[(int)(0.95*(n-1))]-tmp[(int)(0.05*(n-1))]<=1||q<=0.01;}
static int classify(int from,int to,Spes*o){ /* history [from,to) */
  int n=0,i,last=-1,first=-1,sum=0,minat=1<<30,at=0,med,cov;
  o->type=UNK;o->np=0;
  for(i=from;i<to;i++){if(act[i]){if(last>=0&&i-last>1){wt[n++]=i-last-1;sum+=i-last-1;if(at<minat)minat=at;at=0;}
      if(first<0)first=i;last=i;at++;}}
  if(first<0)return 0;
  sum+=to-1-last;
  if(sum<=0.001*(to-from)){o->type=ALWAYS;return 1;}
  if(regular(wt,n,&med)||(n>4&&regular(wt+1,n-2,&med))){o->type=REG;o->np=1;o->pred[0]=med+1;return 1;}
  if(n>=5){ /* merge small waits adjacent to the mode, then re-test */
    static int w2[T];int m,k=0,acc=0,md[1];memcpy(tmp,wt,4*n);qsort(tmp,n,4,cmpi);topmodes(tmp,n,1,1,md,&cov);m=md[0];
    for(i=0;i<n;i++){if(wt[i]>=0.9*m){w2[k++]=wt[i];}else{acc=wt[i];if(k&&w2[k-1]+acc<=1.02*m+1)w2[k-1]+=acc;else w2[k++]=acc;}}
    if(m>5&&regular(w2,k,&med)){o->type=REG;o->np=1;o->pred[0]=med+1;return 1;}
    memcpy(tmp,wt,4*n);qsort(tmp,n,4,cmpi);
    o->np=topmodes(tmp,n,3,1,o->pred,&cov);
    if(cov>=0.9*n){o->type=APPRO;for(i=0;i<o->np;i++)o->pred[i]++;return 1;}
    if(tmp[(int)(0.9*(n-1))]<=5){int lo=1<<30,hi=0;o->type=DENSE;for(i=0;i<o->np;i++){if(o->pred[i]<lo)lo=o->pred[i];if(o->pred[i]>hi)hi=o->pred[i];}
      o->lo=lo+1;o->hi=hi+1;return 1;}
    if(minat>=3){o->type=SUCC;return 1;}
  }
  o->np=0;return 0;}
static int spes_warm(const Spes*o,int g,int tp,int tg){int i,gu=(o->type==DENSE||o->type==PULSED)?tg:1;
  if(o->type==ALWAYS)return 1;
  if(g-1<gu)return 1; /* idle time so far below give-up threshold */
  if(o->type==DENSE)return g>=o->lo-tp&&g<=o->hi+tp;
  for(i=0;i<o->np;i++)if(abs(g-o->pred[i])<=tp)return 1;
  return 0;}
static void spes_fit(int now,int tp,int tg,Spes*o){
  int d=now/1440,k;for(k=0;k<=d/2;k++)if(classify(k*1440,now,o))return;
  /* indeterminate: choose pulsed or possible by validation on the last day */
  {int n=0,i,last=-1,cov,cs[2]={0,0},wm[2]={0,0};Spes a,b;
   for(i=0;i<now;i++)if(act[i]){if(last>=0&&i-last>1)wt[n++]=i-last-1;last=i;}
   memset(&a,0,sizeof a);memset(&b,0,sizeof b);a.type=PULSED;b.type=POSS;
   if(last<0){o->type=UNK;o->np=0;return;}
   memcpy(tmp,wt,4*n);qsort(tmp,n,4,cmpi);b.np=topmodes(tmp,n,5,2,b.pred,&cov);for(i=0;i<b.np;i++)b.pred[i]++;
   if(!b.np){*o=a;return;}
   last=-1;for(i=0;i<now;i++){if(i>=now-1440&&last>=0){int wa=spes_warm(&a,i-last,tp,tg),wb=spes_warm(&b,i-last,tp,tg);
       if(act[i]){cs[0]+=!wa;cs[1]+=!wb;}else{wm[0]+=wa;wm[1]+=wb;}}
     if(act[i])last=i;}
   if(cs[0]<=cs[1]&&wm[0]<=wm[1])*o=a;else if(cs[1]<=cs[0]&&wm[1]<=wm[0])*o=b;
   else{int lo=cs[0]<cs[1]?0:1,hi=1-lo;double dc=(cs[hi]-cs[lo])/fmax(1,cs[lo]),dw=(wm[lo]-wm[hi])/fmax(1,wm[hi]);
     int pick=(dc*0.5<=dw)?hi:lo; /* larger relative memory saving wins unless cold starts rise faster */
     *o=pick?b:a;}
  }}

/* ---------- Hybrid histogram policy (Shahrad et al.) ---------- */
typedef struct{int range;int h[HB];int tot,oob;double sq;int pw,end;double rec[8];int nr;}HHP;
static void hhp_add(HHP*p,int g){if(g>p->range){p->oob++;}else{p->sq+=2.0*p->h[g]+1;p->h[g]++;p->tot++;}
  p->rec[p->nr%8]=g;p->nr++;}
static void hhp_window(HHP*p){int i,c=0,hd=-1,tl=0,n=p->tot+p->oob;double mean,cv;
  p->pw=0;p->end=p->range; /* default: standard keep-alive over the histogram range */
  if(n>=4&&p->oob>0.5*n){ /* forecast for out-of-bounds applications, 15% margin */
    double s=0;int k=p->nr<8?p->nr:8;for(i=0;i<k;i++)s+=p->rec[i];s/=k;p->pw=(int)(0.85*s);p->end=(int)ceil(1.15*s);return;}
  if(p->tot<4)return;
  mean=(double)p->tot/p->range;cv=sqrt(fmax(0,p->sq/p->range-mean*mean))/mean;
  if(cv<2)return;
  for(i=1;i<=p->range;i++){c+=p->h[i];if(hd<0&&c>=0.05*p->tot)hd=i;if(c>=0.99*p->tot){tl=i;break;}}
  p->pw=(int)floor(0.9*hd);if(p->pw<=1)p->pw=0;p->end=(int)ceil(1.1*tl);}

#define NFIX 12
static const int FIX[NFIX]={1,2,3,5,10,15,20,30,60,120,240,480};
#define NH 5
static const int HR[NH]={30,60,120,240,480};
#define NS 8
static const int SP[NS][2]={{0,1},{1,2},{1,5},{2,5},{2,10},{3,20},{4,40},{5,90}};
#define NP (NFIX+NH+NS)

static void policies(int S0,int S1,const char*out){FILE*fo=xopen(out,"wb");int a,s,p;
  static HHP h[NH];static Spes sp[NS];
  for(a=0;a<napps;a++){int res[NP][3],prevw[NP],last=-1,types;memset(res,0,sizeof res);memset(prevw,0,sizeof prevw);
    load_app(a);memset(h,0,sizeof h);memset(sp,0,sizeof sp);for(p=0;p<NH;p++)h[p].range=HR[p];types=0;
    if(nev&&ev[nev-1]>=active_from(S0))for(s=0;s<S1;s++){
      if(s>=S0&&s%1440==0){for(p=0;p<NS;p++)spes_fit(s,SP[p][0],SP[p][1],&sp[p]);if(s==S0)types=sp[3].type;}
      if(s>=S0){int g=last<0?0:s-last;
        for(p=0;p<NP;p++){int w=0;
          if(g){if(p<NFIX)w=g<=FIX[p];
            else if(p<NFIX+NH){HHP*q=&h[p-NFIX];w=g>q->pw&&g<=q->end;}
            else w=spes_warm(&sp[p-NFIX-NH],g,SP[p-NFIX-NH][0],SP[p-NFIX-NH][1]);}
          if(act[s])res[p][0]+=!w;else res[p][1]+=w;
          if(w&&!prevw[p]&&!act[s-1])res[p][2]++;
          prevw[p]=w;}}
      if(act[s]){if(last>=0)for(p=0;p<NH;p++)hhp_add(&h[p],s-last);last=s;for(p=0;p<NH;p++)hhp_window(&h[p]);}
    }
    fwrite(&types,4,1,fo);fwrite(res,4,NP*3,fo);}
  fclose(fo);}

/* ---------- feature rows for the hazard model ---------- */
#define NF 36
static unsigned rs;static double rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs/4294967296.0;}
static int win(int lo,int hi){if(lo<0)lo=0;if(hi>T)hi=T;return hi>lo?C[hi]-C[lo]:0;} /* active minutes in [lo,hi) */
static float frac(int s,int per,int k,int half){int i,n=0,c=0;for(i=1;i<=k;i++){int u=s-per*i;if(u-half<0||u+half>=s)continue;n++;c+=win(u-half,u+half+1)>0;}
  return n?(float)c/n:NAN;}
static void rows(const char*trigf,int S0,int S1,double pp,double pn,const char*stats){
  FILE*ft=xopen(trigf,"rb"),*fs=xopen(stats,"wb");int a,s,i;static float buf[4096][NF+3];int nb=0;
  static int H[HB+8];static char ob[1<<20];setvbuf(stdout,ob,_IOFBF,1<<20);_setmode(_fileno(stdout),_O_BINARY);
  for(a=0;a<napps;a++){int tr[7],st[4]={0,0,0,0},last=-1,first=-1,tot=0,ge=0,nr=0;static int R[16];
    fread(tr,4,7,ft);load_app(a);memset(H,0,sizeof H);
    if(nev)for(s=0;s<S1;s++){
      int g=last<0?0:s-last;
      /* ge = number of past gaps >= g */
      if(g==1)ge=tot;else if(g>1&&g<=HB)ge-=H[g-1];
      if(s>=S0){
        if(act[s])st[0]++;
        if(g&&s>=60&&C[s]-C[s-60]>=57){st[1]++;if(!act[s])st[2]++;}      /* hot fast path: resident */
        else if(!g||g>GMAX){if(act[s])st[3]++;}                           /* never resident */
        else if((act[s]?pp:pn)>=1||rnd()<(act[s]?pp:pn)){
          float*f=buf[nb];int k=nr<16?nr:16,eq=0,gg=0,nx=0,q;double m=0,v=0;int gi=g<HB?g:HB;
          int hg=gi<HB?H[gi]:0,sm=0,fu=0;
          for(q=-2;q<=2;q++)if(gi+q>=1&&gi+q<HB)sm+=H[gi+q];
          for(q=1;q<=10;q++)if(gi+q<HB)fu+=H[gi+q];
          for(i=0;i<k;i++){double l=log(R[i]);m+=l;v+=l*l;if(R[i]>=g){gg++;eq+=R[i]<=g+1;nx+=R[i]==g;}}
          if(k){m/=k;v=sqrt(fmax(0,v/k-m*m));}
          i=0;f[i++]=a;f[i++]=s;f[i++]=act[s];
          f[i++]=g;f[i++]=(float)hg/(ge+1);f[i++]=(float)sm/(ge+1);f[i++]=(float)fu/(ge+1);f[i++]=log(1+ge);f[i++]=log(1+tot);
          f[i++]=tot?(float)ge/tot:NAN;
          f[i++]=k?(float)nx/(gg+1):NAN;f[i++]=k?(float)eq/(gg+1):NAN;f[i++]=k?(float)gg/k:NAN;
          f[i++]=k?m:NAN;f[i++]=k>1?v:NAN;
          f[i++]=nr>0?g-R[(nr-1)%16]:NAN;f[i++]=nr>1?g-R[(nr-2)%16]:NAN;f[i++]=nr>2?g-R[(nr-3)%16]:NAN;
          f[i++]=win(s-10,s);f[i++]=win(s-60,s);f[i++]=win(s-360,s);f[i++]=win(s-1440,s);
          f[i++]=frac(s,5,12,0);f[i++]=frac(s,15,16,0);f[i++]=frac(s,30,16,0);f[i++]=frac(s,60,24,0);f[i++]=frac(s,60,24,2);
          f[i++]=frac(s,1440,3,0);f[i++]=frac(s,1440,3,2);f[i++]=frac(s,1440,3,15);
          f[i++]=s%60;f[i++]=(s/60)%24;f[i++]=((s/1440+DOW)%7)>=5;
          f[i++]=s-first<2880?s-first:2880;
          f[i++]=tr[1]>0;f[i++]=tr[0]>0;f[i++]=tr[3]>0;f[i++]=(tr[2]>0)+2*(tr[4]>0)+4*(tr[5]>0)+8*(tr[6]>0);
          f[i++]=(tr[1]>0&&!(tr[0]|tr[2]|tr[3]|tr[4]|tr[5]|tr[6]));
          if(i!=NF+3)die("nf");
          if(++nb==4096){fwrite(buf,sizeof buf[0],nb,stdout);nb=0;}
        }}
      if(act[s]){if(last>=0){int gg=s-last;if(gg<HB)H[gg]++;else H[HB]++;tot++;R[nr%16]=gg;nr++;}else first=s;last=s;}
    }
    fwrite(st,4,4,fs);}
  if(nb)fwrite(buf,sizeof buf[0],nb,stdout);fflush(stdout);fclose(fs);}

/* ---------- per-application cost-optimal window from its own histogram ----------
 * Cost of staying resident over offsets a..b is sum_{g=a..b} [ N(gap>g) - K*N(gap=g) ] + const,
 * so the best single window is a minimum-sum subarray (Kadane). K = minutes of this
 * application's memory that one cold start is worth. Refit hourly; with fewer than 4 gaps the
 * break-even (ski-rental) keep-alive of K minutes is used. */
#define NK 10
static const double KV[NK]={1,2,5,10,20,40,80,160,320,640};
static void costwin(int S0,int S1,const char*memf,const char*out){FILE*fo=xopen(out,"wb"),*fq=xopen(memf,"rb");
  float*mem=malloc(4*napps);double mm=0;int a,s,k,i;static int H[HB+1];
  fread(mem,4,napps,fq);fclose(fq);for(a=0;a<napps;a++)mm+=mem[a];mm/=napps;
  for(a=0;a<napps;a++){int res[NK][3],pv[NK],A[NK],B[NK],last=-1,tot=0;memset(res,0,sizeof res);memset(pv,0,sizeof pv);
    load_app(a);memset(H,0,sizeof H);for(k=0;k<NK;k++){double K=KV[k]*mm/mem[a];A[k]=1;B[k]=(int)(K+.5);}
    if(nev&&ev[nev-1]>=active_from(S0))for(s=0;s<S1;s++){
      if(s>=S0&&s%60==0&&tot>=4)for(k=0;k<NK;k++){double K=KV[k]*mm/mem[a],best=0,cur=0;int st=1,sv=tot;A[k]=1;B[k]=0;
          for(i=1;i<HB;i++){sv-=H[i];if(cur>=0){cur=0;st=i;}cur+=sv-K*H[i];if(cur<best){best=cur;A[k]=st;B[k]=i;}}}
      if(s>=S0){int g=last<0?0:s-last;for(k=0;k<NK;k++){int w=g&&g>=A[k]&&g<=B[k];
          if(act[s])res[k][0]+=!w;else res[k][1]+=w;if(w&&!pv[k]&&!act[s-1])res[k][2]++;pv[k]=w;}}
      if(act[s]){if(last>=0){int g=s-last;H[g<HB?g:HB]++;tot++;}last=s;}}
    fwrite(res,4,NK*3,fo);}
  fclose(fo);}

int main(int c,char**v){if(c<6)die("usage");load_ptr(v[2]);fm=xopen(v[3],"rb");
  if(!strcmp(v[1],"policies"))policies(atoi(v[4]),atoi(v[5]),v[6]);
  else if(!strcmp(v[1],"costwin"))costwin(atoi(v[4]),atoi(v[5]),v[6],v[7]);
  else{rs=atoi(v[9]);rows(v[4],atoi(v[5]),atoi(v[6]),atof(v[7]),atof(v[8]),v[10]);}
  return 0;}
