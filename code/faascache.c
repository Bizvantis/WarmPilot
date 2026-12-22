/* Greedy-Dual-Size-Frequency keep-alive (FaasCache) under a global memory capacity.
 * faascache <tptr> <tapp> <mem_f32> <out> <S0> <cap GB>...   (events sorted by minute) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define T 20160
static float mem[40000];static double pr[40000];static int freq[40000],inv[40000],res[40000],idl[40000];
static int cmp(const void*a,const void*b){double x=pr[*(int*)a]-pr[*(int*)b];return x<0?-1:x>0;}
int main(int c,char**v){FILE*f;int n,i,s,k;static int tp[T+1];static int ta[40000];
  f=fopen(v[1],"rb");fread(tp,4,T+1,f);fclose(f);f=fopen(v[3],"rb");n=fread(mem,4,40000,f);fclose(f);
  FILE*o=fopen(v[4],"wb");int S0=atoi(v[5]);
  for(k=6;k<c;k++){double cap=atof(v[k])*1024,tot=0,clk=0;int*R=calloc(n*2,4);
    memset(res,0,sizeof res);memset(freq,0,sizeof freq);memset(inv,-1,sizeof inv);f=fopen(v[2],"rb");
    for(s=0;s<T;s++){int m=tp[s+1]-tp[s];fread(ta,4,m,f);
      for(i=0;i<m;i++){int a=ta[i];inv[a]=s;if(!res[a]){res[a]=1;freq[a]=0;tot+=mem[a];if(s>=S0)R[2*a]++;}
        freq[a]++;pr[a]=clk+freq[a]/mem[a];}
      if(tot>cap){int q=0;for(i=0;i<n;i++)if(res[i]&&inv[i]!=s)idl[q++]=i;qsort(idl,q,4,cmp);
        for(i=0;i<q&&tot>cap;i++){int a=idl[i];res[a]=0;tot-=mem[a];clk=pr[a];}}
      if(s>=S0)for(i=0;i<n;i++)if(res[i]&&inv[i]!=s)R[2*i+1]++;}
    fclose(f);fwrite(R,4,2*n,o);free(R);}
  fclose(o);return 0;}
