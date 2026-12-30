// SPDX-License-Identifier: Apache-2.0
/* FugueQuant packet decoding and 32-coordinate Walsh transform.
   No teacher code, calibration, tokenizer, training or reference files. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifdef _WIN32
#define ENTRY __declspec(dllexport)
#else
#define ENTRY
#endif
typedef unsigned __int128 U;
typedef __m256 V;
typedef __m256i I;
static inline U wide(const uint8_t *a) {U x;memcpy(&x,a,16);return x;}
static inline float gain(const uint8_t *p) {uint16_t h;memcpy(&h,p,2);return _cvtsh_ss(h);}
static inline V fv(float f){return _mm256_set1_ps(f);}
static inline I iv(int a){return _mm256_set1_epi32(a);}
static inline V sign8(V x,int i){
    I b=_mm256_setr_epi32(31,30,29,28,27,26,25,24);
    I m=_mm256_sllv_epi32(iv((0x3a7df192u>>i)),b);
    return _mm256_xor_ps(x,_mm256_castsi256_ps(_mm256_and_si256(m,iv((int)0x80000000))));
}
static inline V butterfly8(V x){
    V y=_mm256_permute_ps(x,177);
    x=_mm256_blend_ps(x+y,y-x,170);
    y=_mm256_permute_ps(x,78);
    x=_mm256_blend_ps(x+y,y-x,204);
    y=_mm256_permute2f128_ps(x,x,1);
    return _mm256_blend_ps(x+y,y-x,240);
}
static inline void walsh32(const float *w,float *out,int transpose){
    V a=_mm256_loadu_ps(w), b=_mm256_loadu_ps(w+8), c=_mm256_loadu_ps(w+16), d=_mm256_loadu_ps(w+24);
    if(!transpose){a=sign8(a,0);b=sign8(b,8);c=sign8(c,16);d=sign8(d,24);}
    a=butterfly8(a);b=butterfly8(b);c=butterfly8(c);d=butterfly8(d);
    V l=a+b,r=a-b,u=c+d,v=c-d, inv=fv(.1767766952966369f);
    a=(l+u)*inv;b=(r+v)*inv;c=(l-u)*inv;d=(r-v)*inv;
    if(transpose){a=sign8(a,0);b=sign8(b,8);c=sign8(c,16);d=sign8(d,24);}
    _mm256_storeu_ps(out,a);_mm256_storeu_ps(out+8,b);_mm256_storeu_ps(out+16,c);_mm256_storeu_ps(out+24,d);
}
ENTRY int transform(const float* p,float* out,int n,int inverse) {
    if(n<1||n%32)return -1;
    for(int j=0;j<n;j+=32)walsh32(p+j,out+j,inverse);
    return 0;
}
static inline U addmod(U a,U b,U q){U s=a+b;return s>=q?s-q:s;}
/* Rare branch near a centered wrap. Both operands are less than 2^127. */
static __attribute__((noinline)) V repair(V u,int mask,const uint8_t* p,const uint8_t* data,int off) {
    U k=wide(p),q=wide(data);
    float x[8];_mm256_storeu_ps(x,u);
    while(mask){
        int t=__builtin_ctz((unsigned)mask);mask&=mask-1;
        U g=wide(data+16*(off+t+1)),r=0,b=k;
        while(b){if(b&1)r=addmod(r,g,q);g=addmod(g,g,q);b>>=1;}
        x[t]=(2*r>q)?-.5f:.5f;
    }
    return _mm256_loadu_ps(x);
}
static inline void cont(V *y,const uint8_t *p,int d,const uint32_t* tab,float beta) {
    I a[4];
    for(int t=0;t<d/8;t++)a[t]=_mm256_setzero_si256();
    for(int j=0;j<16;j++) {
        const uint32_t* b=tab+(256*j+(int)p[j])*d;
        for(int t=0;t<d/8;t++) a[t]=_mm256_add_epi32(a[t],_mm256_loadu_si256((const I*)(b+8*t)));
    }
    for(int t=0;t<d/8;t++){
        V v=_mm256_cvtepi32_ps(a[t])*fv(0x1p-32f);
        I dif=_mm256_sub_epi32(a[t],iv((int)0x80000000));
        I test=_mm256_cmpgt_epi32(iv(10),_mm256_abs_epi32(dif));
        I zero=_mm256_cmpeq_epi32(a[t],iv(0));
        int mask=_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_andnot_si256(zero,test)));
        if(__builtin_expect(mask!=0,0))v=repair(v,mask,p,(const uint8_t*)(tab+4096*d),t*8);
        y[t]=_mm256_fmadd_ps(fv(beta)*v,v*v,v);
    }
}
static inline void orbit(V *y,const uint8_t *p,int d,const float *tab){
    int r=128/d;
    I shifts=_mm256_setr_epi32(0,r,2*r,3*r,4*r,5*r,6*r,7*r);
    int mask=(16<<r)-1;
    for(int j=0;j<d/8;j++){
        int k=j*r;
        unsigned w=(k? p[k-1]>>4 : (p[15]>>3)&15) | ((unsigned)p[k]<<4);
        if(r==2)w|=(unsigned)p[k+1]<<12;
        I ix=_mm256_and_si256(_mm256_srlv_epi32(iv(w),shifts),iv(mask));
        if(j==d/8-1)ix=_mm256_add_epi32(ix,_mm256_setr_epi32(0,0,0,0,0,0,0,mask+1));
        y[j]=_mm256_i32gather_ps(tab,ix,4);
    }
}
static inline float sum8(V x){
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    y=_mm_add_ps(y,_mm_movehl_ps(y,y));
    return _mm_cvtss_f32(_mm_add_ss(y,_mm_shuffle_ps(y,y,1)));
}
/* matvec mode writes one output number per row, with already rotated inputs.
   Non-matvec mode outputs decoded weights in the rotated chart. */
static inline int decode(int d,int c,int segments,int cols,const uint8_t* p,const uint32_t *tab,
                         float beta,float *out,const float *x){
    V y[16];
    int stride=16*c+2;
    int at=0;
    V acc=fv(0);
    for(int z=0;z<segments;z++,p+=stride) {
        V s=fv(gain(p+16*c));
        for(int j=0;j<c;j++) {
            if(d<64)cont(y,p+16*j,d,tab,beta);
            else orbit(y,p+16*j,d,(const float*)tab);
            if(x) {
                for(int t=0;t<d/8;t++)acc=_mm256_fmadd_ps(s*y[t],_mm256_loadu_ps(x+at+8*t),acc);
                at+=d;
                if(at==cols){*out++=sum8(acc);acc=fv(0);at=0;}
            }else{
                for(int t=0;t<d/8;t++)_mm256_storeu_ps(out+8*t,s*y[t]);
                out+=d;
            }
        }
    }
    return at?1:0;
}
ENTRY int read35(int d,int m,int cols,const uint8_t* p,const uint32_t *tab,float beta,float *out,const float *x){
    if(m<1||m>1000000||cols<1||d<=0||cols%d)return -1;
#define RUN(D,C,X) decode(D,C,m,cols,p,tab,beta,out,X)
#define CASE(D,C) case D: if(x)return RUN(D,C,x);else return RUN(D,C,0);
    switch(d){CASE(16,16) CASE(32,8) CASE(64,16) CASE(128,1) default:return -2;}
}
