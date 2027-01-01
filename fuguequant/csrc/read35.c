// SPDX-License-Identifier: Apache-2.0
/* FugueQuant packet decoding and 32-coordinate Walsh transform.
   No teacher code, calibration, tokenizer, training or reference files. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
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
/* Keep d constant at the call site. The sixteen independent table loads
   can overlap without reordering any floating-point operations. */
static inline __attribute__((always_inline)) void cont(
        V *y,const uint8_t *p,int d,const uint32_t* tab,float beta) {
    I a[4];
    for(int t=0;t<d/8;t++)a[t]=_mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 16
#endif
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
/* Four history bits and four fresh bits identify a short run. The final run
   has only three fresh bits and uses the special palette for its last edge.
   Build 384 runs once per call, independent of weights and packet count. */
static inline void expand(float *lut,const float *tab,int d){
    int r=128/d, count=4/r;
    for(int i=0;i<384;i++) {
        for(int j=0;j<count;j++) {
            int last=(i>=256 && j==count-1);
            unsigned mask=(16u<<(r-last))-1;
            unsigned edge=((i&255)>>(j*r))&mask;
            lut[count*i+j]=tab[edge+last*(16<<r)];
        }
    }
}
static inline V ring128(const uint8_t *p,int i,const float *lut){
    unsigned head=i?(p[i-1]>>4):((p[15]>>3)&15);
    unsigned a=head|((p[i]&15)<<4);
    unsigned b=i==15?256+(p[i]&127):p[i];
    return _mm256_set_m128(_mm_loadu_ps(lut+4*b),_mm_loadu_ps(lut+4*a));
}
static inline V ring64(const uint8_t *p,int i,const float *lut){
    unsigned head=i?(p[i-1]>>4):((p[15]>>3)&15);
    unsigned a=head|((p[i]&15)<<4),b=p[i];
    unsigned c=(b>>4)|((p[i+1]&15)<<4);
    unsigned e=i==14?256+(p[i+1]&127):p[i+1];
    __m128 lo=_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(lut+2*a)));
    __m128 hi=_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(lut+2*c)));
    lo=_mm_loadh_pi(lo,(const __m64*)(lut+2*b));
    hi=_mm_loadh_pi(hi,(const __m64*)(lut+2*e));
    return _mm256_set_m128(hi,lo);
}
static inline void orbit(V *y,const uint8_t *p,int d,const float *lut){
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 16
#endif
    for(int i=0;i<d/8;i++)
        y[i]=d==128?ring128(p,i,lut):ring64(p,i*2,lut);
}
static inline float sum8(V x){
    __m128 y=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    y=_mm_add_ps(y,_mm_movehl_ps(y,y));
    return _mm_cvtss_f32(_mm_add_ss(y,_mm_shuffle_ps(y,y,1)));
}
/* Interleave two independent rows without changing summation order within
   either row. Each pair uses one query load per eight products. A complete
   row is either one or more whole packets, or an exact divisor of one. */
static inline __attribute__((always_inline)) void dot_pair(
        int d,const uint8_t *a,const uint8_t *b,V sa,V sb,
        const float *x,const float *lut,V *left,V *right){
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 16
#endif
    for(int i=0;i<d/8;i++){
        V w=_mm256_loadu_ps(x+8*i);
        V va=d==128?ring128(a,i,lut):ring64(a,i*2,lut);
        V vb=d==128?ring128(b,i,lut):ring64(b,i*2,lut);
        *left=_mm256_fmadd_ps(sa*va,w,*left);
        *right=_mm256_fmadd_ps(sb*vb,w,*right);
    }
}
static inline void store_pair(float *out,int add,V left,V right){
    float a=sum8(left),b=sum8(right);
    out[0]=add?out[0]+a:a;
    out[1]=add?out[1]+b:b;
}
/* For short rows at d=64 the two rows share one stored gain. */
static __attribute__((noinline)) void subrows64(
        int m,int cols,const uint8_t* p,const float* lut,
        float *out,const float *x,int add){
    int words=cols/64;
    for(int j=0;j<m;j++,p+=258){
        V scale=fv(gain(p+256));
        for(int t=0;t<16;t+=2*words,out+=2){
            V a=fv(0),b=fv(0);
            for(int k=0;k<words;k++){
                const uint8_t *lo=p+16*(t+k);
                dot_pair(64,lo,lo+16*words,scale,scale,x+64*k,lut,&a,&b);
            }
            store_pair(out,add,a,b);
        }
    }
}
static inline __attribute__((always_inline)) void fullrows(
        int d,int c,int m,int groups,const uint8_t* p,const float* lut,
        float *out,const float *x,int add){
    int stride=16*c+2;
    for(int row=0;row<m;row+=2*groups,p+=2*groups*stride,out+=2){
        V left=fv(0),right=fv(0);
        for(int j=0;j<groups;j++){
            const uint8_t *a=p+stride*j,*b=a+stride*groups;
            V sa=fv(gain(a+16*c)),sb=fv(gain(b+16*c));
            for(int k=0;k<c;k++){
                const float *cursor=x+(j*c+k)*d;
                dot_pair(d,a+16*k,b+16*k,sa,sb,cursor,lut,&left,&right);
            }
        }
        store_pair(out,add,left,right);
    }
}

/* m whole packets, with the same tie/rounding semantics as the v0.2 reader.
   For dot products, input is already rotated. Partial row sums at either
   end allow a matrix to span many rates and arbitrarily many I/O chunks. */
static inline __attribute__((always_inline)) int decode(
                         int d,int c,int segments,int cols,const uint8_t* p,const uint32_t *tab,
                         float beta,float *out,const float *x,int inverse,int at,int add){
    V y[16];
    int stride=16*c+2;
    if(x && !at && d>=64 && cols>=d){
        const float *lut=(const float*)tab;
        if(d==64 && cols<1024 && !(1024%cols)){
            subrows64(segments,cols,p,lut,out,x,add);
            return 0;
        }
        if(!(cols%(d*c))){
            int groups=cols/(d*c);
            int n=segments/(2*groups)*(2*groups);
            if(n){
                fullrows(d,c,n,groups,p,lut,out,x,add);
                if(n==segments)return 0;
                segments-=n;p+=stride*n;out+=n/groups;
            }
        }
    }
    V acc=fv(0), bad=fv(0);
    for(int z=0;z<segments;z++,p+=stride) {
        V s=fv(gain(p+16*c));
        for(int j=0;j<c;j+=(inverse && d==16)?2:1) {
            if(d<64)cont(y,p+16*j,d,tab,beta);
            else orbit(y,p+16*j,d,(const float*)tab);
            if(x) {
                for(int t=0;t<d/8;t++)acc=_mm256_fmadd_ps(s*y[t],_mm256_loadu_ps(x+at+8*t),acc);
                at+=d;
                if(at==cols){
                    float v=sum8(acc);
                    *out=add?*out+v:v;
                    ++out;acc=fv(0);at=0;
                }
            }else if(inverse){
                if(d==16)cont(y+2,p+16*(j+1),16,tab,beta);
                for(int t=0;t<d/8;t+=4) {
                    float block[32];
                    for(int k=0;k<4;k++)_mm256_storeu_ps(block+8*k,s*y[t+k]);
                    walsh32(block,out,1);
                    for(int k=0;k<4;k++) {
                        V a=_mm256_andnot_ps(fv(-0.f),_mm256_loadu_ps(out+8*k));
                        bad=_mm256_or_ps(bad,_mm256_cmp_ps(a,fv(FLT_MAX),_CMP_NLE_UQ));
                    }
                    out+=32;
                }
            }else{
                for(int t=0;t<d/8;t++)_mm256_storeu_ps(out+8*t,s*y[t]);
                out+=d;
            }
        }
    }
    if(add && at){*out+=sum8(acc);return 0;}
    return at || _mm256_movemask_ps(bad);
}
ENTRY int read35(int d,int m,int cols,const uint8_t* p,const uint32_t *tab,float beta,float *out,const float *x){
    if(m<1||m>1000000||cols<1||d<=0||cols%d)return -1;
    float lut[384*4];
    if(d==64 || d==128){
        expand(lut,(const float*)tab,d);
        tab=(const uint32_t*)lut;
    }
#define RUN(D,C,X) decode(D,C,m,cols,p,tab,beta,out,X,0,0,0)
#define CASE(D,C) case D: if(x)return RUN(D,C,x);else return RUN(D,C,NULL);
    switch(d){CASE(16,16) CASE(32,8) CASE(64,16) CASE(128,1) default:return -2;}
#undef CASE
#undef RUN
}

/* Optional extensions to ABI 101. read35 still takes the compact palette.
   For the new calls, expand a long-code palette once per backend and reuse
   it across even the smallest row reads. Short codes use the existing LUT. */
ENTRY int fq_expand(int d,const float *palette,float *lut,int capacity) {
    if((d!=64 && d!=128) || capacity!=384*(d/32))return -1;
    expand(lut,palette,d);
    return 0;
}
static inline int words_per_packet(int d) {
    switch(d){case 16:case 64:return 16;case 32:return 8;case 128:return 1;default:return 0;}
}
ENTRY int fq_validate(int d,int m,const uint8_t *p,const uint32_t *tab) {
    int c=words_per_packet(d);
    if(!c || m<1 || m>65536)return -1;
    U limit=d<64?wide((const uint8_t*)(tab+4096*d)):(((U)1<<127)-1);
    for(int i=0;i<m;i++,p+=16*c+2){
        float s=gain(p+16*c);
        if(!isfinite(s)||s<0)return 1;
        for(int j=0;j<c;j++)if(wide(p+16*j)>=limit)return 2;
    }
    return 0;
}

ENTRY int fq_decode(int d,int m,const uint8_t *p,const uint32_t *tab,float beta,float *out){
    if(m<1 || m>65536)return -1;
#define CASE(D,C) case D: return decode(D,C,m,0,p,tab,beta,out,NULL,1,0,0);
    switch(d){CASE(16,16) CASE(32,8) CASE(64,16) CASE(128,1) default:return -2;}
#undef CASE
}

/* p has already been checked by fq_validate. No decoded matrix is needed.
   A row or an expert can start inside a Walsh block. In that case invert
   exactly one packet at a time and contract only its requested positions. */
ENTRY int fq_matvec(int d,int m,int cols,int at,int skip,int count,
                    const uint8_t *p,const uint32_t *tab,float beta,
                    const float *x,const float *rot,float *out){
    int c=words_per_packet(d);
    if(!c || m<1 || m>65536 || cols<=0 || at<0 || at>=cols)return -1;
    int span=d*c;
    if(skip<0 || skip>=span || count<=0 || count>m*span-skip)return -1;
    if(rot && !(cols%32) && !(cols%d) && !(at%32) && !(at%d) && !skip && count==m*span) {
#define CASE(D,C) case D: return decode(D,C,m,cols,p,tab,beta,out,rot,0,at,1);
        switch(d){CASE(16,16) CASE(32,8) CASE(64,16) CASE(128,1)}
#undef CASE
    }
    float block[1024];
    while(count){
        int rc;
#define CASE(D,C) case D: rc=decode(D,C,1,0,p,tab,beta,block,NULL,1,0,0);break;
        switch(d){CASE(16,16) CASE(32,8) CASE(64,16) CASE(128,1) default:return -1;}
#undef CASE
        if(rc)return rc;
        int n=span-skip<count?span-skip:count;
        const float *q=block+skip;
        count-=n;
        while(n){
            int take=cols-at<n?cols-at:n;
            V acc=fv(0);
            int j=0;
            for(;j+8<=take;j+=8)
                acc=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(x+at+j),acc);
            float y=sum8(acc);
            for(;j<take;j++)y+=q[j]*x[at+j];
            *out+=y;
            at+=take;q+=take;n-=take;
            if(at==cols){at=0;out++;}
        }
        p+=16*c+2;
        skip=0;
    }
    return 0;
}
