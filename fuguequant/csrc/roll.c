// SPDX-License-Identifier: Apache-2.0
/* 127-bit rational circle. The top bits of each projected residue overlap the
   following projections. Search a closed walk with a short seam, independently
   for each column of eight vectors. No tensor has been measured to set levels. */
#include "lift.c"
static inline float word_f(const float *palette,int R,int t,int e) {
    return palette[((t==R)?0:16*(1<<R))+e];
}
#define WRAPX 0
static inline void code8(V* v,V *out,const int d,const int R,const float *palette,
                         float gamma, uint8_t *z,int stride,int passes) {
    const int L=4, N=16;
    V f[16], ff[16]; I path[128][16];
    for(int h=0;h<N;h++)f[h]=F(0);
    V tmp[16]; I end=_mm256_setzero_si256();
    for(int pass=0;pass<passes;pass++){
        for(int i=0;i<d;i++) {
            int r=R-(i==d-1);
            V w=v[i];
            for(int h=0;h<N;h++) {
                int e=h<<r;
                V a=F(gamma*word_f(palette,R,r,e));
                V err=w-a;
                V cost=_mm256_fmadd_ps(err,err,f[e&15]);
                I at=_mm256_set1_epi32(e);
                for(int j=1;j<(1<<r);j++) {
                    a=F(gamma*word_f(palette,R,r,e+j));
                    err=w-a;
                    V t=_mm256_fmadd_ps(err,err,f[(e+j)&15]);
                    V better=less(t,cost);
                    cost=min8(cost,t);
                    at=_mm256_blendv_epi8(at,_mm256_set1_epi32(e+j),_mm256_castps_si256(better));
                }
                ff[h]=cost;
                if(pass==passes-1) path[i][h]=at;
            }
            for(int h=0;h<N;h++)f[h]=ff[h];
        }
        if(!pass) {
            V loss=f[0];
            for(int h=1;h<N;h++) {
                V b=less(f[h],loss);loss=min8(f[h],loss);
                end=_mm256_blendv_epi8(end,_mm256_set1_epi32(h),_mm256_castps_si256(b));
            }
            if(passes>1)for(int h=0;h<N;h++){
                I eq=_mm256_cmpeq_epi32(end,_mm256_set1_epi32(h));
                f[h]=choose(_mm256_castsi256_ps(eq),F(0),F(1.e20f));
            }
        }
    }
    int state[8];
    _mm256_storeu_si256((I*)state,end);
    U k[8]={0};
    for(int i=d-1;i>=0;i--){
        int p=i*R;
        const int *t=(const int *)(const void*)path[i];
        for(int lane=0;lane<8;lane++){
            int h=state[lane],e=t[8*h+lane];
            k[lane]|=(U)(e>>L)<<p;
            state[lane]=e&15;
        }
    }
    for(int lane=0;lane<8;lane++){
        if(k[lane]==(((U)1<<127)-1))k[lane]^=1;
        put128(z+stride*lane,k[lane]);
        state[lane]=(int)(k[lane]>>123);
    }
    for(int i=0;i<d;i++){
        int r=R-(i==d-1); float vv[8];
        for(int lane=0;lane<8;lane++){
            int e=state[lane]+((int)(k[lane] & ((1u<<r)-1u))<<L);
            k[lane]>>=r;
            state[lane]=e>>r;
            vv[lane]=word_f(palette,R,r,e);
        }
        out[i]=_mm256_loadu_ps(vv);
    }
}
static inline int block(const int rows,const int d,const int c,const float *table,float gamma,
                        float preserve,int passes,const uint16_t *x,uint8_t *z,double *stats){
    int span=d*c,stride=16*c+2;
    V h[1024],a[128]; double sq=0,err=0,total=0;
    for (int row=0;row<rows;row+=8){
        V xx=F(0);
        for(int j=0;j<span;j+=8) {
            for(int k=0;k<8;k++){
                __m128i raw=_mm_loadu_si128((const __m128i*)(const void*)(x+(row+k)*span+j));
                h[j+k]=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw),16));
            }
            transpose(h+j);
            for(int k=0;k<8;k++){h[j+k]=flip(h[j+k],j+k);xx+=h[j+k]*h[j+k];}
        }
        V norm=_mm256_sqrt_ps(max8(F(1.e-32f),xx*F(1.f/span)));
        V inv=F(.1767766952966369f)/norm;
        for(int j=0;j<span;j+=32){
            had32(h+j);
            for(int i=j;i<j+32;i++)h[i]*=inv;
        }
        V xz=F(0),zz=F(0);
        for(int j=0;j<c;j++) {
            code8(h+j*d,a,d,128/d,table,gamma,z+row*stride+j*16,stride,passes);
            for(int i=0;i<d;i++){xz=_mm256_fmadd_ps(h[j*d+i],a[i],xz);zz=_mm256_fmadd_ps(a[i],a[i],zz);}
        }
        V denom=max8(F(1.e-18),zz);
        V amp=F(1-preserve)*max8(F(0),xz)/denom+F(preserve)*_mm256_sqrt_ps(F(span)/denom);
        V b=_mm256_cvtph_ps(_mm256_cvtps_ph(norm*amp,0));
        V cost=b*_mm256_fmsub_ps(b,zz,F(2)*norm*xz);
        uint16_t a16[8]; _mm_storeu_si128((__m128i*)(void*)a16,_mm256_cvtps_ph(b,0));
        float power[8],loss[8],ret[8];
        _mm256_storeu_ps(power,xx); _mm256_storeu_ps(loss,cost);_mm256_storeu_ps(ret,b*b*zz);
        for(int lane=0;lane<8;lane++){
            if (!isfinite(power[lane]) || !isfinite(loss[lane]) || (a16[lane]&0x7c00)==0x7c00) return row+lane+1;
            sq+=power[lane];err+=(double)power[lane]+loss[lane];total+=ret[lane];
            memcpy(z+(row+lane)*stride+16*c,a16+lane,2);
        }
    }
    stats[0]=sq;stats[1]=err;stats[2]=total;return 0;
}
API int circuit(int rows,int d,const float *table,float gamma,float preserve,int passes,
                const uint16_t *x,uint8_t *z,double *stats){
    if(rows%8 || rows<1 || passes<1 || passes>2)return -1;
    if(d==64) return block(rows,64,16,table,gamma,preserve,passes,x,z,stats);
    if(d==128) return block(rows,128,1,table,gamma,preserve,passes,x,z,stats);
    return -2;
}
