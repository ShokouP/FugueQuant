// SPDX-License-Identifier: Apache-2.0
/* 127-bit rational circle. The top bits of each projected residue overlap the
   following projections. Search a closed walk with a short seam, independently
   for each column of eight vectors. No tensor has been measured to set levels. */
#include "lift.c"
/* Each successor h already determines the upper bits of e = (h << r) | j.
   Store only j, one mask per bit for the eight independent paths. The last
   edge consumes one bit less. Strict comparisons keep the smallest j on ties. */
static inline V branch(V w, const float *level, int e, const V *f) {
    V err=w-F(level[e]);
    return _mm256_fmadd_ps(err,err,f[e&15]);
}
static inline void advance(V w, const float *level, const V *f, V *next,
                           int r, uint8_t *path) {
    for(int h=0;h<16;h++) {
        int e=h<<r;
        V a=branch(w,level,e,f);
        if(!r){next[h]=a;continue;}
        V b=branch(w,level,e+1,f);
        V lo=min8(a,b);
        if(r==1) {
            next[h]=lo;
            if(path) path[h]=(uint8_t)_mm256_movemask_ps(less(b,a));
        }else{
            V c=branch(w,level,e+2,f),g=branch(w,level,e+3,f);
            V hi=min8(c,g);
            next[h]=min8(lo,hi);
            if(path) {
                V second=less(hi,lo);
                V odd=choose(second,less(g,c),less(b,a));
                path[h]=(uint8_t)_mm256_movemask_ps(odd);
                path[h+16]=(uint8_t)_mm256_movemask_ps(second);
            }
        }
    }
}
static inline void code8(V* v,V *out,const int d,const int R,const float *palette,
                         const float *level,uint8_t *z,int stride,int passes) {
    const int N=16;
    V f[16], ff[16];
    uint8_t path[128*16];
    for(int h=0;h<N;h++)f[h]=F(0);
    I end=_mm256_setzero_si256();
    for(int pass=0;pass<passes;pass++){
        int save=pass==passes-1;
        for(int i=0;i<d;i+=2) {
            advance(v[i],level,f,ff,R,save?path+16*i*R:NULL);
            int last=i==d-2;
            advance(v[i+1],last?level+(16<<R):level,ff,f,R-last,
                    save?path+16*(i+1)*R:NULL);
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
        const uint8_t *t=path+16*p;
        int r=R-(i==d-1);
        for(int lane=0;lane<8;lane++){
            int h=state[lane],e=h<<r;
            if(r) e|=(t[h]>>lane)&1;
            if(r==2) e|=((t[h+16]>>lane)&1)<<1;
            k[lane]|=(U)(e>>4)<<p;
            state[lane]=e&15;
        }
    }
    for(int lane=0;lane<8;lane++){
        if(k[lane]==(((U)1<<127)-1))k[lane]^=1;
        put128(z+stride*lane,k[lane]);
        state[lane]=(int)(k[lane]>>123);
    }
    /* Reconstruct eight paths together, including the reserved-word repair.
       A 32-bit limb supplies 32/R successive transitions in each lane. */
    I hist=_mm256_loadu_si256((I*)state);
    for(int bit=0;bit<128;bit+=32) {
        uint32_t limb[8];
        for(int j=0;j<8;j++)limb[j]=(uint32_t)(k[j]>>bit);
        I bits=_mm256_loadu_si256((I*)limb);
        for(int t=0;t<32;t+=R) {
            int i=(bit+t)/R;
            I ix=_mm256_or_si256(hist,_mm256_slli_epi32(
                _mm256_and_si256(bits,_mm256_set1_epi32((1<<R)-1)),4));
            const float *tab=i==d-1?palette+(16<<R):palette;
            out[i]=_mm256_i32gather_ps(tab,ix,4);
            bits=_mm256_srli_epi32(bits,R);
            hist=_mm256_srli_epi32(ix,R);
        }
    }
}
static inline int block(const int rows,const int d,const int c,const float *table,float gamma,
                        float preserve,int passes,const uint16_t *x,uint8_t *z,double *stats){
    int span=d*c,stride=16*c+2;
    V h[1024],a[128]; double sq=0,err=0,total=0;
    float level[96];
    for(int j=0;j<(24<<(128/d));j++)level[j]=gamma*table[j];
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
            code8(h+j*d,a,d,128/d,table,level,z+row*stride+j*16,stride,passes);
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
