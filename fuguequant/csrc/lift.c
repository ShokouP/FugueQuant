// SPDX-License-Identifier: Apache-2.0
/* FugueQuant packet encoder, x86-64-v3.
   Compiles without access to weight files. C ABI and explicit little-endian limbs.
   Encode each joint vector by its first rational coordinate on the modular orbit.
   The caller supplies the fixed tridiagonal data, never learned activations. */
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef unsigned __int128 U;
typedef __m256 V;
typedef __m256i I;
#define F(x) _mm256_set1_ps((float)(x))
static inline V abs8(V x) {return _mm256_andnot_ps(F(-0.f),x);}
static inline V round8(V x){return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);}
static inline V min8(V a,V b){return _mm256_min_ps(a,b);}
static inline V max8(V a,V b){return _mm256_max_ps(a,b);}
static inline V clip(V x,V a){return min8(max8(x,-a),a);}
static inline V choose(V cond,V yes,V no){return _mm256_blendv_ps(no,yes,cond);}
static inline V less(V a,V b){return _mm256_cmp_ps(a,b,_CMP_LT_OQ);}
// Match the reference rounding boundaries. Only the specified operations fuse.
static inline V chart(V x,float beta){return _mm256_fmadd_ps(F(beta)*x*x,x,x);}
static inline V inv_chart(V x,float beta) {
    if(beta==0) return x;
    V y=clip(x,F(.46f));
    for(int k=0;k<4;++k){
        V z=F(beta)*y*y;
        y=_mm256_fmadd_ps(F(2)*y,z,x)/_mm256_fmadd_ps(F(3),z,F(1));
    }
    return y;
}
static inline V flip(V x,int j){
    if ((0x3a7df192u>>(j&31))&1u) return -x;
    return x;
}
static inline void had32(V *x) {
    for (int k=1;k<32;k+=k)
        for(int j=0;j<32;j+=k+k)
            for(int i=j;i<j+k;i++){
                V l=x[i],r=x[i+k];x[i]=l+r;x[i+k]=l-r;
            }
}
static inline void transpose(V *v){
#define SH(a,b,c) _mm256_shuffle_ps((a),(b),(c))
    V a=_mm256_unpacklo_ps(v[0],v[1]),b=_mm256_unpackhi_ps(v[0],v[1]);
    V c=_mm256_unpacklo_ps(v[2],v[3]),d=_mm256_unpackhi_ps(v[2],v[3]);
    V e=_mm256_unpacklo_ps(v[4],v[5]),f=_mm256_unpackhi_ps(v[4],v[5]);
    V g=_mm256_unpacklo_ps(v[6],v[7]),h=_mm256_unpackhi_ps(v[6],v[7]);
    V x=SH(a,c,68),y=SH(a,c,238),z=SH(b,d,68),w=SH(b,d,238);
    V r=SH(e,g,68),s=SH(e,g,238),t=SH(f,h,68),u=SH(f,h,238);
    v[0]=_mm256_permute2f128_ps(x,r,32);v[1]=_mm256_permute2f128_ps(y,s,32);
    v[2]=_mm256_permute2f128_ps(z,t,32);v[3]=_mm256_permute2f128_ps(w,u,32);
    v[4]=_mm256_permute2f128_ps(x,r,49);v[5]=_mm256_permute2f128_ps(y,s,49);
    v[6]=_mm256_permute2f128_ps(z,t,49);v[7]=_mm256_permute2f128_ps(w,u,49);
#undef SH
}
static inline void solve(V *v,const V *n,const float *b,int d){
    V u=F(0);
    for(int i=0;i<d;i++) v[i]=u=(n[i]+u)*F(b[i]);
    u=v[d-1];
    for(int i=d-2;i>=0;i--) v[i]=u=_mm256_fnmadd_ps(F(b[i]),u,v[i]);
}
static inline U get128(const uint8_t *a){ U v; memcpy(&v,a,16);return v; }
static inline void put128(uint8_t *a,U v){ memcpy(a,&v,16); }
API int version(void){return 101;}
API int pack(int rows,int d,int c,int trials,int steps,float alpha,float beta,float preserve,
             const float *p,const uint8_t *coef,const double *ratio,
             const uint16_t *x,uint8_t *z,double *stats,int16_t *witness) {
    int span=d*c, stride=16*c+2;
    if (rows%8 || d>128 || d<16 || c<1 || span>1024 || span%32 || trials<1 || steps<1) return -1;
    const float *a=p,*b=p+d,*diag=p+2*d;
    U q=get128(coef);
    V h[1024],v[128],n[128],keep[128],goal[128],cand[1024],best[1024],buf[128];
    double sq=0,err=0,total_zz=0;
    for(int row=0;row<rows;row+=8){
        V xx=F(0);
        for(int j=0;j<span;j+=8){
            for(int k=0;k<8;k++){
                const __m128i raw=_mm_loadu_si128((const __m128i*)(const void*)(x+(row+k)*span+j));
                h[j+k]=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw),16));
            }
            transpose(h+j);
            for(int k=0;k<8;k++){
                h[j+k]=flip(h[j+k],j+k);
                xx+=h[j+k]*h[j+k];
            }
        }
        V norm=_mm256_sqrt_ps(max8(F(1.e-32f),xx*F(1.f/span)));
        V inv=F(.1767766952966369f)/norm;
        for(int j=0;j<span;j+=32){
            had32(h+j);
            for(int k=j;k<j+32;k++)h[k]*=inv;
        }
        V loss=F(1.e20f),scale=F(0),energy=F(0);
        for(int tr=0;tr<trials;tr++){
            float alpha0=alpha*(tr==0?1.0f:((tr&1)?1.f-.072f*(tr+1)/2:1.f+.072f*tr/2));
            V xz=F(0),zz=F(0);
            for(int j=0;j<c;j++){
                V *target=h+j*d, *save=cand+j*d;
                for(int t=0;t<d;t++){
                    goal[t]=inv_chart(target[t]*F(1.f/alpha0),beta);
                    buf[t]=clip(goal[t],_mm256_fnmadd_ps(F(.38f),F(diag[t]),F(.499f)));
                }
                for(int t=0;t<d;t++)
                    n[t]=round8(buf[t]*F(a[t])+(t+1<d?buf[t+1]:F(0))-(t?buf[t-1]:F(0)));
                V bestl=F(1.e25f),bx=F(0),bz=F(0);
                for(int it=0;it<steps;it++){
                    solve(v,n,b,d);
                    V x1=F(0),z1=F(0);
                    for(int t=0;t<d;t++){
                        V r=chart(v[t]-round8(v[t]),beta);
                        x1=_mm256_fmadd_ps(target[t],r,x1);z1=_mm256_fmadd_ps(r,r,z1);
                    }
                    V l=_mm256_fmsub_ps(F(alpha0),z1,F(2.f)*x1);
                    V better=less(l,bestl);
                    bx=choose(better,x1,bx);bz=choose(better,z1,bz);bestl=min8(l,bestl);
                    for(int t=0;t<d;t++) {
                        if(it==0) keep[t]=n[t]; else keep[t]=choose(better,n[t],keep[t]);
                        if(it+1==steps || (it%3==1 && !(t&1)))continue;
                        V invd=F(1.f/diag[t]);
                        V u=round8((goal[t]-v[t])*invd);
                        V lo=_mm256_ceil_ps((F(-.499999f)-v[t])*invd);
                        V hi=_mm256_floor_ps((F(.499999f)-v[t])*invd);
                        n[t]+=max8(lo,min8(hi,u));
                    }
                }
                for(int t=0;t<d;t++)save[t]=keep[t];
                xz+=bx;zz+=bz;
            }
            V denom=max8(F(1.e-18f),zz);
            V s=F(1-preserve)*max8(F(0),xz)/denom+F(preserve)*_mm256_sqrt_ps(F(span)/denom);
            s=choose(less(zz,F(1.e-18f)),F(0),s);
            V fs=_mm256_cvtph_ps(_mm256_cvtps_ph(norm*s,0));
            V l=fs*_mm256_fmsub_ps(fs,zz,F(2)*norm*xz);
            V better=less(l,loss);
            scale=choose(better,fs,scale);energy=choose(better,fs*fs*zz,energy);
            loss=min8(l,loss);
            for(int i=0;i<span;i++)best[i]=tr?choose(better,cand[i],best[i]):cand[i];
        }
        uint16_t amp[8]; _mm_storeu_si128((__m128i*)(void*)amp,_mm256_cvtps_ph(scale,0));
        float power[8],cost[8],ret[8];
        _mm256_storeu_ps(power,xx); _mm256_storeu_ps(cost,loss);_mm256_storeu_ps(ret,energy);
        for(int lane=0;lane<8;lane++){
            if (!isfinite(power[lane]) || !isfinite(cost[lane]) || (amp[lane]&0x7c00)==0x7c00) return row+lane+1;
            sq+=power[lane]; err+=(double)power[lane]+(double)cost[lane];total_zz+=ret[lane];
            memcpy(z+(row+lane)*stride+16*c,amp+lane,2);
        }
        for (int j=0;j<c;j++){
            U acc[8]={0};
            double ms[8]={0};
            for(int t=0;t<d;t++){
                int digit[8];
                _mm256_storeu_si256((I*)(void*)digit,_mm256_cvtps_epi32(best[j*d+t]));
                U val=get128(coef+(t+1)*16);
                for(int lane=0;lane<8;lane++){
                    int hval=digit[lane];
                    if (hval>4096 || hval < -4096) return -2;
                    ms[lane]+=ratio[t]*hval;
                    acc[lane]+=(U)hval*val;
                    if(witness) witness[(row+lane)*span+j*d+t]=(int16_t)hval;
                }
            }
            for(int lane=0;lane<8;lane++){
                U m=acc[lane]-(U)((int)nearbyint(ms[lane]))*q;
                if (m>>127) m+=q;
                if(m>=q)return -3;
                put128(z+(row+lane)*stride+j*16,m);
            }
        }
    }
    stats[0]=sq;stats[1]=err;stats[2]=total_zz;return 0;
}
