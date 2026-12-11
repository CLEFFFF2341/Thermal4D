// CPU evaluation of the DTG rasterizer's tile support, compositing, and fixed-order screen-center Jacobian.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

struct Fragment {
    int id, pixel;
    float alpha, trans;
    bool capped;
};

extern "C" __declspec(dllexport) int dtg_raster(int n, int w, int h, const float* splats,
        const float* rgb, float* image, const float* target, double* rhs, double* curvature) {
    const int tiles_x = (w+15)/16, tiles_y = (h+15)/16;
    std::vector<std::vector<int>> tiles(tiles_x*tiles_y);
    for (int i=0; i<n; ++i) {
        const float* s=splats+10*i;
        if (s[5]<1.f/255) continue;
        for (int y=static_cast<int>(s[7]); y<s[9]; ++y)
            for (int x=static_cast<int>(s[6]); x<s[8]; ++x)
                tiles[y*tiles_x+x].push_back(i);
    }
    std::vector<Fragment> trace;
    for (int ty=0; ty<tiles_y; ++ty) for (int tx=0; tx<tiles_x; ++tx) {
        const int x0=16*tx, y0=16*ty;
        const int width=std::min(16,w-x0), height=std::min(16,h-y0);
        std::array<float,256> trans;
        trans.fill(1.f);
        std::array<bool,256> done{};
        std::array<float,256*3> accum{};
        trace.clear();
        for (int id : tiles[ty*tiles_x+tx]) {
            const float* s=splats+10*id;
            for (int y=0; y<height; ++y) {
                const float dy=s[1]-(y0+y), yy=s[4]*dy*dy;
                for (int x=0; x<width; ++x) {
                    const int p=16*y+x;
                    if (done[p]) continue;
                    const float dx=s[0]-(x0+x);
                    const float power=-.5f*(s[2]*dx*dx+yy)-s[3]*dx*dy;
                    if (power>0.f || power < -5.55f) continue;
                    const float raw=s[5]*std::exp(power);
                    const float alpha=std::min(.99f,raw);
                    if (alpha<1.f/255) continue;
                    const float next=trans[p]*(1.f-alpha);
                    if (next<1.e-4f) { done[p]=true; continue; }
                    for (int k=0;k<3;++k) accum[3*p+k]+=rgb[3*id+k]*alpha*trans[p];
                    if (target) trace.push_back({id,p,alpha,trans[p],raw>=.99f});
                    trans[p]=next;
                }
            }
        }
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            const int p=16*y+x, pix=(y0+y)*w+x0+x;
            for (int k=0;k<3;++k) image[3*pix+k]=accum[3*p+k]+trans[p];
        }
        if (!target) continue;
        std::array<double,256*3> tail;
        tail.fill(1.);
        for (auto it=trace.rbegin(); it!=trace.rend(); ++it) {
            const Fragment& f=*it;
            const float* s=splats+10*f.id;
            const int x=x0+f.pixel%16, y=y0+f.pixel/16, pix=y*w+x;
            const double dx=x-s[0],dy=y-s[1];
            const double u=s[2]*dx+s[3]*dy, v=s[3]*dx+s[4]*dy;
            double b=0., hsq=0.;
            for (int k=0;k<3;++k) {
                double& back=tail[3*f.pixel+k];
                const double color=rgb[3*f.id+k];
                const double d=f.capped ? 0. : f.trans*static_cast<double>(f.alpha)*(color-back);
                b+=d*(target[3*pix+k]-image[3*pix+k]);
                hsq+=d*d;
                back+=f.alpha*(color-back);
            }
            rhs[2*f.id]+=u*b; rhs[2*f.id+1]+=v*b;
            curvature[3*f.id]+=u*u*hsq; curvature[3*f.id+1]+=u*v*hsq; curvature[3*f.id+2]+=v*v*hsq;
        }
    }
    return 0;
}
