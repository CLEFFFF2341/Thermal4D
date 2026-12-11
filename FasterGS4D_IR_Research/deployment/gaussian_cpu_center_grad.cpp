// Single-thread derivatives of the calibrated CPU compositor for fixed activity and order.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define CENTER_EXPORT extern "C" __declspec(dllexport)
#else
#define CENTER_EXPORT extern "C"
#endif

namespace {
constexpr int tile = 16;
constexpr float min_alpha = 1.f/255.f, min_trans = 1.e-4f;

struct Support {
    double x, y, a, b, d, determinant, cutoff;
    int x0, x1, y0, y1;
};
struct Fragment {
    int id, pixel;
    float alpha, trans_before;
};

int bound(double coordinate, int extent) {
    return static_cast<int>(std::clamp(coordinate, 0., static_cast<double>(extent)));
}

int compute(int n, int h, int w, int k, const float* splats, const float* colors, const float* image,
            const float* target, const float* bg, double* jtr, double* jtj, uint64_t* counts, double* errors) {
    if (n < 0 || h < 1 || w < 1 || k < 3 || k % 3 || !image || !target || !bg || !counts || !errors ||
        (n && (!splats || !colors || !jtr || !jtj))) return 1;
    const int groups = k/3;
    const size_t pixels = static_cast<size_t>(h)*w;
    const int nt_x = (w-1)/tile+1, nt_y = (h-1)/tile+1;
    const size_t ntiles = static_cast<size_t>(nt_x)*nt_y;
    if (pixels > std::numeric_limits<size_t>::max()/k/sizeof(float) ||
        static_cast<size_t>(n) > std::numeric_limits<size_t>::max()/k/sizeof(double)) return 1;
    std::fill_n(jtr, static_cast<size_t>(n)*groups*2, 0.);
    std::fill_n(jtj, static_cast<size_t>(n)*groups*3, 0.);
    std::fill_n(counts, 6, UINT64_C(0));
    std::fill_n(errors, 2, 0.);
    for (int c = 0; c < k; ++c) if (!std::isfinite(bg[c])) return 2;
    for (size_t j = 0; j < pixels*k; ++j)
        if (!std::isfinite(image[j]) || !std::isfinite(target[j])) return 2;
    std::vector<Support> supports(n);
    std::vector<std::vector<int>> bins(ntiles);
    for (int i = 0; i < n; ++i) {
        const float* s = splats+static_cast<size_t>(i)*6;
        for (int j = 0; j < 6; ++j) if (!std::isfinite(s[j])) return 2;
        for (int c = 0; c < k; ++c) if (!std::isfinite(colors[static_cast<size_t>(i)*k+c])) return 2;
        if (s[5] < 0 || s[5] > 1) return 2;
        if (s[5] < min_alpha) { ++counts[5]; continue; }
        // Same finite support as gaussian_cpu_blend.cpp, including its FP32 threshold rounding.
        Support& v = supports[i];
        v.x = s[0]; v.y = s[1]; v.a = s[2]; v.b = s[3]; v.d = s[4];
        v.determinant = v.a*v.d - v.b*v.b;
        if (!(v.a > 0 && v.d > 0 && v.determinant > 0)) return 2;
        v.cutoff = 2*std::log(s[5]/static_cast<double>(std::nextafter(min_alpha, 0.f)));
        const double rx = std::sqrt(v.cutoff*v.d/v.determinant);
        const double ry = std::sqrt(v.cutoff*v.a/v.determinant);
        v.x0 = bound(std::floor(v.x-.5-rx), w); v.x1 = bound(std::ceil(v.x-.5+rx)+1, w);
        v.y0 = bound(std::floor(v.y-.5-ry), h); v.y1 = bound(std::ceil(v.y-.5+ry)+1, h);
        if (v.x0 >= v.x1 || v.y0 >= v.y1) continue;
        for (int ty = v.y0/tile; ty <= (v.y1-1)/tile; ++ty)
            for (int tx = v.x0/tile; tx <= (v.x1-1)/tile; ++tx)
                bins[static_cast<size_t>(ty)*nt_x+tx].push_back(i);
    }
    std::vector<Fragment> fragments;
    std::vector<float> trans(tile*tile);
    std::vector<double> tail(static_cast<size_t>(tile)*tile*k);
    for (int ty = 0; ty < nt_y; ++ty) for (int tx = 0; tx < nt_x; ++tx) {
        const int x0 = tx*tile, y0 = ty*tile;
        const int width = std::min(tile, w-x0), height = std::min(tile, h-y0);
        fragments.clear();
        std::fill(trans.begin(), trans.end(), 1.f);
        for (int p = 0; p < width*height; ++p)
            std::copy_n(bg, k, tail.data()+static_cast<size_t>(p)*k);
        for (int i : bins[static_cast<size_t>(ty)*nt_x+tx]) {
            const Support& v = supports[i];
            const float opacity = splats[static_cast<size_t>(i)*6+5];
            for (int y = std::max(v.y0,y0); y < std::min(v.y1,y0+height); ++y) {
                const double dy = v.y-(y+.5), shift = (v.b/v.a)*dy;
                const double y_power = v.determinant/v.a*dy*dy;
                for (int x = std::max(v.x0,x0); x < std::min(v.x1,x0+width); ++x) {
                    const int p = (y-y0)*width + x-x0;
                    if (trans[p] < min_trans) continue;
                    const double dx = (v.x-(x+.5))+shift, power = v.a*dx*dx+y_power;
                    if (power > v.cutoff) continue;
                    const float alpha = static_cast<float>(opacity*std::exp(-.5*power));
                    if (alpha < min_alpha) continue;
                    fragments.push_back({i, p, alpha, trans[p]});
                    ++counts[0];
                    if (1.f-alpha < 1.e-5f) ++counts[1];
                    if (alpha == 1.f) ++counts[2];
                    trans[p] *= (1.f-alpha);
                    if (trans[p] < min_trans) ++counts[3];
                }
            }
        }
        counts[4] = std::max(counts[4], static_cast<uint64_t>(fragments.size()));
        // Each active fragment has its original prefix transmittance. Reverse compositing
        // gives the unobstructed suffix color even behind a front alpha exactly equal to one.
        // An early-stopped pixel's suffix ends at the last accepted fragment + background.
        for (auto it = fragments.rbegin(); it != fragments.rend(); ++it) {
            const auto& f = *it;
            const Support& v = supports[f.id];
            const int x = x0 + f.pixel%width, y = y0 + f.pixel/width;
            const size_t q = (static_cast<size_t>(y)*w+x)*k;
            const double dx = x+.5-v.x, dy = y+.5-v.y;
            const double du = f.alpha*(v.a*dx+v.b*dy), dv = f.alpha*(v.b*dx+v.d*dy);
            const float* color = colors+static_cast<size_t>(f.id)*k;
            double* suffix = tail.data()+static_cast<size_t>(f.pixel)*k;
            for (int g = 0; g < groups; ++g) {
                double product = 0., squared = 0.;
                for (int c = 3*g; c < 3*g+3; ++c) {
                    const double deriv = f.trans_before*(color[c]-suffix[c]);
                    product += deriv*(static_cast<double>(target[q+c])-image[q+c]);
                    squared += deriv*deriv;
                    suffix[c] = f.alpha*static_cast<double>(color[c]) + (1.-f.alpha)*suffix[c];
                }
                const size_t row = static_cast<size_t>(f.id)*groups+g;
                jtr[2*row] += du*product; jtr[2*row+1] += dv*product;
                jtj[3*row] += du*du*squared; jtj[3*row+1] += du*dv*squared; jtj[3*row+2] += dv*dv*squared;
            }
        }
        for (int p = 0; p < width*height; ++p) {
            const size_t q = (static_cast<size_t>(y0+p/width)*w+x0+p%width)*k;
            for (int c = 0; c < k; ++c) {
                const double e = tail[static_cast<size_t>(p)*k+c] - image[q+c];
                errors[0] = std::max(errors[0], std::abs(e));
                errors[1] += e*e;
            }
        }
    }
    errors[1] = std::sqrt(errors[1]/(static_cast<double>(pixels)*k));
    return 0;
}
}

CENTER_EXPORT int gaussian_cpu_center_grad(int n, int h, int w, int k, const float* splats, const float* colors,
    const float* image, const float* target, const float* bg, double* jtr, double* jtj, uint64_t* counts, double* errors) {
    try { return compute(n, h, w, k, splats, colors, image, target, bg, jtr, jtj, counts, errors); }
    catch (...) { return 3; }
}
