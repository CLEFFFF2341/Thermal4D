// Color adjoint of gaussian_cpu_blend.cpp for a fixed, front-to-back splat list.
// The pinned forward DLL must remain usable by existing runs. Until its support
// iterator can be factored out, this loop mirrors its cutoff, support bounds,
// centered coordinates, factored conic, float alpha/T and stopping conditions.
// The verification compares against every column of that forward operator.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#ifdef _WIN32
#define ADJOINT_EXPORT extern "C" __declspec(dllexport)
#else
#define ADJOINT_EXPORT extern "C"
#endif

namespace {
constexpr float min_alpha = 1.0f / 255.0f;
constexpr float min_transmittance = 1.e-4f;

int clip_index(double value, int extent) {
    return static_cast<int>(std::clamp(value, 0.0, static_cast<double>(extent)));
}
}

// For A[p,i] = T_before[p]*alpha[p,i], accumulate A^T r, A^T 1 and
// diag(A^T A). The scratch image holds float transmittance, matching forward.
// Double accumulators sum the actual forward float weights. Objects must not
// alias. Status 1 indicates invalid dimensions/pointers, 2 invalid data.
ADJOINT_EXPORT int gaussian_cpu_adjoint(int n, int height, int width, int channels,
    const float* splats, const float* residual, float* transmittance,
    double* backprojection, double* weight_sum, double* weight_square_sum) {
    if (n < 0 || height <= 0 || width <= 0 || channels <= 0 ||
        !residual || !transmittance || (n > 0 && (!splats || !backprojection || !weight_sum || !weight_square_sum)))
        return 1;
    const size_t pixels = static_cast<size_t>(height) * width;
    const size_t max_floats = std::numeric_limits<size_t>::max() / sizeof(float);
    const size_t max_doubles = std::numeric_limits<size_t>::max() / sizeof(double);
    if (pixels > max_floats / channels || static_cast<size_t>(n) > max_doubles / channels ||
        static_cast<size_t>(n) > max_floats / 6) return 1;
    for (size_t j = 0; j < pixels * channels; ++j) if (!std::isfinite(residual[j])) return 2;
    std::fill_n(transmittance, pixels, 1.0f);

    for (int i = 0; i < n; ++i) {
        const float* row = splats + static_cast<size_t>(i) * 6;
        double* out = backprojection + static_cast<size_t>(i) * channels;
        std::fill_n(out, channels, 0.0);
        weight_sum[i] = weight_square_sum[i] = 0.0;
        for (int j = 0; j < 6; ++j) if (!std::isfinite(row[j])) return 2;
        const double x = row[0], y = row[1], a = row[2], b = row[3], d = row[4];
        const float opacity = row[5];
        if (opacity < 0 || opacity > 1) return 2;
        if (opacity < min_alpha) continue;
        const double determinant = a * d - b * b;
        if (!(a > 0 && d > 0 && determinant > 0)) return 2;
        const double cutoff = 2 * std::log(opacity / static_cast<double>(
            std::nextafter(min_alpha, 0.0f)));
        const double rx = std::sqrt(cutoff * d / determinant);
        const double ry = std::sqrt(cutoff * a / determinant);
        const int x0 = clip_index(std::floor(x - .5 - rx), width);
        const int x1 = clip_index(std::ceil(x - .5 + rx) + 1, width);
        const int y0 = clip_index(std::floor(y - .5 - ry), height);
        const int y1 = clip_index(std::ceil(y - .5 + ry) + 1, height);
        for (int iy = y0; iy < y1; ++iy) {
            const double dy = y - (iy + .5);
            const double shift = (b / a) * dy;
            const double y_power = determinant / a * dy * dy;
            for (int ix = x0; ix < x1; ++ix) {
                const size_t p = static_cast<size_t>(iy) * width + ix;
                const float t = transmittance[p];
                if (t < min_transmittance) continue;
                const double dx = (x - (ix + .5)) + shift;
                const double power = a * dx * dx + y_power;
                if (power > cutoff) continue;
                const float alpha = static_cast<float>(opacity * std::exp(-.5 * power));
                if (alpha < min_alpha) continue;
                const float weight = t * alpha;
                const double w = weight;
                weight_sum[i] += w;
                weight_square_sum[i] += w * w;
                const float* target = residual + p * channels;
                for (int c = 0; c < channels; ++c) out[c] += w * target[c];
                transmittance[p] = t * (1.0f - alpha);
            }
        }
    }
    return 0;
}
