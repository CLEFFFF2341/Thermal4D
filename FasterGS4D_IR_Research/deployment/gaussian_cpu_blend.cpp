// Single-thread CPU compositor for depth-sorted projected FasterGS4D primitives.
// All arrays are contiguous float32, in C order. Rows of splats are
// [mean_x, mean_y, conic_xx, conic_xy, conic_yy, opacity_at_t].
// Input feature channels are used unchanged, including signed attributes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#ifdef _WIN32
#define BLEND_EXPORT extern "C" __declspec(dllexport)
#else
#define BLEND_EXPORT extern "C"
#endif

namespace {
constexpr float min_alpha = 1.0f / 255.0f;
constexpr float min_transmittance = 1.e-4f;

int clip_index(double value, int extent) {
    return static_cast<int>(std::clamp(value, 0.0, static_cast<double>(extent)));
}
}

// Caller supplies RGB with native lower color clamp already applied.
// Return 0 on success, 1 for invalid dimensions/pointers and 2 for an
// invalid primitive or attribute. On error the outputs should be discarded.
BLEND_EXPORT int gaussian_cpu_blend(int n, int height, int width, int channels,
    const float* splats, const float* colors, const float* background,
    float* image, float* transmittance) {
    if (n < 0 || height <= 0 || width <= 0 || channels <= 0 ||
        (n > 0 && (!splats || !colors)) || !background || !image || !transmittance)
        return 1;

    const size_t pixels = static_cast<size_t>(height) * width;
    const size_t max_floats = std::numeric_limits<size_t>::max() / sizeof(float);
    if (pixels > max_floats / channels || static_cast<size_t>(n) > max_floats / channels)
        return 1;
    for (int c = 0; c < channels; ++c)
        if (!std::isfinite(background[c])) return 2;
    std::fill_n(image, pixels * channels, 0.0f);
    std::fill_n(transmittance, pixels, 1.0f);

    for (int i = 0; i < n; ++i) {
        const float* row = splats + static_cast<size_t>(i) * 6;
        const float* feature = colors + static_cast<size_t>(i) * channels;
        for (int j = 0; j < 6; ++j) if (!std::isfinite(row[j])) return 2;
        for (int c = 0; c < channels; ++c) if (!std::isfinite(feature[c])) return 2;
        const double x = row[0], y = row[1], a = row[2], b = row[3], d = row[4];
        const float opacity = row[5];
        if (opacity < 0 || opacity > 1) return 2;
        if (opacity < min_alpha) continue;
        // Using double avoids re-inverting an ill-conditioned float32 conic
        // in float32. SPD is required by the ellipse support and EWA itself.
        const double determinant = a * d - b * b;
        if (!(a > 0 && d > 0 && determinant > 0)) return 2;

        // q <= 2 log(opacity/min_alpha). The support ellipse has axis-aligned
        // half extents sqrt(cutoff*diag(inverse(conic))). Enlarge to the
        // adjacent smaller float threshold to cover alpha rounding and round
        // integer bounds outwards. Pixel centers are (ix + .5, iy + .5).
        const double cutoff = 2 * std::log(opacity / static_cast<double>(
            std::nextafter(min_alpha, 0.0f)));
        const double rx = std::sqrt(cutoff * d / determinant);
        const double ry = std::sqrt(cutoff * a / determinant);
        const int x0 = clip_index(std::floor(x - .5 - rx), width);
        const int x1 = clip_index(std::ceil(x - .5 + rx) + 1, width);
        const int y0 = clip_index(std::floor(y - .5 - ry), height);
        const int y1 = clip_index(std::ceil(y - .5 + ry) + 1, height);
        // Factor q into two nonnegative terms to avoid cancellation in thin
        // tilted ellipses. The overlap/order and thresholds follow the CUDA
        // blend; exp and the projected quadratic need not be bit-identical.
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
                float* out = image + p * channels;
                for (int c = 0; c < channels; ++c)
                    out[c] += weight * feature[c];
                transmittance[p] = t * (1.0f - alpha);
            }
        }
    }
    for (size_t p = 0; p < pixels; ++p)
        for (int c = 0; c < channels; ++c)
            image[p * channels + c] += transmittance[p] * background[c];
    return 0;
}
