// FP64 adjoint for a projected covariance that failed the native FP32 calculation.
// All matrices here use mathematical row/column indexing, independent of GLM storage.
__device__ __noinline__ void factorizedCovarianceAdjoint(
    float3 mean, const glm::vec3 scale, const glm::vec4 rotation, float modifier,
    float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float* view,
    float3 adjoint, float4 saved_conic, const float* saved_cov, float3* mean_grad, float* cov_grad)
{
    const double qw = rotation.x, qx = rotation.y, qy = rotation.z, qz = rotation.w;
    const double basis[3][3] = {
        {1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)},
        {2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)},
        {2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)}};
    double camera_axes[3][3], camera_pos[3];
    for (int row = 0; row < 3; ++row) {
        camera_pos[row] = double(view[row]) * mean.x + double(view[row+4]) * mean.y
                        + double(view[row+8]) * mean.z + view[row+12];
        for (int k = 0; k < 3; ++k) {
            const double rotated = view[row] * basis[0][k] + view[row+4] * basis[1][k]
                                 + view[row+8] * basis[2][k];
            camera_axes[row][k] = rotated * double(scale[k]) * modifier;
        }
    }
    const double iz = 1.0 / camera_pos[2];
    const double xz = camera_pos[0] * iz, yz = camera_pos[1] * iz;
    const double lx = double(1.3f * tan_fovx), ly = double(1.3f * tan_fovy);
    const double cx = fmin(lx, fmax(-lx, xz)), cy = fmin(ly, fmax(-ly, yz));
    const double j00 = focal_x * iz, j11 = focal_y * iz;
    const double j02 = -j00 * cx, j12 = -j11 * cy;
    double x[3], y[3];
    const double lowpass = double(0.3f);
    double a = lowpass, b = 0.0, c = lowpass;
    double det = lowpass * lowpass;
    for (int k = 0; k < 3; ++k) {
        x[k] = j00 * camera_axes[0][k] + j02 * camera_axes[2][k];
        y[k] = j11 * camera_axes[1][k] + j12 * camera_axes[2][k];
        a += x[k] * x[k];
        b += x[k] * y[k];
        c += y[k] * y[k];
        det += lowpass * (x[k]*x[k] + y[k]*y[k]);
    }
    // Cauchy--Binet: det(B B^T + lowpass I), with B's rows x and y.
    double cross[3][3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int k = i+1; k < 3; ++k) {
            const double minor = x[i] * y[k] - x[k] * y[i];
            det += minor * minor;
            cross[i][k] = minor;
            cross[k][i] = -minor;
        }
    }
    const double s00 = saved_conic.x, s01 = saved_conic.y, s11 = saved_conic.z;
    const double inverse_det = s00 * s11 - s01 * s01;
    bool cached = isfinite(s00) && isfinite(s01) && isfinite(s11)
               && s00 > 0.0 && s11 > 0.0 && inverse_det > 0.0;
    for (int i = 0; i < 6; ++i)
        cached = cached && isfinite(saved_cov[i]);
    const double q00 = cached ? s00 : c/det;
    const double q01 = cached ? s01 : -b/det;
    const double q11 = cached ? s11 : a/det;
    // Native derivative divides by det^2 + 1e-7 rather than det^2.
    const double determinant_inverse = cached ? inverse_det : 1.0/det;
    const double damp = 1.0 / (1.0 + double(1e-7f) * determinant_inverse * determinant_inverse);
    const double h00 = adjoint.x, h01 = adjoint.y, h11 = adjoint.z;
    const double k00 = q00 * h00 + q01 * h01, k01 = q00 * h01 + q01 * h11;
    const double k10 = q01 * h00 + q11 * h01, k11 = q01 * h01 + q11 * h11;
    const double d00 = -damp * (k00 * q00 + k01 * q01);
    const double d01 = -damp * (k00 * q01 + k01 * q11);
    const double d11 = -damp * (k10 * q01 + k11 * q11);
    double tx[3], ty[3];
    for (int k = 0; k < 3; ++k) {
        tx[k] = j00 * view[4*k] + j02 * view[4*k+2];
        ty[k] = j11 * view[4*k+1] + j12 * view[4*k+2];
    }
    int packed = 0;
    for (int i = 0; i < 3; ++i)
        for (int k = i; k < 3; ++k)
            cov_grad[packed++] = float((i == k ? 1.0 : 2.0) * (
                tx[i] * tx[k] * d00 + (tx[i] * ty[k] + ty[i] * tx[k]) * d01 + ty[i] * ty[k] * d11));

    double gj00 = 0, gj02 = 0, gj11 = 0, gj12 = 0;
    if (cached) {
        // Follow the exact operands consumed by the stock forward (saved K and V).
        const double v[3][3] = {{saved_cov[0], saved_cov[1], saved_cov[2]},
            {saved_cov[1], saved_cov[3], saved_cov[4]}, {saved_cov[2], saved_cov[4], saved_cov[5]}};
        for (int i = 0; i < 3; ++i) {
            double vx = 0, vy = 0;
            for (int j = 0; j < 3; ++j) {
                vx += v[i][j] * tx[j];
                vy += v[i][j] * ty[j];
            }
            const double gx = 2.0 * (d00 * vx + d01 * vy);
            const double gy = 2.0 * (d01 * vx + d11 * vy);
            gj00 += gx * view[4*i];
            gj02 += gx * view[4*i+2];
            gj11 += gy * view[4*i+1];
            gj12 += gy * view[4*i+2];
        }
    } else for (int i = 0; i < 3; ++i) {
        // Rebuild Q B from signed minors if the stored inverse has lost
        // positive definiteness. Avoid cancellation along the longest axis.
        double qb0 = lowpass * x[i], qb1 = lowpass * y[i];
        for (int k = 0; k < 3; ++k) {
            qb0 += y[k] * cross[i][k];
            qb1 -= x[k] * cross[i][k];
        }
        qb0 /= det;
        qb1 /= det;
        const double gx = -2.0 * damp * (k00 * qb0 + k01 * qb1);
        const double gy = -2.0 * damp * (k10 * qb0 + k11 * qb1);
        gj00 += gx * camera_axes[0][i];
        gj02 += gx * camera_axes[2][i];
        gj11 += gy * camera_axes[1][i];
        gj12 += gy * camera_axes[2][i];
    }
    // Preserve the stock DTG clamp and depth derivative in computeCov2DCUDA.
    const double iz2 = iz * iz;
    const double gx = (xz < -lx || xz > lx) ? 0.0 : -focal_x * iz2 * gj02;
    const double gy = (yz < -ly || yz > ly) ? 0.0 : -focal_y * iz2 * gj12;
    const double gz = iz2 * (-focal_x * gj00 - focal_y * gj11
                            + (2.0 * focal_x * cx) * gj02 + (2.0 * focal_y * cy) * gj12);
    *mean_grad = make_float3(
        float(view[0]*gx + view[1]*gy + view[2]*gz),
        float(view[4]*gx + view[5]*gy + view[6]*gz),
        float(view[8]*gx + view[9]*gy + view[10]*gz));
}

