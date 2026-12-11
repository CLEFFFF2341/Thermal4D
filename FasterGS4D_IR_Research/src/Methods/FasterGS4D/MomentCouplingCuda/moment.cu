#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <climits>
#include <cstdint>
#include <vector>

// Same float/FMA/host-bias expressions as installed FasterGS4D adam.cu.
// q is the only mathematical change. Compiled with its verified fast-math flags.
__global__ void moment_kernel(const float* total, const float* rgb, const float* ir,
    float* parameter, float* m, float* v, int count, float step_size,
    float beta1, float beta2, float epsilon, float bias2, int mode) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float grad = total[idx];
    const float exp = m[idx];
    const float exp_sq = v[idx];
    const float joint = grad * grad;
    float q = joint;
    if (mode != 0) {
        const float r = rgb ? rgb[idx] : 0.0f;
        const float i = ir ? ir[idx] : 0.0f;
        // Explicit contraction: first round i*i, then one FMA for r*r + that.
        const float separate = fmaf(r, r, i * i);
        q = mode == 1 ? separate : fmaxf(joint, separate);
    }
    const float moment1 = fmaf(beta1, exp - grad, grad);
    const float moment2 = fmaf(beta2, exp_sq - q, q);
    const float denom = sqrtf(moment2) * bias2 + epsilon;
    parameter[idx] -= step_size * moment1 / denom;
    m[idx] = moment1;
    v[idx] = moment2;
}

void moment_step_cuda(const torch::Tensor& total, const torch::Tensor& rgb,
    const torch::Tensor& ir, torch::Tensor& parameter, torch::Tensor& m,
    torch::Tensor& v, int step, double lr, double beta1, double beta2,
    double epsilon, int mode) {
    TORCH_CHECK(mode >= 0 && mode <= 2 && step > 0, "Invalid mode/integer step");
    TORCH_CHECK(std::isfinite(lr) && lr >= 0 && std::isfinite(epsilon) && epsilon > 0 &&
                beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1, "Invalid Adam scalar");
    TORCH_CHECK(parameter.is_cuda() && parameter.scalar_type() == torch::kFloat32 &&
                parameter.is_contiguous() && parameter.numel() > 0 && parameter.numel() <= INT_MAX,
                "Parameter must be nonempty contiguous CUDA float32");
    TORCH_CHECK(c10::cuda::current_device() == parameter.get_device(), "Wrong current CUDA device");
    TORCH_CHECK(c10::cuda::getCurrentCUDAStream(parameter.get_device()) ==
                c10::cuda::getDefaultCUDAStream(parameter.get_device()), "Default stream required");
    const std::vector<torch::Tensor> tensors = {total, rgb, ir, parameter, m, v};
    for (size_t index = 0; index < tensors.size(); ++index) {
        const auto& value = tensors[index];
        TORCH_CHECK(value.is_cuda() && value.device() == parameter.device() &&
                    value.scalar_type() == torch::kFloat32 && value.is_contiguous(), "Input dtype/device/layout differs");
        TORCH_CHECK(((index == 1 || index == 2) && value.numel() == 0) || value.sizes() == parameter.sizes(),
                    "Input shape differs");
    }
    for (size_t left = 0; left < tensors.size(); ++left) {
        if (!tensors[left].numel()) continue;
        const auto start = reinterpret_cast<uintptr_t>(tensors[left].data_ptr<float>());
        const auto end = start + tensors[left].numel() * sizeof(float);
        for (size_t right = left + 1; right < tensors.size(); ++right) {
            if (!tensors[right].numel()) continue;
            const auto other = reinterpret_cast<uintptr_t>(tensors[right].data_ptr<float>());
            const auto other_end = other + tensors[right].numel() * sizeof(float);
            TORCH_CHECK(end <= other || other_end <= start, "Tensor storage overlap");
        }
    }
    const int count = parameter.numel();
    const double bias1 = 1.0 / (1.0 - std::pow(beta1, step));
    const double bias2 = 1.0 / std::sqrt(1.0 - std::pow(beta2, step));
    const double step_size = lr * bias1;
    moment_kernel<<<(count + 255) / 256, 256>>>(total.data_ptr<float>(),
        rgb.numel() ? rgb.data_ptr<float>() : nullptr, ir.numel() ? ir.data_ptr<float>() : nullptr,
        parameter.data_ptr<float>(), m.data_ptr<float>(), v.data_ptr<float>(), count,
        static_cast<float>(step_size), static_cast<float>(beta1), static_cast<float>(beta2),
        static_cast<float>(epsilon), static_cast<float>(bias2), mode);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
