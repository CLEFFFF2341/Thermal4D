#include <torch/extension.h>

void moment_step_cuda(const torch::Tensor& total, const torch::Tensor& rgb,
    const torch::Tensor& ir, torch::Tensor& parameter, torch::Tensor& m,
    torch::Tensor& v, int step, double lr, double beta1, double beta2,
    double epsilon, int mode);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moment_step", &moment_step_cuda, "Isolated task second-moment Adam diagnostic");
}
