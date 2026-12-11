"""DTG's four-view signed screen-space gradient criterion for a shared-opacity 4D field."""
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class Mean2DAllocation(TorchDispatchMode):
    """Observe the unique [N,2] zero buffer passed to native blend_backward as grad_mean2d."""
    def __init__(self, n):
        super().__init__()
        self.shape = (n, 2)
        self.tensor = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.zeros.default and tuple(value.shape) == self.shape:
            if self.tensor is not None:
                raise ValueError("Ambiguous native 2D gradient allocation")
            self.tensor = value
        return value


@torch.no_grad()
def native_plane(image, image_gradient, *, check=False):
    from FasterGS4DCudaBackend import _C
    ctx = image.grad_fn
    if not hasattr(ctx, "rasterizer_settings"):
        raise ValueError("Expected an unmodified native training image")
    saved = ctx.saved_tensors
    n = saved[1].shape[0]
    native_info = image.new_zeros((2, n))
    settings = ctx.rasterizer_settings
    capture = Mean2DAllocation(n)
    with capture:
        output_grads = _C.backward(native_info, image_gradient.contiguous(), *saved,
                                   *settings.as_tuple(), *ctx.buffer_state)
    if capture.tensor is None:
        raise RuntimeError("The native backward did not expose its [N,2] gradient allocation")
    xy = capture.tensor
    xy[:, 0].mul_(settings.width * .5)
    xy[:, 1].mul_(settings.height * .5)
    if check:
        torch.testing.assert_close(xy.norm(dim=1), native_info[1], rtol=5e-5, atol=2e-9)
    # Native parameter gradients are discarded. The training loss has its own backward pass.
    return xy, native_info[0].bool(), output_grads if check else None


@torch.no_grad()
def visible_norms(rgb, thermal, visible):
    return torch.stack((visible, (rgb+thermal).norm(dim=1)*visible,
                        rgb.norm(dim=1)*visible, thermal.norm(dim=1)*visible))


@torch.no_grad()
def collect_signal(trainer, image, gt, batch, idx, check):
    """Accumulate one unchanged L1 image derivative; each modality needs only its current forward."""
    grad = (image-gt).sign().div_(image.numel()*trainer.BATCH_SIZE)
    xy, visible, _ = native_plane(image, grad, check=check)
    batch[idx].add_(xy)
    if idx == 0:
        batch[2].add_(visible)


def make_batch(gaussians):
    means = gaussians.spatial_means
    return [means.new_zeros((len(means), 2)), means.new_zeros((len(means), 2)),
            torch.zeros(len(means), dtype=torch.uint8, device=means.device)]


@torch.no_grad()
def finish_batch(gaussians, batch, step):
    stats = visible_norms(batch[0], batch[1], batch[2] > 0)
    if step >= 600 and step % 100 == 0:
        gaussians.dtg_last_visibility_histogram = torch.bincount(batch[2].long(), minlength=5).tolist()
    if step < 10000:
        # DTG requests modality-specific gradients starting exactly on the Stage C boundary.
        stats[2:].zero_()
    gaussians._densification_info[:4].add_(stats)
    if step >= 10000:
        gaussians._densification_info[4].add_(stats[0])


@torch.no_grad()
def select_scores(gaussians, step):
    info = gaussians.densification_info
    if step >= 10000:
        # All FasterGS4D primitives share RGB and IR geometry/opacity.
        info[1].copy_(torch.maximum(info[2], info[3]) / (info[4]+1e-8))
        info[0].fill_(1.)


def count_control(trainer, step, before, after, children):
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    torch.cuda.empty_cache()
    trainer.density_events = getattr(trainer, "density_events", [])
    trainer.density_events.append(dict(step=int(step), before=int(before), after=int(after),
                                       clones=children[0], split_parents=children[1],
                                       candidates_before_cap=trainer.dtg_candidates,
                                       rejected_by_budget=trainer.dtg_candidates-sum(children),
                                       sampled_rgb_visibility_last_batch=trainer.model.gaussians.dtg_last_visibility_histogram,
                                       pruned_outside_split_parents=before+sum(children)-after,
                                       allocated_bytes=allocated,reserved_before_release_bytes=reserved,
                                       reserved_after_release_bytes=torch.cuda.memory_reserved(),
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                       shared_modality_score=step >= 10000))
