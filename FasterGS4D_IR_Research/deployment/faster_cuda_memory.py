"""Bound the native PyTorch CUDA cache for the Windows cross-scene experiments."""
import json
from pathlib import Path
import time

FRACTION = 0.70
INTERVAL = 100
GIB = 1 << 30


def install(trainer, torch, path):
    from Methods.Base.utils import training_callback

    cuda = torch.cuda
    cuda.memory._set_allocator_settings("expandable_segments:False,garbage_collection_threshold:0.75")
    cuda.set_per_process_memory_fraction(FRACTION)
    if abs(cuda.memory.get_per_process_memory_fraction() - FRACTION) > 1e-6:
        raise RuntimeError("CUDA allocator did not apply its reservation limit")
    cuda.empty_cache()
    # The callback below runs immediately after native densification and opacity reset.
    trainer.requires_empty_cache = False
    path = Path(path)
    started = time.monotonic()
    with path.open("x", encoding="utf8") as stream:
        stream.write(json.dumps(dict(event="policy", fraction=FRACTION, interval=INTERVAL,
                                     expandable_segments=False, garbage_collection_threshold=.75,
                                     total_bytes=cuda.get_device_properties(0).total_memory)) + "\n")

    @training_callback(priority=85, iteration_stride=INTERVAL)
    def observe(trainer, iteration, dataset):
        allocated = cuda.memory_allocated()
        reserved = cuda.memory_reserved()
        topology_boundary = (trainer.DENSIFICATION_START_ITERATION <= iteration <= trainer.DENSIFICATION_END_ITERATION
                             and (iteration - trainer.DENSIFICATION_START_ITERATION) % trainer.DENSIFICATION_INTERVAL == 0)
        if topology_boundary or reserved - allocated >= 2 * GIB:
            cuda.empty_cache()
        free, _ = cuda.mem_get_info()
        row = dict(iteration=iteration, seconds=time.monotonic()-started,
                   gaussians=len(trainer.model.gaussians.spatial_means), allocated_bytes=allocated,
                   reserved_before_bytes=reserved, reserved_after_bytes=cuda.memory_reserved(),
                   peak_allocated_bytes=cuda.max_memory_allocated(), peak_reserved_bytes=cuda.max_memory_reserved(),
                   gpu_free_bytes=free)
        with path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    # Register on the class because the native scheduler discovers class functions.
    # The serialized trainer instance remains free of Python closures and open streams.
    type(trainer).observe_cuda_allocator = observe
