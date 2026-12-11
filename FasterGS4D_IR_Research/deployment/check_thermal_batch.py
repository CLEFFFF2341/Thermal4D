"""CPU checks of observation pairing and the preserved thermal objective weight."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / 'src/Methods/FasterGS4D/ThermalBatch.py'
spec = importlib.util.spec_from_file_location('thermal_batch_schedule', path)
schedule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(schedule)
dll_directory = Path(sys.prefix) / 'Library/bin'
dll_handle = os.add_dll_directory(str(dll_directory)) if os.name == 'nt' else None
import torch


def objective(mode, prediction, targets):
    losses = []
    sources, coefficients = [], []
    for slot in range(len(targets)):
        selected = schedule.observation(mode, len(targets), slot)
        if selected is not None:
            source, fraction = selected
            losses.append(.1 * fraction * (prediction - targets[source]).abs().mean())
            sources.append(source)
            coefficients.append(.1 * fraction)
    return sum(losses), sources, coefficients


def main():
    values = {}
    targets = torch.tensor([[.1, .8], [.5, .1], [.9, .4], [.7, .9]], dtype=torch.float64)
    for mode in ('first', 'paired', 'repeat_first'):
        prediction = torch.tensor([.3, .6], dtype=torch.float64, requires_grad=True)
        loss, sources, weights = objective(mode, prediction, targets)
        expected = .1 * ((prediction - targets).abs().mean() if mode == 'paired'
                          else (prediction - targets[0]).abs().mean())
        gradient, = torch.autograd.grad(loss, prediction, retain_graph=True)
        expected_gradient, = torch.autograd.grad(expected, prediction)
        torch.testing.assert_close(loss, expected, rtol=0, atol=1e-15)
        torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=1e-15)
        assert sources == {'first': [0], 'paired': [0, 1, 2, 3], 'repeat_first': [0, 0, 0, 0]}[mode]
        assert abs(sum(weights) - .1) < 1e-15
        values[mode] = {'loss': loss.item(), 'gradient': gradient.tolist(), 'sources': sources, 'weights': weights}
    assert values['paired']['gradient'] != values['first']['gradient']
    assert values['repeat_first']['gradient'] == values['first']['gradient']
    for mode in values:
        assert schedule.observation(mode, 1, 0) == (0, 1.)
    for args in [('unknown', 4, 0), ('paired', 0, 0), ('paired', 4, 4)]:
        try:
            schedule.observation(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Invalid configuration accepted: {args}')
    for relative in ('src/Methods/FasterGS4D/Trainer.py', 'src/Methods/FasterGS4D/ThermalBatch.py',
                     'deployment/run.py', 'deployment/prepare_ir_batch.py'):
        ast.parse((ROOT / relative).read_text(encoding='utf-8'))
    assert not torch.cuda.is_initialized()
    result = {'passed': True, 'cuda_initialized': False, 'native_renderer_tested': False,
              'weight_and_gradient_equivalence_checked': True, 'case_values': values,
              'schedule_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT / 'reports/thermal_batch_cpu_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
