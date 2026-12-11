"""Read-only source/cache inspection for two recorded import-time faults.

Standard library only. compile() and marshal.loads() construct code objects but
do not execute package code. This does not import Torch or load a native model.
The output describes files now on disk, not the failed process's runtime memory.
"""
from __future__ import annotations

import argparse
import ast
import dis
import hashlib
import json
from pathlib import Path
import struct
import sys
import types


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIX = Path('E:/ThermalGS/FasterGS4D_IR/.conda/nerficg')
TARGETS = (
    ('Lib/logging/__init__.py', 'Handler', ('Handler', 'Filterer'), (889,)),
    ('Lib/site-packages/torch/_ops.py', 'OpOverload', ('OpOverload', 'OperatorBase'), (775, 776)),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def target_method(module_code, class_name):
    class_code = next(item for item in module_code.co_consts
                      if isinstance(item, types.CodeType) and item.co_name == class_name)
    return next(item for item in class_code.co_consts
                if isinstance(item, types.CodeType) and item.co_name == '__init__')


def inspect(prefix):
    records = []
    for relative, class_name, inspected_classes, fault_lines in TARGETS:
        source = prefix / relative
        source_bytes = source.read_bytes()
        source_text = source_bytes.decode('utf-8')
        tree = ast.parse(source_text)
        class_node = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == class_name)
        method_node = next(node for node in class_node.body
                           if isinstance(node, ast.FunctionDef) and node.name == '__init__')
        fresh = target_method(compile(source_text, str(source), 'exec'), class_name)
        cache = source.parent / '__pycache__' / f'{source.stem}.cpython-311.pyc'
        cache_bytes = cache.read_bytes()
        cached = target_method(marshal_module_code(cache_bytes), class_name)
        instructions = list(dis.get_instructions(cached))
        records.append({
            'source': str(source.resolve()),
            'source_sha256': digest(source_bytes),
            'cache': str(cache.resolve()),
            'cache_sha256': digest(cache_bytes),
            'cache_header_magic': cache_bytes[:4].hex(),
            'cache_header_flags': struct.unpack('<I', cache_bytes[4:8])[0],
            'class_name': class_name,
            'method_name': '__init__',
            'class_bases_in_source': [ast.unparse(item) for item in class_node.bases],
            'method_has_With_or_AsyncWith': any(isinstance(node, (ast.With, ast.AsyncWith))
                                               for node in ast.walk(method_node)),
            'cached_init_code_equals_recompiled_source': cached.co_code == fresh.co_code,
            'cached_init_names_equals_source': cached.co_names == fresh.co_names,
            'cached_init_context_manager_opcodes': [item.opname for item in instructions
                                                    if 'WITH' in item.opname],
            'special_attribute_hooks_declared_in_classes': {
                node.name: [item.name for item in node.body
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and item.name in ('__setattr__', '__getattribute__', '__getattr__')]
                for node in tree.body if isinstance(node, ast.ClassDef)
                and node.name in inspected_classes
            },
            'reported_fault_lines_current_source': [
                {'line': number, 'text': source_text.splitlines()[number - 1]}
                for number in fault_lines
            ],
            'cached_instructions_at_reported_fault_lines': [
                {'offset': item.offset, 'opname': item.opname,
                 'argrepr': item.argrepr, 'line': item.positions.lineno}
                for item in instructions if item.positions.lineno in fault_lines
            ],
            'source_and_cache_unchanged_after_read': (
                source.read_bytes() == source_bytes and cache.read_bytes() == cache_bytes),
        })
    if 'torch' in sys.modules:
        raise RuntimeError('Unexpected Torch import')
    return {
        'scope': 'Current on-disk source/cache inspection; not a failed-process memory image or root-cause proof.',
        'comparison_scope': 'co_code and co_names only; no assertion of full code-object or runtime-state identity.',
        'python_executable': sys.executable,
        'python_version': sys.version,
        'script_sha256': digest(Path(__file__).read_bytes()),
        'torch_imported': False,
        'package_code_executed': False,
        'pyc_code_executed': False,
        'environment_files_modified': False,
        'records': records,
    }


def marshal_module_code(cache_bytes):
    # Trusted local cache only. Deserializing does not execute the code object.
    import marshal
    result = marshal.loads(cache_bytes[16:])
    if not isinstance(result, types.CodeType):
        raise TypeError('Expected a CPython module code object')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=DEFAULT_PREFIX)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(ROOT / 'reports') or output.exists():
        parser.error('--out must be a new file under this repository reports directory')
    result = inspect(args.prefix.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({'output': str(output), 'sha256': digest(output.read_bytes()),
                      'script_sha256': result['script_sha256'],
                      'torch_imported': False, 'records': len(result['records'])}))


if __name__ == '__main__':
    main()
