"""Fixed synthetic CPU checks; never loads a model, image, or CUDA runtime."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OPERATOR = ROOT/'prototypes/conditional_sh.py'
HELPER = ROOT/'analysis_scripts/audit_sh_direction_cpu.py'
HEADER = ROOT/'src/Methods/FasterGS4D/FasterGS4DCudaBackend/FasterGS4DCudaBackend/rasterization/include/sh_utils.cuh'
FORWARD = HEADER.with_name('kernels_forward.cuh')
CONTRACT = {'gradcheck_eps': 1e-6, 'gradcheck_atol': 1e-6, 'gradcheck_rtol': 1e-4,
            'float64_algebra_absolute_tolerance': 1e-10, 'float32_reference_absolute_tolerance': 5e-6,
            'active_bases': [1, 4, 9, 16], 'modes': ['raw', 'conditional']}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    check(sha(args.plan) == args.plan_sha256, 'Frozen plan SHA mismatch')
    bindings = {str(p.resolve()): sha(p) for p in (Path(__file__), OPERATOR, HELPER, HEADER, FORWARD, args.plan)}
    result = {'complete': False, 'synthetic_only': True, 'real_data_read': False, 'gpu_used': False,
              'contract': CONTRACT, 'source_sha256_before': bindings, 'checks': []}
    error = None
    try:
        if os.name == 'nt':
            dll_handle = os.add_dll_directory(str(Path(sys.prefix)/'Library/bin'))
        import numpy as np
        import torch
        torch.set_num_threads(2); torch.set_num_interop_threads(2)
        check(not torch.cuda.is_initialized(), 'CUDA initialized')
        op = module('conditional_sh_under_test', OPERATOR)
        helper = module('passive_sh_reference', HELPER); helper.numeric_runtime()
        result['runtime'] = {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__}

        def record(name, **extra):
            result['checks'].append({'name': name, 'passed': True, **extra})
            print(name, flush=True)

        def close(name, actual, expected, tolerance=1e-10):
            a = actual.detach().numpy() if torch.is_tensor(actual) else np.asarray(actual)
            e = expected.detach().numpy() if torch.is_tensor(expected) else np.asarray(expected)
            maximum = float(np.max(np.abs(a-e)))
            check(maximum <= tolerance, f'{name}: {maximum} > {tolerance}')
            record(name, max_abs_error=maximum, tolerance=tolerance)

        def fixture(dtype=torch.float64, n=2):
            values = [ [[.3,-.2,2.7],[-.5,.6,3.3]], [[.1],[-.2]],
                       [[-.8,-1.2,-.5],[-1.,-.6,-1.1]], [[.3],[.6]],
                       [[.9,.15,-.22,-.3],[.7,-.2,.35,.1]],
                       [[.8,-.19,.12,.31],[.6,.28,-.17,.33]],
                       [[[.1,-.2,.3]],[[-.15,.25,-.05]]] ]
            tensors = [torch.tensor(v[:n], dtype=dtype, requires_grad=True) for v in values]
            rest = torch.sin(torch.arange(n*15*3, dtype=dtype).reshape(n,15,3)*.37)*.13
            tensors += [rest.requires_grad_(), torch.tensor([.12,-.3,.2], dtype=dtype, requires_grad=True),
                        torch.tensor(.37, dtype=dtype, requires_grad=True)]
            return tensors

        def independent_velocity(tensors):
            left, right = (tensors[i].detach().numpy().astype(np.float64) for i in (4,5))
            left /= np.linalg.norm(left,axis=1,keepdims=True); right /= np.linalg.norm(right,axis=1,keepdims=True)
            rotations = []
            for (a,b,c,d),(p,q,r,s) in zip(left,right):
                L=np.array([[a,-b,-c,-d],[b,a,-d,c],[c,d,a,-b],[d,-c,b,a]])
                R=np.array([[p,-q,-r,-s],[q,p,s,-r],[r,-s,p,q],[s,r,-q,p]])
                rotations.append(L@R)
            rotations=np.asarray(rotations)
            logs=np.concatenate([tensors[i].detach().numpy().astype(np.float64) for i in (2,3)],axis=1)
            sigma=(rotations*np.exp(2*logs)[:,None,:])@rotations.transpose(0,2,1)
            return sigma[:,:3,3]/sigma[:,3:4,3]

        def reference(tensors, bases, mode):
            data=[t.detach().numpy().astype(np.float64) for t in tensors]
            position=data[0] if mode=='raw' else data[0]+independent_velocity(tensors)*(data[9]-data[1])
            direction=position-data[8]; direction/=np.linalg.norm(direction,axis=1,keepdims=True)
            color=helper.sh_color(direction,data[6],data[7],bases)
            return ((color-.5)/op.C0)[:,None,:]

        for dtype in (torch.float64,torch.float32):
            values=fixture(dtype)
            saved=[x.detach().clone() for x in values]
            rng=torch.get_rng_state().clone()
            for bases in CONTRACT['active_bases']:
                for mode in CONTRACT['modes']:
                    output=op.dc_coefficients(*values,bases,mode)
                    check(output.shape==(2,1,3) and output.is_contiguous() and output.dtype==dtype and output.device.type=='cpu', 'Output contract')
                    close(f'{dtype}_{mode}_SH{bases}_full_covariance_reference', output, reference(values,bases,mode),
                          1e-10 if dtype==torch.float64 else 5e-6)
            check(all(torch.equal(x,y) for x,y in zip(values,saved)) and torch.equal(rng,torch.get_rng_state()),'Inputs/RNG changed')
            record(f'{dtype}_inputs_and_rng_unchanged')

        for bases in CONTRACT['active_bases']:
            for mode in CONTRACT['modes']:
                values=fixture(n=1)
                ok=torch.autograd.gradcheck(lambda *xs: op.dc_coefficients(*xs,bases,mode),tuple(values),
                    eps=1e-6,atol=1e-6,rtol=1e-4,raise_exception=True,fast_mode=False)
                check(ok,'gradcheck failed'); record(f'gradcheck_{mode}_SH{bases}')

        values=fixture(); velocity=torch.from_numpy(independent_velocity(values))
        weights=torch.tensor([[[.3,-.7,1.1]],[[-.2,.9,.4]]],dtype=torch.float64)
        conditional=op.dc_coefficients(*values,16,'conditional')
        grads=torch.autograd.grad((conditional*weights).sum(),values,allow_unused=True)
        check(all(g is not None and torch.isfinite(g).all() and g.abs().max()>0 for g in grads), 'Full conditional chain disconnected')
        record('all_conditional_input_groups_receive_nonzero_finite_VJP')
        close('conditional_mean_time_VJP_identity',grads[1]+(velocity*grads[0]).sum(-1,keepdim=True),0.)
        close('four_log_scale_common_shift_VJP_identity',grads[2].sum(-1,keepdim=True)+grads[3],0.)
        for i in (4,5):
            close(f'rotation_{i}_radial_VJP_identity',(values[i]*grads[i]).sum(-1),0.)
        raw=op.dc_coefficients(*values,16,'raw')
        raw_grads=torch.autograd.grad((raw*weights).sum(),values,allow_unused=True)
        check(all(raw_grads[i] is None for i in (1,2,3,4,5,9)), 'Raw acquired unused geometry/time gradients')
        record('raw_time_scales_rotations_unused')
        for mode in CONTRACT['modes']:
            dc=op.dc_coefficients(*values,1,mode)
            g=torch.autograd.grad((dc*weights).sum(),values,allow_unused=True)
            check(all(g[i] is None for i in range(10) if i!=6), 'DC-only has non-SH0 gradient')
            close(f'{mode}_DC_only_SH0_VJP',g[6],weights)

        for control in ('t_equals_mu_t','zero_velocity'):
            values=fixture(n=1)
            if control=='t_equals_mu_t':
                values[1]=values[9].reshape(1,1).detach().clone().requires_grad_()
            else:
                values[4]=torch.tensor([[1.,0.,0.,0.]],dtype=torch.float64,requires_grad=True)
                values[5]=values[4].detach().clone().requires_grad_()
            c=op.dc_coefficients(*values,16,'conditional'); b=op.dc_coefficients(*values,16,'raw')
            close(control+'_forward_only_equivalence',c,b)
            g=torch.autograd.grad((c*weights[:1]).sum(),values,allow_unused=True)
            tested=g[1] if control=='t_equals_mu_t' else torch.cat((g[4],g[5]),dim=-1)
            check(tested.abs().max()>1e-8,control+' incorrectly treated as full gradient degeneracy')
            record(control+'_nonzero_expected_geometry_VJP',max_abs=float(tested.abs().max()))

        values=fixture(n=1); shifted=[x.detach().clone().requires_grad_() for x in values]
        translation=torch.tensor([1.2,-2.3,.8],dtype=torch.float64)
        shifted[0]=shifted[0]+translation; shifted[8]=shifted[8]+translation
        for mode in CONTRACT['modes']:
            close(mode+'_common_camera_geometry_translation',op.dc_coefficients(*values,16,mode),op.dc_coefficients(*shifted,16,mode))
        colors=torch.tensor([[[-.25,2.,.25]]],dtype=torch.float64)
        values[6]=((colors-.5)/op.C0).requires_grad_()
        close('DC_preserves_negative_and_above_one_color',.5+op.C0*op.dc_coefficients(*values,1,'conditional'),colors)

        for bad in ('zero_left','zero_right','zero_b','overflow_variance','zero_direction','nonfinite','wrong_dtype','invalid_bases','invalid_mode'):
            values=fixture(n=1); bases,mode=16,'conditional'
            if bad.startswith('zero_') and bad in ('zero_left','zero_right'):
                values[4 if bad=='zero_left' else 5]=torch.zeros((1,4),dtype=torch.float64)
            elif bad=='zero_b': values[2]=torch.full((1,3),-1000.,dtype=torch.float64);values[3]=torch.full((1,1),-1000.,dtype=torch.float64)
            elif bad=='overflow_variance': values[2]=torch.full((1,3),1000.,dtype=torch.float64)
            elif bad=='zero_direction': values[0]=values[8].reshape(1,3);mode='raw'
            elif bad=='nonfinite': values[0]=torch.full((1,3),float('nan'),dtype=torch.float64)
            elif bad=='wrong_dtype': values[0]=values[0].float()
            elif bad=='invalid_bases': bases=2
            elif bad=='invalid_mode': mode='other'
            try: op.dc_coefficients(*values,bases,mode)
            except ValueError: record('reject_'+bad)
            else: raise AssertionError('Invalid input accepted: '+bad)
        check(not torch.cuda.is_initialized(),'CUDA initialized')
        check(not any(x=='PIL.Image' or x.startswith('FasterGS4DCudaBackend') for x in sys.modules),'Forbidden import')
        result['cuda_initialized']=False
        result['complete']=True
    except BaseException as caught:
        error=caught; result['error']={'type':type(caught).__name__,'message':str(caught),'traceback':traceback.format_exc()}
    finally:
        result['source_sha256_after']={p:sha(p) for p in bindings}
        if result['source_sha256_after']!=bindings:
            error=error or RuntimeError('Bound source changed');result['complete']=False
        with (OUT/'result.json').open('x',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({'complete':result['complete'],'checks':len(result['checks'])}),flush=True)
    if error is not None: raise RuntimeError('CPU check failed; evidence preserved') from error


if __name__=='__main__': main()
