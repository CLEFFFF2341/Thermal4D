"""Synthetic verification of registered per-edge orientation tensors and normal equations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"deployment"))
import registered_structure_loss as loss
import numpy as np
from scipy.ndimage import correlate1d


def independent_orientation(image):
    a = image.astype(np.float64)
    taps = np.exp(-np.arange(-6,7)**2/8.)
    taps /= taps.sum()
    smooth = correlate1d(correlate1d(a,taps,axis=0,mode="mirror"),taps,axis=1,mode="mirror")
    d, s = [-1,0,1], np.array([1,2,1])/8
    gx = correlate1d(correlate1d(smooth,d,axis=1,mode="mirror"),s,axis=0,mode="mirror")
    gy = correlate1d(correlate1d(smooth,d,axis=0,mode="mirror"),s,axis=1,mode="mirror")
    z = np.stack((gx,gy),axis=-1)
    tensor = np.einsum("hwci,hwcj->hwij",z,z)/3
    eps = (2/255)**2
    return (tensor+.5*eps*np.eye(2))/(np.trace(tensor,axis1=2,axis2=3)[...,None,None]+eps)


def test():
    rng=np.random.default_rng(20261118)
    y,x=np.mgrid[:240,:320]
    rgb=(rng.random((240,320,3),dtype=np.float32)*.13).astype(np.float32)
    rgb[116,120]=[0,.75,0]
    irs=[]
    for phase in (0.,.8):
        phases=(x*.41+y*y*.001+phase,y*.29+x*x*.00075+4*phase,.1*x-.31*y+7*phase)
        irs.append(np.rint((1+np.sin(np.stack(phases,axis=-1)))*127.5).astype(np.uint8))
    correct, wrong = (20,-12), (-12,20)
    fields=loss.make_metrics(rgb,*irs,correct,wrong)
    assert tuple(fields)==loss.GROUPS and fields["rgb_pixel"] is None
    originals=[rgb,*(p.astype(np.float32)/255 for p in irs)]
    refs=[independent_orientation(p) for p in originals]
    for original,ref in zip(originals,refs):
        pxx,pxy,pyy=loss._orientation(original)
        np.testing.assert_allclose(pxx,ref[...,0,0],atol=9e-6,rtol=0)
        np.testing.assert_allclose(pxy,ref[...,0,1],atol=9e-6,rtol=0)
        np.testing.assert_allclose(pyy,ref[...,1,1],atol=9e-6,rtol=0)
    w=np.zeros((239,319),np.float64)
    luma=rgb.astype(np.float64)@np.array([.2126,.7152,.0722])
    area=(slice(40,199),slice(64,255))
    native=np.maximum.reduce([luma[:-1,:-1],luma[:-1,1:],luma[1:,:-1]])
    w[area]=np.clip(1-native[area]/.2,0,1)
    support=w>0
    assert support.sum()==191*159-3 and not support[116,120] and not support[115,120] and not support[116,119]
    assert support[40,64] and support[198,254] and not support[199,254] and not support[198,255]
    error=0.
    refs_by_arm={ "candidate":(1,correct),"raw_ir":(1,(0,0)),"wrongtime":(2,wrong),"rgb_orientation":(0,(0,0))}
    for group,m in fields.items():
        if m is None:
            continue
        xx,xy,yy=m
        assert all(v.dtype==np.float32 and v.shape==w.shape and not np.any(v[~support]) for v in m)
        assert np.all(xx>=0) and np.all(yy>=0) and np.min(xx*yy-xy*xy)>=-1e-7
        np.testing.assert_allclose(xx+yy,w,rtol=0,atol=3e-7)
        if group=="isotropic":
            np.testing.assert_array_equal(xx,yy)
            assert not np.any(xy)
            continue
        source,(dx,dy)=refs_by_arm[group]
        tensor=refs[source][40+dy:199+dy,64+dx:255+dx]
        want=w[area][...,None,None]*tensor
        for value,(a,b) in zip(m,((0,0),(0,1),(1,1)),strict=True):
            residual=np.abs(value[area]-want[...,a,b])
            error=max(error,float(residual.max()))
            assert residual.max()<9e-6
    assert np.max(np.abs(fields["candidate"][0]-fields["raw_ir"][0]))>.1
    red=np.zeros_like(rgb); red[...,0]=.4
    blue=red[...,::-1]
    gain=lambda x:2*loss.make_metrics(x,*irs,correct,wrong)["isotropic"][0][62,88]
    np.testing.assert_allclose([gain(red),gain(blue)],[1-.2126*.4/.2,1-.0722*.4/.2],atol=2e-7)

    # A dense independent matrix on a small rectangle checks channel order, sign, boundaries and the factor 2.
    h,w2=6,9
    size=h*w2
    atoms=(h-1)*(w2-1)
    D=np.zeros((2*atoms,size))
    for i in range(h-1):
        for j in range(w2-1):
            k=2*(i*(w2-1)+j)
            b=i*w2+j
            D[k,b],D[k,b+1],D[k+1,b],D[k+1,b+w2]=-1,1,-1,1
    groups=fields["candidate"]
    metric=tuple(m[70:70+h-1,99:99+w2-1].copy() for m in groups)
    K=np.zeros((2*atoms,2*atoms))
    n=2*np.arange(atoms)
    K[n,n],K[n,n+1],K[n+1,n],K[n+1,n+1]=metric[0].ravel(),metric[1].ravel(),metric[1].ravel(),metric[2].ravel()
    B=np.eye(size)+2*D.T@K@D
    r,step=[rng.normal(size=(h,w2,3)) for _ in range(2)]
    flux=rng.normal(size=(h-1,w2-1,3,2))
    dt=np.zeros_like(r)
    loss._add_adjoint(dt,flux[...,0],flux[...,1])
    dd=np.stack(loss._forward(r),axis=-1)
    dot_error=abs(np.vdot(dd,flux)-np.vdot(r,dt))
    assert dot_error<1e-11
    out=loss.normal_residual(r,metric)
    expected=(B@r.reshape(size,3)).reshape(h,w2,3)
    np.testing.assert_allclose(out,expected,atol=2e-14)
    normal32=loss.normal_residual(r.astype(np.float32),metric)
    assert normal32.dtype==np.float32 and normal32.flags.c_contiguous
    np.testing.assert_allclose(normal32,expected,atol=2e-6,rtol=0)
    energy=loss.objective(r,metric)
    np.testing.assert_allclose(energy,np.vdot(r,expected),rtol=2e-14)
    eps=1e-5
    slope=(loss.objective(r+eps*step,metric)-loss.objective(r-eps*step,metric))/(2*eps)
    derivative_error=abs(slope-2*np.vdot(out,step))
    assert derivative_error<1e-7
    r[...,1:]=0
    assert not np.any(loss.normal_residual(r,metric)[...,1:])
    np.testing.assert_array_equal(loss.normal_residual(r,None),r)
    np.testing.assert_allclose(loss.objective_terms(r,None),[np.sum(r*r),0],rtol=2e-14)
    return dict(passed=True,real_images_opened=0,rng_seed=20261118,groups=loss.GROUPS,
                op_sha256=sha256(Path(loss.__file__).read_bytes()).hexdigest(),test_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                reference="independent SciPy Gaussian/Sobel in mirror mode and dense matrix for D and Q",
                weighted_tensor_max_abs_diff=error,DT_dot_error=float(dot_error),finite_difference_abs_error=float(derivative_error),
                common_active_origins=int(support.sum()),offsets=[correct,wrong],eps=float(loss.EPS),numpy=np.__version__,opencv=loss.cv2.__version__)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    result=json.dumps(test(),indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(result+"\n",encoding="utf8")
    print(result)
