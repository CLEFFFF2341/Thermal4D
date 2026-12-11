"""Independent RGB compositing and finite-difference checks, including native DTG alpha boundaries."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"deployment"))
import numpy as np
from dtg_polish_raster import evaluate, DLL, SOURCE, sha


def check():
    s=np.array([[1,2,.08,.01,.07,.35,0,0,1,1],[2,1,.1,-.01,.12,.5,0,0,1,1]],np.float32)
    colors=np.array([[.16,.71,.32],[.85,.46,.37]],np.float32)
    target=np.full((5,5,3),.55,np.float32)
    image,b,h=evaluate(s,colors,target,5,5)
    yy,xx=np.mgrid[:5,:5]
    back=np.ones_like(target,dtype=float)
    for row,c in reversed(list(zip(s,colors))):
        x,y=xx-row[0],yy-row[1]
        alpha=row[5]*np.exp(-.5*(row[2]*x*x+2*row[3]*x*y+row[4]*y*y))
        back+=alpha[...,None]*(c-back)
    np.testing.assert_allclose(image,back,rtol=0,atol=2e-7)
    max_b=max_h=0.
    for i in range(len(s)):
        deriv=[]
        for axis in range(2):
            plus=s.copy(); minus=s.copy()
            plus[i,axis]+=.002; minus[i,axis]-=.002
            derivative=(evaluate(plus,colors,None,5,5)[0]-evaluate(minus,colors,None,5,5)[0])/(plus[i,axis]-minus[i,axis])
            deriv.append(derivative.ravel())
        j=np.array(deriv,dtype=float)
        bb=j@(target-image).ravel(); hh=j@j.T
        max_b=max(max_b,float(np.max(np.abs(bb-b[i,0]))))
        max_h=max(max_h,float(np.max(np.abs(hh.ravel()[[0,1,3]]-h[i,0]))))
    assert max_b<.0001 and max_h<.00003
    # Third accepted alpha would cross the threshold, so DTG skips it and stops.
    peak=np.tile(np.array([0,0,1,0,1,1,0,0,1,1],np.float32),(3,1))
    peak[1,5]=.98
    im,_,_=evaluate(peak,np.array([[0,0,0],[0,0,0],[1,0,0]],np.float32),None,1,1)
    np.testing.assert_allclose(im,.0002,rtol=0,atol=4e-8)
    return dict(source_sha256=sha(SOURCE),dll_sha256=sha(DLL),max_forward_error=float(np.abs(image-back).max()),
                max_jtr_error=max_b,max_jtj_error=max_h,cap_and_early_stop=True)


if __name__=="__main__":
    (HERE/"raster_check.json").write_text(json.dumps(check(),indent=2)+"\n",encoding="utf8")
