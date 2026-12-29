import numpy as np, json
rng=np.random.default_rng(7)
H=W=400
y,x=np.mgrid[0:H,0:W].astype(float)
# albedo: smoothed random texture on structure, plainer background
tex=rng.normal(0,1,(H,W))
for _ in range(3):
    tex=(np.roll(tex,1,0)+np.roll(tex,-1,0)+np.roll(tex,1,1)+np.roll(tex,-1,1)+4*tex)/8
tex/=tex.std()
structure=(x>=150)&(x<250)
albedo=np.where(structure,0.62+0.10*tex,0.35+0.03*tex)
# cylindrical vertical structure: normal rotates across width
theta=np.clip((x-200)/50,-1,1)*1.1
nx,ny,nz=np.sin(theta),np.zeros_like(theta),np.cos(theta)
def render(sun_az_deg, dy_true=0.0, shadow=True):
    az=np.deg2rad(sun_az_deg); el=np.deg2rad(35)
    L=np.array([np.sin(az)*np.cos(el),-np.sin(el),np.cos(az)*np.cos(el)])
    diffuse=np.clip(nx*L[0]+ny*L[1]+nz*L[2],0,1)
    illum=0.35+0.85*diffuse
    if shadow:
        # shadow boundary from a nearby edge: line sweeping as sun azimuth changes
        boundary=200+2.2*(sun_az_deg) + 0.35*(x-200)  # y of shadow edge
        illum=illum*np.where(y>boundary,0.45,1.0)
        # soften boundary
        illum=illum # hard edge is the point: photometric edge moves
    img=albedo*illum
    if dy_true:
        ys=np.clip(y-dy_true,0,H-1); y0=np.floor(ys).astype(int); y1=np.minimum(y0+1,H-1); f=ys-y0
        img=img[y0,x.astype(int)]*(1-f)+img[y1,x.astype(int)]*f
    return img
def lk(a,b,roi):
    gy,gx=np.gradient((a+b)/2); gt=b-a
    A=np.stack([gx[roi],gy[roi]],1); rhs=-gt[roi]
    sol,*_=np.linalg.lstsq(A,rhs,rcond=None)
    return sol  # u,v px
roi=np.zeros((H,W),bool); roi[60:340,160:240]=True
results={}
base=render(-30)
for az in [-20,-10,0,10,20,30]:
    u,v=lk(base,render(az),roi)
    results[f"static_az_-30_to_{az}"]={"u_px":round(float(u),3),"v_px":round(float(v),3),"true_dy":0}
# incremental, like frame-to-frame tracking over a morning
u=v=0
for az0,az1 in zip(range(-30,31,5),range(-25,36,5)):
    du,dv=lk(render(az0),render(az1),roi); u+=du; v+=dv
results["static_cumulative_-30_to_35"]={"u_px":round(float(u),3),"v_px":round(float(v),3),"true_dy":0}
# counterfactuals
u,v=lk(render(0),render(0,dy_true=0.5),roi); results["true_+0.5px_fixed_illum"]={"u_px":round(float(u),3),"v_px":round(float(v),3),"true_dy":0.5}
u,v=lk(render(-10),render(10,dy_true=0.5),roi); results["true_+0.5px_plus_sun_sweep"]={"u_px":round(float(u),3),"v_px":round(float(v),3),"true_dy":0.5}
u,v=lk(render(-10,shadow=False),render(10,shadow=False),roi); results["static_no_shadow_shading_only"]={"u_px":round(float(u),3),"v_px":round(float(v),3),"true_dy":0}
print(json.dumps(results,indent=1))
# save frames for a strip image
from PIL import Image
frames=[render(az) for az in (-30,0,30)]
strip=np.hstack([np.clip(f,0,1.2)/1.2 for f in frames])
import os
Image.fromarray((strip*255).astype(np.uint8)).save(os.path.join(os.path.dirname(os.path.abspath(__file__)),"sun-sweep-strip.png"))
