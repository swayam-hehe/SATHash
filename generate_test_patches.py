import numpy as np, struct, os

rng = np.random.default_rng(42)

def _p(fmt,*a): return struct.pack('<'+fmt,*a)

def write_geotiff_10band(filepath, arr, lat=20.0, lon=78.0):
    H,W,C = arr.shape
    assert C==10 and arr.dtype==np.uint16
    raw = arr.tobytes()
    bps   = b''.join(_p('H',16) for _ in range(10))
    sfmt  = b''.join(_p('H',1)  for _ in range(10))
    sw    = b'SatHash-TestPatch\x00'
    geo_scale = b''.join(_p('d',v) for v in [0.0001,0.0001,0.0])
    tiepoint  = b''.join(_p('d',v) for v in [0,0,0,lon,lat,0])
    geokeys   = b''.join(_p('H',v) for v in [1,1,0,3,1024,0,1,2,1025,0,1,1,2048,0,1,4326])

    ENTRIES=[]; EXTRA=bytearray()
    SHORT=3; LONG=4; DOUBLE=12; ASCII=2

    def inl(tag,typ,count,val):
        v = _p('HH',val,0) if typ==SHORT else _p('I',val)
        ENTRIES.append((tag,typ,count,v,None))
    def ext(tag,typ,count,blob):
        ENTRIES.append((tag,typ,count,None,blob))

    inl(256,SHORT,1,W); inl(257,SHORT,1,H)
    ext(258,SHORT,10,bps)
    inl(259,SHORT,1,1); inl(262,SHORT,1,1)
    inl(273,LONG,1,0)   # StripOffsets placeholder
    inl(277,SHORT,1,10); inl(278,SHORT,1,H)
    inl(279,LONG,1,len(raw)); inl(284,SHORT,1,1)
    ext(285,ASCII,len(sw),sw)
    ext(33550,DOUBLE,3,geo_scale)
    ext(33922,DOUBLE,6,tiepoint)
    ext(34735,SHORT,16,geokeys)
    ext(339,SHORT,10,sfmt)

    N=len(ENTRIES)
    IFD_SZ = 2+N*12+4
    IFD_ST = 8
    EX_ST  = IFD_ST+IFD_SZ
    extra_blob=bytearray()
    resolved=[]
    for tag,typ,count,val,blob in ENTRIES:
        if blob is None:
            resolved.append((tag,typ,count,val))
        else:
            off=EX_ST+len(extra_blob); extra_blob+=blob
            resolved.append((tag,typ,count,_p('I',off)))
    IMG_ST=EX_ST+len(extra_blob)
    patched=[]
    for tag,typ,count,val in resolved:
        if tag==273: val=_p('I',IMG_ST)
        patched.append((tag,typ,count,val))
    ifd=_p('H',N)
    for tag,typ,count,val in patched:
        ifd+=_p('HHI',tag,typ,count)+val
    ifd+=_p('I',0)
    with open(filepath,'wb') as f:
        f.write(b'II'+_p('H',42)+_p('I',IFD_ST)+ifd+extra_blob+raw)

def sf(fn, base, H=120, W=120): return fn(float(base),H,W)

def urban(b,H=120,W=120):
    yy,xx=np.mgrid[:H,:W]
    roads=np.clip((xx%15<2).astype(float)+(yy%15<2).astype(float),0,1)
    return b*(0.8+0.35*roads)+rng.normal(0,b*0.04,(H,W))

def forest(b,H=120,W=120):
    out=np.full((H,W),b)
    for _ in range(28):
        cx,cy=rng.integers(5,W-5),rng.integers(5,H-5)
        r=rng.integers(4,12); yy,xx=np.ogrid[:H,:W]
        out[((xx-cx)**2+(yy-cy)**2)<=r**2]=b*rng.uniform(0.85,1.2)
    return out+rng.normal(0,b*0.05,(H,W))

def water(b,H=120,W=120):
    x=np.linspace(0,6*np.pi,W); y=np.linspace(0,6*np.pi,H)
    rip=np.sin(x)[None,:]*0.06+np.cos(y)[:,None]*0.04
    out=b*(1+rip)+rng.normal(0,b*0.015,(H,W))
    for _ in range(5):
