import sys, struct, numpy as np
def read(p):
    b=open(p,'rb').read()
    n=struct.unpack('<i',b[0:4])[0]; nat3=struct.unpack('<i',b[4:8])[0]
    return np.frombuffer(b[8:8+8*nat3],'<f8').reshape(-1,3)
runs=sys.argv[1:]
X={r:read(r+'/eq1.re') for r in runs}
lig=slice(4795,4908); prot=slice(0,4795); wat=slice(4908,None)
for i,a in enumerate(runs):
    for b in runs[i+1:]:
        d=np.linalg.norm(X[a]-X[b],axis=1)
        print(f"{a:16s} {b:16s} all rms {np.sqrt((d**2).mean()):.4f} max {d.max():.3f} | prot {np.sqrt((d[prot]**2).mean()):.4f} lig {np.sqrt((d[lig]**2).mean()):.4f} wat {np.sqrt((d[wat]**2).mean()):.4f}")
