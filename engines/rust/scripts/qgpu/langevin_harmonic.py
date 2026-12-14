"""Stationary temperatures of two Langevin integrators on a harmonic oscillator (exact, no sampling).

QGPU/rustFEP leap-frog (noise added to the half-step velocity) versus BAOAB.
T_conf = w^2 <x^2> / kT, T_kin = <v^2> / kT; exact dynamics gives 1 for both.
Run: python3 scripts/qgpu/langevin_harmonic.py (stdlib only).
"""
# Stationary moments of the QGPU/rustFEP Langevin leapfrog on a harmonic oscillator (m=1, kT=1):
#   v' = c1*(v - w^2 x dt) + c2*xi,  x' = x + v' dt
import math
def solve(M, y):
    n=len(y); M=[r[:]+[y[i]] for i,r in enumerate(M)]
    for i in range(n):
        p=max(range(i,n), key=lambda r: abs(M[r][i])); M[i],M[p]=M[p],M[i]
        for r in range(n):
            if r!=i:
                f=M[r][i]/M[i][i]; M[r]=[a-f*b for a,b in zip(M[r],M[i])]
    return [M[i][n]/M[i][i] for i in range(n)]
def moments(w,g,dt):
    c1=math.exp(-g*dt); c2=math.sqrt(1-c1*c1)
    A=[[1-c1*w*w*dt*dt, c1*dt],[-c1*w*w*dt, c1]]; b=[c2*dt,c2]
    K=[[A[i][k]*A[j][l] for k in range(2) for l in range(2)] for i in range(2) for j in range(2)]
    M=[[(1 if r==c else 0)-K[r][c] for c in range(4)] for r in range(4)]
    S=solve(M,[b[i]*b[j] for i in range(2) for j in range(2)])
    return S[0]*w*w, S[3]
for wdt in (0.2,0.5,0.8,1.0,1.2):
    row=[]
    for gdt in (0.004,0.04,0.4):
        tc,tk=moments(wdt,gdt,1.0); row.append(f"g*dt={gdt}: Tconf={tc:.3f} Tkin={tk:.3f}")
    print(f"w*dt={wdt}: "+" | ".join(row))

def baoab(w,g,dt):
    # state (x, v) at full step; one step = B A O A B
    c1=math.exp(-g*dt); c2=math.sqrt(1-c1*c1)
    def mul(P,Q): return [[sum(P[i][k]*Q[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    B=[[1,0],[-w*w*dt/2,1]]; Aa=[[1,dt/2],[0,1]]; O=[[1,0],[0,c1]]
    # noise enters at O: vector (0,c2) then propagated by A then B
    pre=mul(O,mul(Aa,B)); post=mul(B,Aa)
    A=mul(post,pre); bvec=[post[0][1]*c2, post[1][1]*c2]
    K=[[A[i][k]*A[j][l] for k in range(2) for l in range(2)] for i in range(2) for j in range(2)]
    M=[[(1 if r==c else 0)-K[r][c] for c in range(4)] for r in range(4)]
    S=solve(M,[bvec[i]*bvec[j] for i in range(2) for j in range(2)])
    return S[0]*w*w, S[3]
print("BAOAB:")
for wdt in (0.2,0.5,0.8,1.0,1.2):
    print(f"w*dt={wdt}: "+" | ".join(f"g*dt={g}: Tconf={baoab(wdt,g,1.0)[0]:.3f} Tkin={baoab(wdt,g,1.0)[1]:.3f}" for g in (0.004,0.04,0.4)))
