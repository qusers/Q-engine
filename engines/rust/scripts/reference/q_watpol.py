"""Assembler contract/reference for Q's stateful water polarisation setup.

rustFEP evaluates the per-water energy/gradient. This explicit production-precision
reference constructs shells, ranks waters and advances Q's F32 correction state.
It is not wired into the system assembler. Q provenance and licensing:
reference/PROVENANCE.md.
"""
import copy
import math
from q_num import f32, sub, norm, dot

PI=f32(math.pi)
RHO=f32(.0335)

def shells(radius, total_q_charge, oxygen_charge, bond_length, angle_degrees):
    """wat_shells: raw water charge; angle uses production F32 pi / 180."""
    if not all(map(math.isfinite,[radius,total_q_charge,oxygen_charge,bond_length,angle_degrees])):
        raise ValueError('nonfinite setup')
    if radius<=3 or bond_length<=0 or not 0<angle_degrees<180 or oxygen_charge>=0:
        raise ValueError('invalid water sphere setup')
    mu=f32(-f32(oxygen_charge)*bond_length*math.cos(angle_degrees*(PI/180.)/2.))
    drs=f32(f32(3.0001)/f32(.5))
    count=int(-.5+math.sqrt(2*drs+.25))
    result=[];rout=radius;capacity=0
    for i in range(1,count+1):
        dr=f32(f32(.5)*i);ri=rout-dr
        volume=rout**3-ri**3
        capacity=max(capacity,int(4*PI/3*volume*RHO))
        rshell=(.5*(rout**3+ri**3))**f32(1/3)
        denominator=f32(f32(RHO*mu)*f32(4.))*PI*rshell**2
        cstb=f32(total_q_charge*f32(.98750)/denominator)
        if abs(cstb)>1:raise ValueError('Q correction acos(cstb) is undefined')
        result.append(dict(rout=f32(rout),dr=dr,cstb=cstb,theta_corr=0.,avtheta=0.,avn_insh=0.))
        rout-=dr
    return dict(pi=PI,mu=mu,count=count,capacity=int(f32(capacity*f32(1.5))),shells=result)

def target(rank,count,cstb):
    """F32 angular-bin expression -> F64 acos and correction -> clamp by F32 pi."""
    if not 1<=rank<=count or count>16777216 or not math.isfinite(cstb):raise ValueError('invalid rank/table')
    arg=f32(1.+f32(f32(1.-f32(2.*f32(rank)))/f32(count)))
    theta=math.acos(arg)
    return min(PI,max(0.,theta-3.*math.sin(theta)*f32(cstb)/2.))

def orientation(positions,centre):
    o,h1,h2=positions
    # Q arithmetic (not a numerically stabler difference-of-splits form).
    a=[h1[i]+h2[i]-2.*o[i] for i in range(3)]
    b=sub(o,centre);rm,rc=norm(a),norm(b)
    if not rm>0 or not rc>0:raise ValueError('undefined water direction')
    a=[v/rm for v in a];b=[v/rc for v in b]
    return math.acos(min(1.,max(-1.,dot(a,b)))),rc

def prepare(case):
    """One force call; returns immutable plan and post-call state. Rank is rebuilt.

    Supply pre-call theta_corr/avtheta/avn_insh, not values already updated for
    this step. Calling twice advances accumulators twice, just as Q does.
    """
    setup=shells(case['radius'],case['qcharge'],case['oxygen_charge'],case['bond_length'],case['angle_degrees'])
    state=copy.deepcopy(setup['shells'])
    for i,s in enumerate(state):
        for key in ['theta_corr','avtheta','avn_insh']:s[key]=f32(case[key][i])
    groups=[[] for _ in state];angles=[0.]*len(case['waters'])
    for iw,water in enumerate(case['waters']):
        if water['excluded']:continue
        theta,rc=orientation(water['positions'],case['centre']);angles[iw]=theta
        if rc>f32(state[-1]['rout']-state[-1]['dr']):
            index=len(state)-1
            while index>0 and rc>state[index]['rout']:index-=1
            groups[index].append(iw)
    groups=[sorted(g,key=lambda i:angles[i]) for g in groups] # strict Q tie -> input order
    if case['step']!=0 and case['step']%100==0:
        for s in state:
            s['avtheta']=f32(s['avtheta']/f32(100.))
            s['avn_insh']=f32(s['avn_insh']/f32(100.))
            s['theta_corr']=f32(f32(s['theta_corr']+s['avtheta'])-f32(math.acos(s['cstb'])))
            s['avtheta']=0.;s['avn_insh']=0.
    plan=[None]*len(case['waters'])
    for s,group in zip(state,groups):
        for rank,iw in enumerate(group,1):
            plan[iw]=dict(theta0=target(rank,len(group),s['cstb']),correction=s['theta_corr'])
        if group:
            s['avtheta']=f32(s['avtheta']+sum(angles[i] for i in group)/float(len(group)))
            s['avn_insh']=f32(s['avn_insh']+len(group))
        s['n_insh']=len(group)
    return dict(setup=setup,state=state,plan=plan,groups=groups,angles=angles)
