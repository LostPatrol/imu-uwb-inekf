"""Exact planar translation for every branch against every plausible endpoint."""
from scene import njit,np,norm,RHO


@njit(cache=True)
def farthest(P,x,y):
    v = 0.
    for i in range(len(P)):
        v = max(v,(x-P[i,0])**2+(y-P[i,1])**2)
    return np.sqrt(v)


@njit(cache=True,nogil=True)
def circle(P):
    # The smallest enclosing circle is supported by at most three points.
    x,y = P[0]
    r = 0.
    for i in range(len(P)):
        if (x-P[i,0])**2+(y-P[i,1])**2<=(r+1.e-12)**2:
            continue
        x,y = P[i]
        r = 0.
        for j in range(i):
            if (x-P[j,0])**2+(y-P[j,1])**2<=(r+1.e-12)**2:
                continue
            x,y = .5*(P[i]+P[j])
            r = np.hypot(x-P[j,0],y-P[j,1])
            for l in range(j):
                if (x-P[l,0])**2+(y-P[l,1])**2<=(r+1.e-12)**2:
                    continue
                a,b = P[j]-P[i]
                u,v = P[l]-P[i]
                d = 2.*(a*v-b*u)
                if abs(d)<1.e-24:
                    continue
                x = P[i,0]+((a*a+b*b)*v-(u*u+v*v)*b)/d
                y = P[i,1]+(a*(u*u+v*v)-u*(a*a+b*b))/d
                r = np.hypot(x-P[i,0],y-P[i,1])
    return x,y,farthest(P,x,y)


@njit(cache=True,nogil=True)
def shortest(P,R):
    if R<0.:
        return np.array([np.nan,np.nan])
    if farthest(P,0.,0.)<=R:
        return np.zeros(2)
    bx,by = np.nan,np.nan
    best = np.inf
    for i in range(len(P)):
        x,y = P[i]
        d = np.hypot(x,y)
        if d>R:
            u,v = x*(1.-R/d),y*(1.-R/d)
            if farthest(P,u,v)<=R+1.e-9:
                return np.array([u,v])
        for j in range(i):
            a,b = P[j,0]-x,P[j,1]-y
            g = a*a+b*b
            if g>4.*R*R+1.e-12:
                return np.array([np.nan,np.nan])
            if g<=1.e-24:
                continue
            f = np.sqrt(max(0.,R*R/g-.25))
            for sign in (-1.,1.):
                u,v = x+.5*a-sign*f*b,y+.5*b+sign*f*a
                h = np.hypot(u,v)
                if h<best and farthest(P,u,v)<=R+1.e-9:
                    bx,by,best = u,v,h
    return np.array([bx,by])


def action(C,P,D):
    # D is separation of the two convex hulls. The tolerance for truth error
    # is the extra distance from truth to the convex hull of the new cloud.
    Q = (P[:,None]-C[None,:]).reshape(-1,2)
    x,y,r = circle(Q)
    margin = min(D-RHO,RHO-r)
    if margin<=1.e-8:
        return r,margin,np.zeros((2,2))
    out = np.stack([shortest(Q,RHO),shortest(Q,RHO-.5*margin)])
    assert np.isfinite(out).all()
    assert norm(out[0])<=norm(out[1])+1.e-7
    assert norm(out[1])<=np.hypot(x,y)+1.e-7
    assert norm(Q-out[1]).max()<=RHO-.5*margin+1.e-8
    return r,margin,out
