"""A dimension-three support set suffices for each planar endpoint obstruction."""
from itertools import combinations
import numpy as np


def balls(dist):
    """Smallest enclosing radii for every pair and triple, from Euclidean distances."""
    k = dist.shape[-1]
    i,j = np.triu_indices(k,1)
    pair = dist[...,i,j]*.5
    i,j,h = np.array(list(combinations(range(k),3))).T
    a,b,c = np.sort(np.stack([dist[...,i,j],dist[...,i,h],dist[...,j,h]]),axis=0)
    acute = c*c<a*a+b*b
    value = c*.5
    x,y,z = a[acute],b[acute],c[acute]
    value[acute] = x*y*z/np.sqrt((x+y+z)*(x+y-z)*(z+x-y)*(z+y-x))
    return np.concatenate((pair,value),axis=-1)


def threshold(output,measurement,tol):
    """First noise radius allowing an infeasible tolerance; infinity means no obstruction."""
    return np.min(np.where(output>tol,measurement,np.inf),axis=-1)


def ambiguity(output,measurement,noise):
    return np.max(np.where(measurement<=noise,output,0.),axis=-1)


def curve(output,measurement,pair_count):
    """Maximum additive loss from pairs alone over the *entire* noise axis."""
    x = measurement[...,:pair_count]
    v = output[...,:pair_count]
    gain = np.zeros(v.shape[:-1])
    ratio = np.ones_like(gain)
    for j in range(pair_count,output.shape[-1]):
        represented = ambiguity(v,x,measurement[...,j,None])
        diff = output[...,j]-represented
        gain = np.maximum(gain,diff)
        ratio = np.maximum(ratio,np.divide(output[...,j],represented,out=np.ones_like(gain),
                                           where=represented>1.e-10))
    return gain,ratio
