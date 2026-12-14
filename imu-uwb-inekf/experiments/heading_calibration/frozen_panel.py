"""Previous model and sensor adapters. Verify immutability before using cached traces."""
from pathlib import Path
from hashlib import sha256
import sys

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent/"heading_unified"
sys.path.insert(0,str(BASE))
from streams_unified import (np, pd, load, roster, combine, inherited, frozen, observed,
                             OUT as OLD, lock, PREFIX, Rotation, WORKERS, align)
from trajectories import BANK, source
from cue_diagnostics import full, macro
from motion_filter import local, prepare, pilot
from unified import resolve
from fault_tracks import FAULTS, OFFSETS

OUT = ROOT/"evidence"
CACHE = ROOT/"results"
for folder in OUT,CACHE:
    folder.mkdir(exist_ok=True)
MOTION = "73cd72fe88068b177be66bd438662f59c6a07f1c3eb55bb498e789b676f6b9c0"
if sha256((BASE/"motion_filter.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=MOTION:
    raise RuntimeError("The motion model must match a0b947e.")


def previous_wide(file):
    with np.load(source(file)) as f:
        return f["wide"]


def trials(r):
    wide = previous_wide(r.file)
    yield 0,np.concatenate([np.load(BANK/(r.file+"_live.npy"))[None],wide])
    values = np.load(FAULTS/(r.file+".npy"))
    for fault,narrow in zip(OFFSETS,values,strict=True):
        yield fault,np.concatenate([narrow[None],wide])


def wrap(x):
    return (x+180.)%360.-180.


def project(p,bank):
    """Mix only at publication, with exact relative branch mass p."""
    from scipy.special import softmax
    w = softmax(-bank[1:,:,19],axis=0)
    weights = np.vstack((p,w*(1.-p)))
    y = (weights[:,:,None]*bank).sum(axis=0)
    y[:,0] = bank[0,:,0]
    a,_,b = np.linalg.svd(y[:,7:16].reshape(-1,3,3))
    a[:,:,-1] *= np.sign(np.linalg.det(a@b))[:,None]
    y[:,7:16] = (a@b).reshape(-1,9)
    return y
