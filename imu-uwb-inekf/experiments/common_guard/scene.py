"""Load read-only replay data. The estimation modules have no reference inputs."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'orbit_recovery'))
from stream import read,run,samples,np,pd,njit,ARMS,P0,perf_counter,norm,gap,JOBS
from finite import G,preintegrate,seed,rotation,solve
sys.path.insert(0,str(HERE))
OUT = HERE/'evidence'
TEMP = HERE.parents[2]/'agent/codex/common_guard'
CACHE = TEMP/'cache'
RHO = .2
MODES = ('shared','zero','split','line')
