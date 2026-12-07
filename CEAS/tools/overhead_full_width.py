"""Metadata overhead on full-width rows (the per-row metadata is 32 b plain / 40 b protected, so the overhead depends on the row length). Encodes 8 bands x 48 rows x full width of every scene; bands 0-2 are skipped (fewer than P=3 previous bands). Writes results/analysis/overhead_full_width.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edac_v2 import codec as C, data, stream
params=C.CodecParams(omega=4, vmin=6, vmax=9); rows=[]
for ds in data.available():
    sc,_=data.load_scene(ds); nz,ny,nx=sc.shape
    ny_c=48; nzc=8
    rng=np.random.default_rng(5)
    z0=int(rng.integers(0,nz-nzc+1)); y0=int(rng.integers(0,ny-ny_c+1))
    cube=np.ascontiguousarray(sc[z0:z0+nzc,y0:y0+ny_c,:]).astype(np.int64)
    s=stream.encode(cube,params)
    rb=np.diff(s.row_start); full=rb[3*ny_c:]            # bands with all P=3 predictors available
    rows.append((ds,nx,round(full.mean()/nx,2),round(100*32/full.mean(),2),round(100*40/full.mean(),2)))
D=pd.DataFrame(rows,columns=['dataset','width','bits_per_sample','plain_overhead_%','protected_overhead_%'])
print(D.to_string(index=False)); print(D[['plain_overhead_%','protected_overhead_%']].describe().round(2))
D.to_csv(str(Path(__file__).resolve().parents[2] / 'results' / 'analysis' / 'overhead_full_width.csv'),index=False)
