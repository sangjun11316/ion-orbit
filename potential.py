"""Read electrostatic potential components on the native XGC mesh."""

from pathlib import Path
import re
import numpy as np

from xgc_io import open_bp, open_step


def potential_components(reader, nnode):
    pot0=np.asarray(reader.read("pot0"),dtype=float).reshape(-1)
    dpot=np.asarray(reader.read("dpot"),dtype=float)
    if dpot.ndim==1: dpot=dpot[None,:]
    if pot0.shape!=(nnode,) or dpot.ndim!=2 or dpot.shape[1]!=nnode:
        raise ValueError(f"{reader.path}: potential shape does not match the mesh")
    return pot0,dpot


def reference_potential(directory, xgc, filename, steps, nnode):
    """Time-average the two applied axisymmetric potential components."""
    product="2d" if xgc=="xgca" else "3d"
    if steps is None:
        # A numbered filename can also select a step in staged XGC output.
        match=re.fullmatch(r"xgc\.(?:2d|3d)\.(\d+)\.bp",Path(filename).name)
        if match:
            steps=[int(match.group(1))]
        else:
            with open_bp(Path(directory)/filename) as reader:
                pot0,dpot=potential_components(reader,nnode)
                return pot0,dpot.mean(axis=0)
    steps=list(steps)
    if not steps:
        raise ValueError("pot_steps must contain at least one global time step")
    pot0=np.zeros(nnode,dtype=float)
    dpot=np.zeros(nnode,dtype=float)
    for step in steps:
        with open_step(directory,product,int(step),staged_product="3d") as reader:
            p0,dp=potential_components(reader,nnode)
            pot0+=p0
            dpot+=dp.mean(axis=0)
    return pot0/len(steps),dpot/len(steps)
