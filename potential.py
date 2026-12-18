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


def single_step(reader):
    """Reject implicit BP step zero and inconsistent numbered-file metadata."""
    if reader.reader.num_steps() != 1:
        raise ValueError(f"{reader.path}: expected a single BP step. Select staged data with --pot-step")
    match=re.fullmatch(r"xgc\.(?:2d|3d)\.(\d+)\.bp", Path(reader.path).name)
    step=int(match.group(1)) if match else None
    if "gstep" in reader.variables:
        recorded=reader.scalar("gstep")
        if step is not None and step != recorded:
            raise ValueError(f"{reader.path}: gstep {recorded} disagrees with filename")
        step=int(recorded)
    return step


def reference_potential(directory, xgc, filename, steps, nnode):
    """Return time-averaged components and the actual (path, global step) pairs."""
    if filename is not None:
        if steps is not None:
            raise ValueError("Select either a potential file or global steps")
        path=(Path(directory)/filename).resolve(strict=True)
        with open_bp(path) as reader:
            step=single_step(reader)
            pot0,dpot=potential_components(reader,nnode)
            return pot0,dpot.mean(axis=0),[(str(path),step)]

    product="2d" if xgc=="xgca" else "3d"
    steps=list(steps) if steps is not None else []
    if not steps:
        raise ValueError("pot_steps must contain at least one global time step")
    pot0=np.zeros(nnode,dtype=float)
    dpot=np.zeros(nnode,dtype=float)
    sources=[]
    for step in steps:
        with open_step(directory,product,int(step),staged_product="3d") as reader:
            if reader.step is None:
                single_step(reader)
            p0,dp=potential_components(reader,nnode)
            pot0+=p0
            dpot+=dp.mean(axis=0)
            sources.append((str(Path(reader.path).resolve()),int(step)))
    return pot0/len(steps),dpot/len(steps),sources
