"""Sampled exterior trajectories in the same global orbit order as orbit.bp."""
import numpy as np
from xgc_io import open_bp


class Branch:
  def __init__(self,first,size):
    self.first=first
    self.stop=np.zeros(size,dtype=np.int32) # -1 step limit, 0 reentry, 1 field exit
    self.tau=np.zeros(size)
    self.paths=[np.empty((0,3))]*size

  def store(self,iorb,stop,tau,count,r,z,vp):
    i=iorb-self.first
    self.stop[i]=stop
    self.tau[i]=tau
    self.paths[i]=np.column_stack((r[:count],z[:count],vp[:count]))

  def from_gpu(self,result):
    stop,tau,_,steps,r,z,vp=result
    for i in np.flatnonzero(steps):
      self.store(self.first+i,stop[i],tau[i],steps[i],r[i],z[i],vp[i])


def write_exterior(comm,parallel,run_id,norb,forward,backward):
  rank=comm.Get_rank()
  steps=np.empty((len(forward.paths),2),dtype=np.int64)
  steps[:,0]=[len(path) for path in forward.paths]
  steps[:,1]=[len(path) for path in backward.paths]
  offset=comm.exscan(int(steps.sum())) or 0
  total=comm.allreduce(int(steps.sum()))
  starts=offset+np.cumsum(steps.ravel()).reshape(steps.shape)-steps
  points=np.concatenate([path for pair in zip(forward.paths,backward.paths) for path in pair]) if len(steps) else np.empty((0,3))
  forward.paths.clear()
  backward.paths.clear()
  data=dict(start=starts,steps=steps,stop=np.column_stack((forward.stop,backward.stop)),
            tau=np.column_stack((forward.tau,backward.tau)),trajectory=points)
  if parallel or rank==0:
    output=open_bp('orbit_exterior.bp','w',comm if parallel else None)
    output.write_attribute('orbit_id',run_id)
  for name,values in data.items():
    if name=='trajectory':
      first,size=offset,total
    else:
      first,size=forward.first,norb
    if not parallel:
      # Use MPI buffers so large trajectory arrays need no pickle copies.
      counts=comm.gather(values.size,root=0)
      gathered=np.empty((size,values.shape[1]),dtype=values.dtype) if rank==0 else None
      comm.Gatherv(values,(gathered,counts),root=0)
      if rank!=0: continue
      values=gathered
      first=0
    if len(values):
      output.write(name,values,[size,values.shape[1]],[first,0],values.shape)
  if parallel or rank==0: output.close()
