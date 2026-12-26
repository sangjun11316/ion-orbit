# Example configuration. Copy this file into your case directory and pass its path to main.py.
#write to bp file using adios2
bp_write=True
#identify loss orbits
determine_loss=True
# Save sampled exterior paths in orbit_exterior.bp for confined and lost orbits.
# Confined orbits run from surface exit to reentry. Lost orbits also have a backward branch.
save_exterior=False
#gyroaverage the electric field
gyro_E=True
ngyro=8
#All paramers are in mks unit except Ti
qi=None # defaults to main ion charge from xgc.units.bp
mi=None # defaults to main ion mass from xgc.units.bp
Ti=270#ion temperature in eV
#f0_vp/smu_max could be the same as in the XGC input, but that's not required
f0_vp_max=5. #maximum v_\para normalized by vt
f0_smu_max=5. #maximum v_\perp normliaed by vt
pot0fac=1. #factor that reduces 00 E field
dpotfac=1. #factor that reduces turb E field
dpot_fourier_maxm=10 #maximum poloidal Fourier mode number for dpot
if (pot0fac==0.)and(dpotfac==0.): gyro_E=False
#input directory containing adios bp files
xgc='xgc1'#'xgc1' or 'xgca'
input_dir='input_dir'
adios_version=2
pot_file=None # exact path, relative to input_dir or absolute. Default step is 3000.
pot_steps=None # e.g. range(100,6100,100) to time-average native output
#number of uniform grid points in r and z
Nr=1000
Nz=1000
#method to interpolate from XGC mesh to rectangular mesh
#options: 'linear', 'nearest', 'cubic'
interp_method='cubic'
#number of elements in mu, Pphi, H, and t
partition_opt=True # reuse input_dir/time.txt if available
gpu_mode='auto' # auto, cpu, or gpu
nmu=60
nPphi=60
nH=120
nt=200
max_step=1E4 #max number of time steps for orbit integration
dt_xgc=None # defaults to physical time step from xgc.units.bp
nsteps=20 #the orbit-integration timestep is dt_orb=dt_xgc/nsteps
#parameters for finding the surface
surf_psin=0.982 #normalized psi, psin=1 for the LCFS
surf_psitol=1E-5
surf_rztol=1E-4
#tolerance parameters for determing whether the orbit has crossed the LCFS
cross_psitol=0.0025 #percentage
cross_rztol=0.005 #meter
cross_disttol=0.005 #percentage
#for debug
debug=False
debug_dir='debug_dir'

def configure(argv=None):
  import argparse
  global xgc,input_dir,pot_file,pot_steps,gpu_mode,surf_psin,Ti,save_exterior
  parser=argparse.ArgumentParser(description='Integrate ion orbits from XGC output')
  parser.add_argument('--xgc',choices=('xgc1','xgca'),default=xgc)
  parser.add_argument('--input-dir',default=input_dir)
  parser.add_argument('--surf-psin',type=float,default=surf_psin,help='Target normalized poloidal flux (0 < psi_N <= 1)')
  parser.add_argument('--Ti',type=float,default=Ti,help='Ion temperature scale for the velocity grid in eV')
  selection=parser.add_mutually_exclusive_group()
  selection.add_argument('--pot-file',help='Exact single-step BP path, relative to input-dir or absolute')
  selection.add_argument('--pot-step',type=int,action='append',default=None,
                      help='Global step; repeat this option to time-average')
  parser.add_argument('--gpu-mode',choices=('auto','cpu','gpu'),default=gpu_mode)
  parser.add_argument('--save-exterior',action='store_true',default=save_exterior)
  args=parser.parse_args(argv)
  save_exterior=args.save_exterior
  if not 0 < args.surf_psin <= 1:
    parser.error('--surf-psin must satisfy 0 < psi_N <= 1')
  if not 0 < args.Ti < float('inf'):
    parser.error('--Ti must be a positive finite temperature in eV')
  xgc,input_dir,gpu_mode=args.xgc,args.input_dir,args.gpu_mode
  surf_psin,Ti=args.surf_psin,args.Ti
  if args.pot_file is not None or args.pot_step is not None:
    pot_file,pot_steps=args.pot_file,args.pot_step
  elif pot_file is not None and pot_steps is not None:
    parser.error('Configure only one of pot_file and pot_steps')
  if pot_file is None and pot_steps is None:
    pot_steps=[3000]

def initialize(comm):
  from runtime import on_rank_zero,require_files,read_units
  from pathlib import Path
  global mi,qi,dt_xgc,partition_opt
  def preflight():
    names=['xgc.mesh.bp','xgc.equil.bp','xgc.bfield.bp','xgc.units.bp']
    if pot0fac!=0 or dpotfac!=0:
      names.append('xgc.grad_rz.bp')
    require_files(input_dir,names)
    return read_units(input_dir,mi,qi,dt_xgc), (Path(input_dir)/'time.txt').is_file()
  (mi,qi,dt_xgc),have_partition=on_rank_zero(comm,preflight)
  if partition_opt and not have_partition:
    if comm.Get_rank()==0: print('No prior time.txt; using equal orbit partitions.',flush=True)
    partition_opt=False
  if comm.Get_rank()==0:
    print(f'Main ion mass={mi:g} kg, charge={qi:g} C, dt={dt_xgc:g} s',flush=True)

def write_parameters(output,potential_sources):
  import numpy as np
  output.write_attribute('determine_loss',np.array(1*determine_loss))
  output.write_attribute('gyro_E',np.array(1*gyro_E))
  output.write_attribute('ngyro',np.array(ngyro))
  output.write_attribute('qi',np.array(qi))
  output.write_attribute('mi',np.array(mi))
  output.write_attribute('Ti',np.array(Ti))
  output.write_attribute('f0_vp_max',np.array(f0_vp_max))
  output.write_attribute('f0_smu_max',np.array(f0_smu_max))
  output.write_attribute('pot0fac',np.array(pot0fac))
  output.write_attribute('dpotfac',np.array(dpotfac))
  output.write_attribute('dpot_fourier_maxm',np.array(dpot_fourier_maxm))
  output.write_attribute('input_dir',input_dir)
  if potential_sources:
    import json
    paths,steps=zip(*potential_sources)
    if len(set(paths))==1:
      output.write_attribute('pot_file',paths[0])
    else:
      output.write_attribute('pot_files',json.dumps(paths))
    if None not in steps:
      output.write_attribute('pot_steps',np.asarray(steps,dtype=np.int64))
  output.write_attribute('Nr',np.array(Nr))
  output.write_attribute('Nz',np.array(Nz))
  output.write_attribute('interp_method',interp_method)
  output.write_attribute('nmu',np.array(nmu))
  output.write_attribute('nPphi',np.array(nPphi))
  output.write_attribute('nH',np.array(nH))
  output.write_attribute('nt',np.array(nt))
  output.write_attribute('max_step',np.array(max_step))
  output.write_attribute('dt_xgc',np.array(dt_xgc))
  output.write_attribute('nsteps',np.array(nsteps))
  output.write_attribute('surf_psin',np.array(surf_psin))
  output.write_attribute('surf_rztol',np.array(surf_rztol))
  output.write_attribute('surf_psitol',np.array(surf_psitol))
  output.write_attribute('cross_psitol',np.array(cross_psitol))
  output.write_attribute('cross_rztol',np.array(cross_rztol))
  output.write_attribute('cross_disttol',np.array(cross_disttol))
