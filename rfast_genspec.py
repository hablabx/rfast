# import os and manage threading
import os
os.environ["OMP_NUM_THREADS"] = "1" # limits calculations to single thread/processor

# other import statements
import time
import shutil
import sys
import numpy             as np
import matplotlib.pyplot as plt
from astropy.table       import Table, Column, MaskedColumn
from astropy.io          import ascii
from scipy.interpolate   import interp1d
from rfast_routines      import gen_spec_grid
from rfast_routines      import init
from rfast_routines      import init_rt
from rfast_routines      import inputs
from rfast_atm_routines  import set_gas_info
from rfast_opac_routines import opacities_info
from rfast_user_models   import init_cloud_optprops
from rfast_user_models   import Fx

# get input script filename
if len(sys.argv) >= 2:
  filename_scr = sys.argv[1] # if script name provided at command line
else:
  filename_scr = input("rfast inputs script filename: ") # otherwise ask for filename

# obtain input parameters from script
fnr,fnn,fns,dirout,datdir,opcs,Nlev,pmin,pmax,bg,\
species_r,f0,rdgas,fnatm,skpatm,colr,colpr,psclr,mmr,\
tpars,rdtmp,fntmp,skptmp,colt,colpt,psclt,\
species_l,species_c,\
lams,laml,res,regrid,smpl,\
Rp,Mp,gp,a,Apars,em,\
cld,Ncld,opars,cpars,fpars,lamc0,\
ray,ref,sct,fixp,pf,fixt,tf,p10,fp10,\
src,\
alpha,ntg,mus,muo,dphi,\
Ts,Rs,\
ntype,snr0,lam0,npars,rnd,\
rcmp,cvmr,fmin,\
nwalkers,nstep,nburn,thin,restart,progress,chkpnt,ncheck,nsamps,\
randlr,fRlr = inputs(filename_scr)

# set info for all radiatively active gases, including background gas
Ngas,gasid,mmw0,ray0,nu0,mb,rayb = set_gas_info(bg)

# generate wavelength grids
Nres           = 3 # no. of res elements to extend beyond grid edges to avoid edge sensitivity (2--4)
lam,dlam       = gen_spec_grid(lams,laml,res,Nres=0)
lam_hr,dlam_hr = gen_spec_grid(lams,laml,res*smpl,Nres=np.rint(Nres*smpl))

# initialize disk integration, direct beam quantities
threeD,interp_beta = init_rt(src,ntg,datdir)
rtpars = threeD,interp_beta,mus,muo,dphi

# inform user of key opacities information
opacities_info(datdir,opcs)

# initialize opacities and convolution kernels
sigma_interp,cia_interp,ncia,ciaid,kern = init(lam,dlam,lam_hr,dlam_hr,species_l,species_c,datdir,opcs,pf,tf)

# initialize cloud optical properties
optin = init_cloud_optprops(cld,Ncld,datdir,lam_hr)

# timing
tstart = time.time()

# parameters for calling forward model
x = f0,pmax,Rp,Mp,gp,Apars,tpars,opars,cpars,fpars,a,alpha,mb,rayb
y = lam_hr,pmin,Ngas,mmw0,nu0,em,Ts,Rs,ray0,gasid,ncia,ciaid,species_l,species_c,\
    Rp,sigma_interp,cia_interp,kern,optin,ray,ref,cld,Ncld,lamc0,sct,fixp,pf,fixt,tf,mmr,\
    p10,fp10,src,rtpars,fntmp,skptmp,colt,colpt,psclt,species_r,fnatm,skpatm,\
    colr,colpr,psclr,Nlev

# call forward model
F1,F2 = Fx(x,y,rdtmp=rdtmp,rdgas=rdgas,atm_mod=False)

# timing
print('Total setup and forward model timing (ms), spectral points: ',(time.time()-tstart)*1e3,lam_hr.shape[0])

# write data file
if (src == 'diff' or src == 'cmbn' or src == 'drct'):
  names = ['wavelength (um)','d wavelength (um)','albedo','flux ratio']
if (src == 'thrm'):
  names = ['wavelength (um)','d wavelength (um)','Tb (K)','flux (W/m**2/um)']
if (src == 'scnd'):
  names = ['wavelength (um)','d wavelength (um)','Tb (K)','flux ratio']
if (src == 'trns'):
  names = ['wavelength (um)','d wavelength (um)','zeff (m)','transit depth']
if (src == 'phas'):
  names = ['wavelength (um)','d wavelength (um)','reflect','flux ratio']
data_out = Table([lam,dlam,F1,F2], names=names)
ascii.write(data_out,dirout+fns+'.raw',format='fixed_width',overwrite=True)

# document parameters to file
shutil.copy(filename_scr,dirout+fns+'.log')
if not os.path.isfile(dirout+filename_scr):
  shutil.copy(filename_scr,dirout+filename_scr)

# useful to indicate radius at p10
if (src == 'trns'):
  Re = 6.378e6 # Earth radius (m)
  r  = Rp + z/Re
  r_interp = interp1d(np.log(p),r,fill_value="extrapolate")
  print("Radius at p10 (Re): ",r_interp(np.log(p10)))

# plot raw spectrum
if (src == 'diff' or src == 'scnd' or src == 'cmbn' or src == 'phas' or src == 'drct'):
  ylab = 'Planet-to-Star Flux Ratio'
if (src == 'thrm'):
  ylab = r'Specific flux (W/m$^2$/${\rm \mu}$m)'
if (src == 'trns'):
  ylab = r'Transit depth'
plt.plot(lam, F2, drawstyle='steps-mid')
plt.ylabel(ylab)
plt.xlabel(r'Wavelength (' + u'\u03bc' + 'm)')
plt.savefig(dirout+fns+'.png',format='png',bbox_inches='tight')
plt.close()