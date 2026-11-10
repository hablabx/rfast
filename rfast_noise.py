# import statements
import time
import shutil
import sys
import numpy             as np
import matplotlib.pyplot as plt
from astropy.table       import Table, Column, MaskedColumn
from astropy.io          import ascii
from rfast_routines      import noise
from rfast_routines      import inputs
from rfast_user_models   import noise_user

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

# input data filename
fn_dat = fns + '.raw'

# read input data
data        = ascii.read(dirout+fn_dat,data_start=1,delimiter='|')
lam         = data['col2'][:]
dlam        = data['col3'][:]
F1          = data['col4'][:]
F2          = data['col5'][:]

# user-defined instrument noise model
if( ntype == 'user' ):
  snr = noise_user(lam,dlam,lams,laml,res,Rp,a,Rs,Ts,F1,snr0,lam0,npars)
  err = F2/snr
else: # internal, simple noise models
  if( len(snr0) == 1 ): # snr0 constant w/wavelength case
    if (ntype != 'cppm'):
      err = noise(lam0,snr0,lam,dlam,F2,Ts,ntype)
    else:
      err    = np.zeros(F2.shape[0])
      err[:] = 1/snr0
  else: # otherwise snr0 is bandpass dependent
    err = np.zeros(len(lam))
    for i in range(0,len(snr0)):
      ilam = np.where(np.logical_and(lam >= lams[i], lam <= laml[i]))
      if (len(lam0) == 1): # lam0 may be bandpass dependent
        lam0i = lam0
      else:
        lam0i = lam0[i]
      if (ntype != 'cppm'):
        erri      = noise(lam0i,snr0[i],lam,dlam,F2,Ts,ntype)
        err[ilam] = erri[ilam]
      else:
        err[ilam] = 1/snr0[i]

# generate faux spectrum, with random noise if requested
data = np.copy(F2)
if rnd:
  data = np.random.normal(loc=F2,scale=err)
  data[ data < 0 ] = 0.

# write data file
if (src == 'diff' or src == 'cmbn' or src == 'drct'):
  names = ['wavelength (um)','d wavelength (um)','albedo','flux ratio','data','uncertainty']
if (src == 'thrm'):
  names = ['wavelength (um)','d wavelength (um)','Tb (K)','flux (W/m**2/um)','data','uncertainty']
if (src == 'scnd'):
  names = ['wavelength (um)','d wavelength (um)','Tb (K)','flux ratio','data','uncertainty']
if (src == 'trns'):
  names = ['wavelength (um)','d wavelength (um)','zeff (m)','transit depth','data','uncertainty']
if (src == 'phas'):
  names = ['wavelength (um)','d wavelength (um)','reflect','flux ratio','data','uncertainty']
data_out = Table([lam,dlam,F1,F2,data,err], names=names)
ascii.write(data_out,dirout+fnn+'.dat',format='fixed_width',overwrite=True)

# document parameters to file
shutil.copy(filename_scr,dirout+fnn+'.log')

# plot faux data
if (src == 'diff' or src == 'scnd' or src == 'cmbn' or src == 'phas' or src == 'drct'):
  ylab = 'Planet-to-Star Flux Ratio'
if (src == 'thrm'):
  ylab = r'Specific flux (W/m$^2$/${\rm \mu}$m)'
if (src == 'trns'):
  ylab = r'Transit depth'
plt.errorbar(lam, data, yerr=err, fmt=".k")
plt.plot(lam, data, drawstyle='steps-mid')
plt.ylabel(ylab)
plt.xlabel(r'Wavelength (' + u'\u03bc' + 'm)')
plt.savefig(dirout+fnn+'.png',format='png',bbox_inches='tight')
plt.close()

# plot snr versus wavelength
plt.plot(lam, data/err, drawstyle='steps-mid')
plt.ylabel(r'Signal-to-noise ratio')
plt.xlabel(r'Wavelength (' + u'\u03bc' + 'm)')
plt.savefig(dirout+fnn+'_snr.png',format='png',bbox_inches='tight')
plt.close()