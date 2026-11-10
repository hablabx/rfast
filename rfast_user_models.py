import math
import shutil
import os
import sys
import numpy            as     np
from scipy              import interpolate
from astropy.io         import ascii
from rfast_routines     import readdat
from rfast_routines     import sunglint
from rfast_routines     import planck
from rfast_routines     import gen_spec
from rfast_routines     import kernel_convol
from rfast_atm_routines import setup_atm
from scipy.interpolate  import RegularGridInterpolator
#
# user-defined thermal structure model
#
# user note: must output temperature profile with Nlev elements (t) and a 
#            lower-boundary temperature (t0)
#
# inputs:
#
#       tpars   - parameters for thermal structure model, must agree w/rfast_inputs.scr
#           p   - pressure profile (Pa) [Nlev]
#        Ngas   - number of potential radiatively active gases, from set_gas_info
#       gasid   - gas names, from set_gas_info
#           f   - gas mixing ratio profiles [Ngas x Nlev]
#          fb   - background gas mixing ratio profile [Nlev]
#         mmr   - if true, mixing ratios are by mass. by volume, otherwise.
#           m   - atmospheric mean molecular weight profile (kg molecule**-1) [Nlev]
#          mb   - background gas molar weight (g mole**-1)
#
def atm_temp(tpars,p,Ngas,gasid,f,fb,mmr,m,mb):

  ########################
  ### user edits below ###

  # unpack user-defined temperature parameters; must agree with rfast_inputs
  tiso = tpars

  # number of atmospheric levels
  Nlev = p.shape[0]

  # set thermal structure profile; currently isothermal model
  t     = np.zeros(Nlev)
  t[:]  = tiso
  t0    = tiso

  ### user edits above ###
  ########################

  return t,t0
#
# user-defined surface albedo model
#
# user note: must output vector with length Nlam of lower-boundary albedos
#
# inputs:
#
#       Apars   - parameters for surface albedo model, must agree w/rfast_inputs.scr
#         lam   - wavelength array (um)
#         mus   - solar zenith angle cosine (optional)
#         muo   - observer zenith angle cosine (optional)
#        dphi   - solar-observer azimuth angle difference (optional; radians)
#
# notes:
#        dphi = 180 deg -> forward scattering direction
#
def surfalb(Apars,lam):

  ########################
  ### user edits below ###

  # unpack user-defined albedo parameters; must agree with rfast_inputs
  A0 = Apars
  #A0,wspd,azw = Apars # example w/cox & munk

  # number of wavelength points
  Nlam  = lam.shape[0]

  # set surface flux albedo spectrum; currently grey
  As    = np.zeros(Nlam)
  As[:] = A0

  # define a bdrf -- only used w/phas or drct options
  # to have pure lambert option, simply return 0
  def brdf(mus,muo,dphi):
    #nr    = 1.33
    #ni    = 1.05e-7
    #ts = 180*np.arccos(max(mus,0.08))/np.pi
    #tv = 180*np.arccos(muo)/np.pi
    #fi = 180*dphi/np.pi
    #brdf0 = sunglint(wspd,nr,ni,azw,ts,tv,fi)
    brdf0 = 0
    return brdf0

  ### user edits above ###
  ########################

  return As,brdf
#
#
# user-defined cloud optical properties model
#
# user note: must output vectors with length Nlam. output must include gc=g1,g2,g3 as the 
#            first three moments of the phase function, wc as the single scattering albedo, 
#            and Qc as the extinction efficiency. scattering moments 2+ are only used in 
#            the phase angle-dependent reflected-light forward model.
#
# inputs:
#
#     cpars   -  parameters for cloud optical properties model, must agree w/rfast_inputs.scr
#       cld   -  boolean indicating if clouds are included; false -> zeroes out outputs
#      Ncld   -  number of cloud/aerosol types
#     optin   -  input optical properties, from init_optprops
#       lam   -  wavelength array for output properties (um)
#
# outputs:
#
#     gc      -   cloud asymmetry parameter (Ncld x len(lam))
#     wc      -   cloud single scattering albedo (Ncld x len(lam))
#     Qc      -   cloud extinction efficiency (Ncld x len(lam))
#
def cloud_optprops(opars,cld,Ncld,optin,lam):

  # zero-out outputs
  gc   = np.zeros([Ncld,len(lam)])
  wc   = np.zeros([Ncld,len(lam)])
  Qc   = np.zeros([Ncld,len(lam)])

  # if doing clouds
  if cld:

    ########################
    ### user edits below ###

    # example 50/50 blend of Earth-like water liquid and ice clouds
    g1,w,Q = optin

    # example grey cloud setup
    # unpack user-defined cloud optical propert parameters
    #w,g1 = opars # must agree with rfast_inputs

    # set optical properties for each cloud type
    for ic in range(Ncld):

      gc[ic,:] = g1[ic,:]
      wc[ic,:] = w[ic,:]
      Qc[ic,:] = Q[ic,:]

      # example grey cloud setup
      #gc[ic,:] = g1
      #wc[ic,:] = w
      #Qc[ic,:] = 1

    ### user edits above ###
    ########################

  return gc,wc,Qc
#
#
# user-defined tool for reading in cloud optical properties and interpolating onto
# hi-res rfast spectral grid.
#
# user note: this routine currently reads in nominal liquid and ice water cloud optical 
#            properties and produces a 50/50 blend. users can adapt the materials below 
#            for reading in other optical properties.
#
# inputs:
#
#       cld   -  boolean indicating if clouds are included; false -> zeroes out outputs
#      Ncld   -  number of cloud/aerosol types
#     opdir   -  directory where hi-res opacities are located (string)
#       lam   -  wavelength array for output properties (um)
#
# outputs:
#
#     gc      -   cloud asymmetry parameter (Ncld x len(lam))
#     wc      -   cloud single scattering albedo (Ncld x len(lam))
#     Qc      -   cloud extinction efficiency (Ncld x len(lam))
#
def init_cloud_optprops(cld,Ncld,opdir,lam):

  # zero-out outputs
  gc   = np.zeros([Ncld,len(lam)])
  wc   = np.zeros([Ncld,len(lam)])
  Qc   = np.zeros([Ncld,len(lam)])

  # if doing clouds
  if cld:

    # example 50/50 blend of Earth-like water liquid and ice clouds

    # liquid
    data     = readdat(opdir+'aer/'+'strato_cum.mie',19)
    lam_in   = data[:,0]
    w_in     = data[:,9]
    g_in     = data[:,10]
    q_in     = data[:,6]
    w_interp = interpolate.interp1d(lam_in,w_in,assume_sorted=True,fill_value="extrapolate")
    g_interp = interpolate.interp1d(lam_in,g_in,assume_sorted=True,fill_value="extrapolate")
    q_interp = interpolate.interp1d(lam_in,q_in,assume_sorted=True,fill_value="extrapolate")
    wcl      = w_interp(lam)
    gcl      = g_interp(lam)
    qcl      = q_interp(lam)
    # ice
    data     = readdat(opdir+'aer/'+'baum_cirrus_de100.mie',1)
    lam_in   = data[:,0]
    w_in     = data[:,1]
    g_in     = data[:,2]
    q_in     = data[:,3]
    w_interp = interpolate.interp1d(lam_in,w_in,assume_sorted=True,fill_value="extrapolate")
    g_interp = interpolate.interp1d(lam_in,g_in,assume_sorted=True,fill_value="extrapolate")
    q_interp = interpolate.interp1d(lam_in,q_in,assume_sorted=True,fill_value="extrapolate")
    wci      = w_interp(lam)
    gci      = g_interp(lam)
    qci      = q_interp(lam)
    # 50/50 mixture
    f       = 0.5
    gc[0,:] = f*gcl + (1-f)*gci
    wc[0,:] = f*wcl + (1-f)*wci
    Qc[0,:] = f*qcl + (1-f)*qci
    
  # for use in cloud optical properties routine (above)
  optin = gc,wc,Qc

  return optin
#
# user-defined cloud vertical structure model
#
# user note: must output cloud vertical differential extinction optical depths array 
#            of size Nlay (dtauc0). as this routine might alter the pressure grid to 
#            align with the cloud structure, it also returns the atmospheric structure 
#            interpolated onto this new pressure grid,
#
# inputs:
#
#         src   - model type (e.g., thermal, transit, diffuse reflectance)
#       cpars   - parameters for cloud/haze/aerosol structure model, must agree w/rfast_inputs.scr
#         cld   - boolean indicating if clouds are included; false -> zeroes out outputs
#        Ncld   - number of cloud/aerosol types
#          ic   - current cloud/aerosol number
#           p   - pressure profile (Pa) [Nlev]
#           t   - temperature profile (K) [Nlev]
#           z   - altitude profile (m) [Nlev]
#        grav   - acceleration due to gravity profile (m s**-2) [Nlev]
#           f   - gas mixing ratio profiles [Ngas x Nlev]
#          fb   - background gas mixing ratio profile [Nlev]
#           m   - atmospheric mean molecular weight profile (kg molecule**-1) [Nlev]
# outputs:
#
#      dtauc0   - profile of layer aerosol differential extinction optical depths [Nlay]
#         atm   - p,t,z,grav,f,fb,m interpolated onto new pressure grid, if grid changes
#
def cloud_struct(src,cpars,cld,Ncld,ic,p,t,z,grav,f,fb,m):

  # number of atmospheric levels, layers
  Nlev = p.shape[0]
  Nlay = Nlev-1

  # cloud layer differential optical depths
  dtauc0 = np.zeros(Nlay)

  # store input pressure to later check for changes
  pi = np.copy(p)

  # if doing a cloudy calc
  if cld:

    ########################
    ### user edits below ###

    # unpack user-defined cloud vertical structure parameters
    pt,dpc,tauc0 = cpars

    # example setup for two-cloud model
    #pt1,dpc1,tauc01,pt2,dpc2,tauc02 = cpars
    #if (ic == 0): pt,dpc,tauc0 = pt1,dpc1,tauc01
    #if (ic == 1): pt,dpc,tauc0 = pt2,dpc2,tauc02

    # force layers nearest to top/bottom of cloud to coincide with cloud
    it    = np.where(abs(p-pt) == min(abs(p-pt)))[0]
    if (it == Nlay):
      it = Nlay-1
    p[it] = pt
    pb    = pt + dpc
    ib    = np.where(abs(p-pb) == min(abs(p-pb)))[0]
    if (it == ib):
      ib  = it + 1
    p[ib] = pb
    dp    = p[1:] - p[:-1] # pressure difference across each layer

    # pressures encompassing cloud
    ip = np.argwhere( (p < pt+dpc) & (p >= pt) )

    # logic for cloud uniformly distributed in pressure
    dtauc0[ip[np.where(ip < Nlay)]] = dp[ip[np.where(ip < Nlay)]]/dpc*tauc0
        
    ### user edits above ###
    ########################

  # check if pressure grid changed, and interpolate structure onto new grid if so
  if( not (pi==p).all()):
    t_interp   = interpolate.interp1d(pi,t,assume_sorted=True,fill_value="extrapolate")
    t          = t_interp(p)
    f_interp   = interpolate.interp1d(pi,f,axis=1,fill_value="extrapolate")
    f          = f_interp(p)
    ft = np.sum(f,axis=0)
    fb         = 1 - ft
    fb[fb < 0] = 0
    m_interp   = interpolate.interp1d(pi,m,assume_sorted=True,fill_value="extrapolate")
    m          = m_interp(p)
    z_interp   = interpolate.interp1d(np.log10(pi),z,assume_sorted=True,fill_value="extrapolate")
    z          = z_interp(np.log10(p))
    g_interp   = interpolate.interp1d(np.log10(pi),grav,assume_sorted=True,fill_value="extrapolate")
    grav       = g_interp(np.log10(p))

  # return atmospheric structure, in case updated
  atm = p,t,z,grav,f,fb,m

  return dtauc0,atm
#
# user-defined forward model for emcee/analysis purposes
#
# user note: outputs spectrum on input wavelength grid
#
# inputs:
#
#         (see gen_spec)
#
# outputs:
#
#       F_out   - reflectance, emission, or transit spectrum [Nlam]
#         atm   - p,t,z,grav,f,fb,m (atmospheric model); if atm_mod=True
#
def Fx(x,y,rdtmp=False,rdgas=False,hires=False,atm_mod=False):

  # unpack inputs
  f0,pmax,Rp,Mp,gp,Apars,tpars,opars,cpars,fpars,a,alpha,mb,rayb = x
  lam,pmin,Ngas,mmw0,nu0,em,Ts,Rs,ray0,gasid,ncia,ciaid,species_l,species_c,\
  Rpi,sigma_interp,cia_interp,kern,optin,ray,ref,cld,Ncld,lamc0,sct,fixp,pf,fixt,tf,mmr,\
  p10,fp10,src,rtpars,fntmp,skptmp,colt,colpt,psclt,species_r,fnatm,skpatm,\
  colr,colpr,psclr,Nlev = y

  ########################
  ### user edits below ###

  # unpack user-defined fractional coverage parameters
  fc = fpars

  # define weights vector, where:
  #  wt[0] -> clearsky weight
  #  wt[1] -> first aerosol weight (same order as optprops & struct)
  #  ...
  wt = np.float32([1-fc,fc])

  ### user edits above ###
  ########################

  # initialize atmospheric model
  p,t,t0,z,grav,f,fb,m,nu = setup_atm(Nlev,Ngas,gasid,mmw0,pmin,pmax,
                                      tpars,rdtmp,fntmp,skptmp,colt,colpt,psclt,
                                      species_r,f0,rdgas,fnatm,skpatm,colr,colpr,psclr,
                                      mmr,mb,Mp,Rp,p10,fp10,src,ref,nu0,gp=gp)

  # call thermal structure model, if not read-in
  if not rdtmp:
    t,t0  = atm_temp(tpars,p,Ngas,gasid,f,fb,mmr,m,mb)

  # initial atmospheric model
  atm0 = p,t,z,grav,f,fb,m

  # surface albedo model
  As,brdf = surfalb(Apars,lam)

  # initialize hi-res outputs
  F1_hr = np.zeros(lam.shape[0])
  F2_hr = np.zeros(lam.shape[0])

  # clearsky model
  if (not cld or wt[0] > 1e-6):

    # cloud optical properties: asymmetry parameter, single scattering albedo, extinction efficiency
    gc,wc,Qc = cloud_optprops(opars,False,Ncld,optin,lam)

    # cloud vertical structure model
    dtauc0,atm = cloud_struct(src,cpars,False,Ncld,0,p,t,z,grav,f,fb,m)

    # call forward model
    F1,F2 = gen_spec(Nlev,Rp,a,As,brdf,em,p,t,t0,m,z,grav,Ts,Rs,
                     ray,ray0,rayb,f,fb,mb,mmw0,mmr,ref,nu,alpha,rtpars,
                     gasid,ncia,ciaid,species_l,species_c,
                     False,sct,gc,wc,Qc,dtauc0,lamc0,
                     src,sigma_interp,cia_interp,lam,pf=pf,tf=tf)

    # store results, weighted by coverage
    if (not cld):
      F1_hr = F1_hr + F1
      F2_hr = F2_hr + F2
    else:
      F1_hr = F1_hr + wt[0]*F1
      F2_hr = F2_hr + wt[0]*F2

  # cloudy model(s)
  if cld:

    # cloud optical properties: asymmetry parameter, single scattering albedo, extinction efficiency
    gc,wc,Qc = cloud_optprops(opars,True,Ncld,optin,lam)

    # loop over number of user-requested aerosols    
    for ic in range(Ncld):

      # only call rt if doing clouds and coverage is substantial
      if (wt[ic+1] > 1e-6):

        # set vertical structure to well-resolve this cloud
        p,t,z,grav,f,fb,m = atm0
        dtauc0,atm = cloud_struct(src,cpars,True,Ncld,ic,p,t,z,grav,f,fb,m)
        p,t,z,grav,f,fb,m = atm

        # call forward model
        F1,F2 = gen_spec(Nlev,Rp,a,As,brdf,em,p,t,t0,m,z,grav,Ts,Rs,
                         ray,ray0,rayb,f,fb,mb,mmw0,mmr,ref,nu,alpha,rtpars,
                         gasid,ncia,ciaid,species_l,species_c,
                         True,sct,gc[ic,:],wc[ic,:],Qc[ic,:],dtauc0,lamc0,
                         src,sigma_interp,cia_interp,lam,pf=pf,tf=tf)

        # store results, weighted by coverage
        F1_hr = F1_hr + wt[ic+1]*F1
        F2_hr = F2_hr + wt[ic+1]*F2

  # "distance" scaling for thermal emission case
  if (src == 'thrm'):
    F2_hr = F2_hr*(Rp/Rpi)**2

  # degrade hi-res spectra
  F1 = kernel_convol(kern,F1_hr)
  F2 = kernel_convol(kern,F2_hr)

  # if requested, also return atmospheric model
  if atm_mod: return F1,F2,atm0

  # if requested, also return hi-res model and/or atmospheric model
  if (hires and atm_mod):
    pars = F1,F2,F2_hr,atm
  elif (hires and not atm_mod):
    pars = F1,F2,F2_hr
  elif (not hires and atm_mod):
    pars = F1,F2,atm
  else:
    pars = F1,F2

  return pars
#
# user-defined instrument noise model
#
# user note: outputs snr on user-provided wavelength grid
#
# inputs:
#
#         lam   - wavelength (um) [Nlam]
#        dlam   - spectral element width (um) [Nlam]
#        lams   - short wavelength cutoffs for spectral grid(s) (um; see rfast_inputs)
#        laml   - long wavelength cutoffs for spectral grid(s) (um; see rfast_inputs)
#         res   - spectral grid resolving power(s) (see rfast_inputs)
#          Rp   - planetary radius (Earth radii)
#           a   - star-planet separation (au)
#          Rs   - host stellar radius (Solar radii)
#          Ts   - host stellar effective temperature (K)
#          F1   - planetary spectral quantity (i.e., "signal")
#        snr0   - spectral snr at lam0; can have len(res) number of elements
#        lam0   - wavelength where snr0 is given; can have len(res) number of elements (um)
#       npars   - arbitrary user-defined noise parameters (see rfast_inputs)
#
# outputs:
#
#         snr   - wavelength dependent signal to noise ratio [Nlam]
#
def noise_user(lam,dlam,lams,laml,res,Rp,a,Rs,Ts,F1,snr0,lam0,npars):

  ########################
  ### user edits below ###

  # unpack user-defined cloud vertical structure parameters
  d,Nez,diam,Tsys,emis = npars
  # in this example, parameters are:
  #   d  = distance to system (pc)
  #  Nez = number of exozodi
  # diam = telescope diameter
  # Tsys = effective optics/system temperature (K)
  # emis = effective optics/system emissivity

  # planetary reflectance
  AgPhi = np.copy(F1)
  
  # wavelengths for uv, opt, nir standardized snr0
  lamd0 = np.float32([0.4,0.50,1.1])

  # internal params
  X    = 1.5  # photometric aperture size
  fpa  = 0.87 # fraction of planet light that falls into photometric aperture
  q    = 0.8  # quantum efficiency
  Tput = 0.2  # throughput

  # constants (mks)
  hc   = 1.986446e-25 # h*c (kg*m**3/s**2)
  Rsun = 6.957e8  # solar radius (m)
  au   = 1.496e11 # au (m)
  Re   = 6.371e6  # earth radius (m)
  pc   = 3.086e16 # parsec (m)
  F0V  = 3.6e-8   # zero-mag V-band flux (W/m**2/um)
  FsolV= 1.86e+3  # Solar V-band flux at 1 AU
  MzV  = 23.0     # V-band zodiacal light surface brightness (mag/arcsec**2)
  MezV = 22.0     # V-band exozodiacal light surface brightness (mag/arcsec**2)
  Tsol = 5778.    # solar effective temperature (K)
  rad  = 206265.  # arcseconds per steradian

  # function for calculating planet, exozodi, zodi, and thermal count rates; see appendix of Robinson et al. (2016)
  def simple_noise(lam,res,AgPhi,Rp,a,Ts,Rs,d,Nez,diam,Tsys,emis,X):
    # planet count rate
    Fplan = np.pi*AgPhi*planck(lam,Ts)*(Rs*Rsun/a/au)**2*(Rp*Re/d/pc)**2    # planet flux at d (W m**-2 um**-1
    cp    = np.pi*q*fpa*Tput*((lam*1.e-6)**2/hc/res)*Fplan/1e-6*(diam/2)**2 # counts s**-1

    # zodiacal dust count rate
    Omega = np.pi*(X*lam*1.e-6/diam*180.*3600./np.pi)**2  # photometric aperture area (arcsec**2)
    Fsol  = np.pi*planck(lam,Tsol)*(1.*Rsun/1./au)**2     # solar flux at 1 au (W m**-2 um**-1)
    cz    = np.pi*q*Tput*Omega*((lam*1.e-6)**2/hc/res)*(diam/2)**2*(Fsol/FsolV)*F0V/1e-6*10**(-MzV/2.5) # counts s**-1

    # exozodiacal dust count rate
    Omega = np.pi*(X*lam*1.e-6/diam*180.*3600./np.pi)**2  # photometric aperture area (arcsec**2)
    Fstar = np.pi*planck(lam,Ts)*(Rs*Rsun/1./au)**2       # stellar flux at 1 au (W m**-2 um**-1)
    cez   = np.pi*q*Tput*Omega*((lam*1.e-6)**2/hc/res)*(diam/2)**2*(1/a)**2*Fstar/FsolV*Nez*F0V/1e-6*10**(-MezV/2.5) # counts s**-1

    # telescope thermal count rate
    Omega = np.pi*(X*lam*1.e-6/diam*180.*3600./np.pi)**2  # photometric aperture area (arcsec**2)
    cth = np.pi*q*Tput*emis*planck(lam,Tsys)/1e-6*(Omega/rad**2)*((lam*1.e-6)**2/hc/res)*(diam/2)**2

    # return count rates
    return cp,cz,cez,cth

  # function to combine count rates into signal to noise ratio
  def simple_snr(lam,res,AgPhi,Rp,a,Ts,Rs,d,Nez,diam,Tsys,emis,X,lamd0,snr0):

    # get count rates at lamd0
    A_interp = interpolate.interp1d(lam,AgPhi,assume_sorted=True,fill_value="extrapolate")
    AgPhi0   = A_interp(lamd0)
    cp0,cz0,cez0,cth0 = simple_noise(lamd0,res,AgPhi0,Rp,a,Ts,Rs,d,Nez,diam,Tsys,emis,X)
    sn0 = cp0/np.sqrt(cp0 + 2*(cz0+cez0+cth0))

    # get wavelength-dependent count rates
    cp,cz,cez,cth = simple_noise(lam,res,AgPhi,Rp,a,Ts,Rs,d,Nez,diam,Tsys,emis,X)
    sn = cp/np.sqrt(cp + 2*(cz+cez+cth))

    # wavelength-dependent snr
    return snr0*sn/sn0

  # signal to noise ratios in different wavelength regimes
  snr = np.zeros(len(lam))
  for il in range(len(lamd0)):
    il0 = np.where((lam >= lams[il]) & (lam < laml[il]))
    snr[il0] = simple_snr(lam[il0],lam[il0]/dlam[il0],AgPhi[il0],Rp,a,Ts,Rs,d,Nez,diam,Tsys,emis,X,lamd0[il],snr0)

  ### user edits above ###
  ########################

  return snr