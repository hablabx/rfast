# import statements
import sys
import os
import shutil
import numpy        as     np
from astropy.io     import ascii
from rfast_routines import inputs

# get input script filename
if len(sys.argv) >= 3:
  filename_scr = sys.argv[1] # if script name provided at command line
  filename_ret = sys.argv[2]
else:
  filename_scr   = input("rfast inputs script filename: ") # otherwise ask for filename
  filename_ret   = input("rfast retrieved parameters filename: ") # otherwise ask for filename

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

# indicate to user how chemical composition is parameterized
if (rcmp == 'vmr'):
  print("rfast note | retrieval uses volume mixing ratios")
if (rcmp == 'mmr'):
  print("rfast note | retrieval uses mass mixing ratios")
if (rcmp == 'ppr'):
  print("rfast note | retrieval uses partial pressures")
if (rcmp == 'clr'):
  print("rfast note | retrieval uses center-log volume mixing ratios with uniform distribution above: ",fmin)

# read non-additional prior lines in retrieved parameters file
npar = 0
with open(filename_ret,'r') as fp:
  # read all lines
  lines = fp.readlines()
  for row in lines:
    row = row.split("|")
    if (len(row) > 6):
      npar = npar + 1

# read input table
tab  = ascii.read(filename_ret,data_start=1,data_end=npar+1,delimiter='|')
par  = tab['col1']
lab  = tab['col2']
ret  = tab['col3']
log  = tab['col4']
shp  = tab['col5']
p1   = tab['col6']
p2   = tab['col7']

# number of read-in parameters
npar = par.shape[0]

# number of retrieved, logged, gas parameters, and user-defined model parameters
# check that retrieved gases are active; check for retrieved Mp and gp (a big no-no!)
nret  = 0
nlog  = 0
ngas  = 0
nlgas = 0
nfusr = 0
ntusr = 0
nAusr = 0
nousr = 0
ncusr = 0
mf    = False
gf    = False
pmx   = False
lpmx  = False
for i in range(npar):
  if (ret[i].lower() == 'y'): # check if parameter is retrieved
    nret = nret + 1
    if (par[i] == 'Mp'): # flag if planet mass is retrieved
      mf  = True
    if (par[i] == 'gp'): # flag if surface gravity is retrieved
      gf  = True
    if (par[i] == 'pmax'): # flag if surface pressure is retrieved
      pmx  = True
      npmx = nret - 1
    if (log[i].lower() == 'log'): # check if parameter is retrieved as log
      nlog = nlog + 1
      if (par[i] == 'pmax'):
        lpmx = True
    if (par[i][0] == 'x'): # check if parameter is a gas abundance
      ngas = ngas + 1
      if (log[i].lower() == 'log'): # check if gas abundance retrieval is log
        nlgas = nlgas + 1
      if (len(species_r) <= 1):
        if not (species_r[0] == par[i][1:].lower()):
          print("rfast warning | major | requested retrieved gas is not radiatively active; ",par[i][1:].lower())
          quit()
      else:
        if not any(species_r == par[i][1:].lower()):
          print("rfast warning | major | requested retrieved gas is not radiatively active; ",par[i][1:].lower())
          quit()
    if (par[i][0:2] == 'f:'): # count retrieved user-defined fractional coverage parameters
      nfusr = nfusr + 1
    if (par[i][0:2] == 't:'): # count retrieved user-defined thermal structure parameters
      ntusr = ntusr + 1
    if (par[i][0:2] == 'A:'): # count retrieved user-defined surface albedo parameters
      nAusr = nAusr + 1
    if (par[i][0:2] == 'o:'): # count retrieved user-defined cloud optical properties parameters
      nousr = nousr + 1
    if (par[i][0:2] == 'c:'): # count retrieved user-defined cloud structure parameters
      ncusr = ncusr + 1

# warning if no parameters are retrieved
if (nret == 0):
  print("rfast warning | major | zero requested retrieved parameters")
  quit()

# warning that you cannot retrieve on both Mp and gp
if (mf and gf):
  print("rfast warning | major | cannot retrieve on both Mp and gp")
  quit()

# warning if clr retrieval is requested but no gases are retrieved
if ( (rcmp == 'clr') and (ngas == 0) ):
  print("rfast warning | minor | center-log retrieval requested but no retrieved gases")

# warning that clr treatment assumes gases retrieved in log space
if ( (rcmp == 'clr') and (ngas != nlgas) ):
  print("rfast warning | minor | requested center-log retrieval transforms all gas constraints to log-space")

# warning if clr retrieval and number of included gases is smaller than retrieved gases
if ( (rcmp == 'clr') and (ngas < len(f0)) ):
  print("rfast warning | major | center-log retrieval functions only if len(f0) equals number of retrieved gases")
  quit()

# kinda weird to do ppr retrievals while also retrieving the surface pressure
if ( (rcmp == 'ppr') and pmx ):
  print("rfast warning | minor | recommended to not retrieve on both gas partial pressures and surface pressure")

# cannot do ppr retrievals while also retrieving the surface pressure
if ( (rcmp == 'ppr') and (ngas == 0) ):
  print("rfast warning | major | partial pressure retrieval but no retrieved gases")
  quit()

# note number of retrieved parameters for user-defined models
if (nfusr > 0):
  print("rfast note | retrieved parameters in user-defined fractional coverage model: ",nfusr)
if (ntusr > 0):
  print("rfast note | retrieved parameters in user-defined thermal structure model: ",ntusr)
if (nAusr > 0):
  print("rfast note | retrieved parameters in user-defined surface albedo model: ",nAusr)
if (nousr > 0):
  print("rfast note | retrieved parameters in user-defined cloud optical properties model: ",nousr)
if (ncusr > 0):
  print("rfast note | retrieved parameters in user-defined cloud structure model: ",ncusr)

# determine user-defined model parameters
targetuf1 = "# no parameters for fractional coverage model"
targetut1 = "# no parameters for thermal structure model"
targetuA1 = "# no parameters for surface albedo model"
targetuo1 = "# no parameters for cloud optical properties model"
targetuc1 = "# no parameters for cloud structure model"
targetuf2 = "# no parameters for fractional coverage model"
targetut2 = "# no parameters for thermal structure model"
targetuA2 = "# no parameters for surface albedo model"
targetuo2 = "# no parameters for cloud optical properties model"
targetuc2 = "# no parameters for cloud structure model"
with open(r'rfast_user_models.py', 'r') as fp:
  # read all lines
  lines = fp.readlines()
  for row in lines:
    rows = row.strip()
    if (len(rows) > 0):
      if (rows[0] != '#'):
        rowsr = rows.replace(" ","")
        if rowsr.find("=fpars") != -1:
          targetuf1 = rows.split("#")[0]
          targetuf2 = targetuf1.split("#")[0].split("=")[1].replace(" ","") + " = " + targetuf1.split("#")[0].split("=")[0].replace(" ","")
          Nfpars    = len(targetuf1.split("#")[0].split("=")[0].split(","))
          if (Nfpars == 1):
            targetuf1 = targetuf1 + "[0]"
          if (nfusr > Nfpars):
            print("rfast warning | major | retrieved parameters in user-defined fractional coverge model exceeds input")
            quit()
        if rowsr.find("=tpars") != -1:
          targetut1 = rows.split("#")[0]
          targetut2 = targetut1.split("#")[0].split("=")[1].replace(" ","") + " = " + targetut1.split("#")[0].split("=")[0].replace(" ","")
          Ntpars    = len(targetut1.split("#")[0].split("=")[0].split(","))
          if (Ntpars == 1):
            targetut1 = targetut1 + "[0]"
          if (ntusr > Ntpars):
            print("rfast warning | major | retrieved parameters in user-defined thermal structure model exceeds input")
            quit()
        if rowsr.find("=Apars") != -1:
          targetuA1 = rows
          targetuA2 = targetuA1.split("#")[0].split("=")[1].replace(" ","") + " = " + targetuA1.split("#")[0].split("=")[0].replace(" ","")
          NApars    = len(targetuA1.split("#")[0].split("=")[0].split(","))
          if (NApars == 1):
            targetuA1 = targetuA1 + "[0]"
          if (nAusr > NApars):
            print("rfast warning | major | retrieved parameters in user-defined surface albedo model exceeds input")
            quit()
        if rowsr.find("=opars") != -1:
          targetuo1 = rows
          targetuo2 = targetuo1.split("#")[0].split("=")[1].replace(" ","") + " = " + targetuo1.split("#")[0].split("=")[0].replace(" ","")
          Nopars    = len(targetuo1.split("#")[0].split("=")[0].split(","))
          if (Nopars == 1):
            targetuo1 = targetuo1 + "[0]"
          if (nousr > Nopars):
            print("rfast warning | major | retrieved parameters in user-defined cloud optical properties model exceeds input")
            quit()
        if rowsr.find("=cpars") != -1:
          targetuc1 = rows
          targetuc2 = targetuc1.split("#")[0].split("=")[1].replace(" ","") + " = " + targetuc1.split("#")[0].split("=")[0].replace(" ","")
          Ncpars    = len(targetuc1.split("#")[0].split("=")[0].split(","))
          if (Ncpars == 1):
            targetuc1 = targetuc1 + "[0]"
          if (ncusr > Ncpars):
            print("rfast warning | major | retrieved parameters in user-defined cloud structure model exceeds input")
            quit()

# get additional priors specified in retrieved parameters file
with open(filename_ret,'r') as fp:
  # read all lines
  lines = fp.readlines()
  for row in lines:
    if row.find("other non-cloud priors") != -1:
      otherp = row.split(":")
      if (len(otherp) > 1):
        np  = 0
        for i in range(1,len(otherp)):
          if(len(otherp[i].strip()) >= 1 ): np += 1
        var = ""
        for i in range(1,len(otherp)):
          var = var + otherp[i].strip()
          if (i < np):
            var = var + " and "
        otherp = var
      else:
        otherp = ""
    if row.find("other cloud priors") != -1:
      otherpc = row.split(":")
      if (len(otherpc) > 1):
        npc  = 0
        for i in range(1,len(otherpc)):
          if(len(otherpc[i].strip()) >= 1 ): npc += 1
        var = ""
        for i in range(1,len(otherpc)):
          var = var + otherpc[i].strip()
          if (i < npc):
            var = var + " and "
        otherpc = var
      else:
        npc = 0
        otherpc = ""

# set up initial guess syntax
iret    = 0
igas    = 0
ilog    = 0
guessl1 = ""
guessl2 = ""
guessl3 = "guess = ["
guessl4 = ""
guessl5 = ""
priorl1 = ""
priorl2 = ""
gnam    = ""
glog    = ""
if (ngas > 0):
  gnam = "["
  glog = "["
for i in range(npar):
  if (ret[i].lower() == 'y'):
    if (log[i].lower() == 'lin'):
      if (par[i][0] == 'x'):
        var = par[i]
        if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
          var = var.replace("x","f")
        if (rcmp == 'ppr'):
          var = var.replace("x","p")
        gnam = gnam + "'" + par[i][1:].lower() + "'"
        glog = glog + "False"
        if (rcmp != 'clr'):
          guessl1 = guessl1 + var
          if (len(species_r) == 1):
            guessl2 = guessl2 + "f0[0]"
          else:
            if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
              guessl2 = guessl2 + "f0[species_r=='" + par[i][1:].lower() + "'][0]"
            if (rcmp == 'ppr'):
              guessl2 = guessl2 + "f0[species_r=='" + par[i][1:].lower() + "'*pmax][0]"
          guessl3 = guessl3 + var
        else:
          guessl1 = guessl1 + 'xi' + par[i][1:]
          if (len(species_r) == 1):
            guessl2 = guessl2 + "np.log(f0[0]/gx)"
          else:
            guessl2 = guessl2 + "np.log(f0[species_r=='" + par[i][1:].lower() + "'][0]/gx)"
          guessl3 = guessl3 + "xi" + par[i][1:]
        igas = igas + 1
        if (igas < ngas):
          guessl1 = guessl1 + ","
          guessl2 = guessl2 + ","
          gnam    = gnam    + ","
          glog    = glog    + ","
      else:
        var = par[i]
        if par[i].find(":") != -1:
          var = par[i].split(":")[1]
        guessl3 = guessl3 + var
    if (log[i].lower() == 'log'):
      if (par[i][0] == 'x'):
        gnam = gnam + "'" + par[i][1:].lower() + "'"
        glog = glog + "True"
        if (rcmp != 'clr'):
          var = par[i]
          if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
            var = var.replace("x","f")
          if (rcmp == 'ppr'):
            var = var.replace("x","p")
          guessl1 = guessl1 + "l" + var
          if (len(species_r) == 1):
            guessl2 = guessl2 + "np.log10(f0[0])"
          else:
            if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
              guessl2 = guessl2 + "np.log10(f0[species_r=='" + par[i][1:].lower() + "'])[0]"
            if (rcmp == 'ppr'):
              guessl2 = guessl2 + "np.log10(f0[species_r=='" + par[i][1:].lower() + "']*pmax)[0]"
          guessl3 = guessl3 + "l" + var
        else:
          guessl1 = guessl1 + 'xi' + par[i][1:]
          if (len(species_r) == 1):
            guessl2 = guessl2 + "np.log(f0[0]/gx)"
          else:
            guessl2 = guessl2 + "np.log(f0[species_r=='" + par[i][1:].lower() + "'][0]/gx)"
          guessl3 = guessl3 + "xi" + par[i][1:]
        igas = igas + 1
        if (igas < ngas):
          guessl1 = guessl1 + ","
          guessl2 = guessl2 + ","
          gnam    = gnam    + ","
          glog    = glog    + ","
      else:
        var = par[i]
        if par[i].find(":") != -1:
          var = par[i].split(":")[1]
        guessl3 = guessl3 + "l" + var
        guessl4 = guessl4 + "l" + var
        guessl5 = guessl5 + "np.log10(" + var + ")"
        priorl1 = priorl1 + var
        priorl2 = priorl2 + "10**(l" + var + ")"
        if (ilog < nlog-nlgas-1):
          guessl4 = guessl4 + ","
          guessl5 = guessl5 + ","
          priorl1 = priorl1 + ","
          priorl2 = priorl2 + ","
        ilog = ilog + 1     
    if (iret < nret-1):
      guessl3 = guessl3 + ","
    if (iret == nret-1):
      guessl3 = guessl3 + "]"
    iret = iret + 1
targetg1 = "# no log-retrieved gases or not center-log retrieval"
if (nlgas >= 1 or ( (rcmp == 'clr') and (ngas > 0)) ):
  targetg1 = guessl1 + " = " + guessl2
targetg2 = "# no log-retrieved non-gas parameters"
if (nlog-nlgas >= 1):
  if ( (rcmp == 'ppr') and pmx ):
     guessl5 = guessl5.replace("pmax","pmax*(1-np.sum(f0))")
  targetg2 = guessl4 + " = " + guessl5
if ( (rcmp == 'ppr') and pmx and not lpmx ):
  guessl3 = guessl3.replace("pmax","pmax*(1-np.sum(f0))")
targetg3 = guessl3
if (ngas > 0):
  gnam = gnam + "]"
  glog = glog + "]"

# set up likelihood syntax
iret   = 0
ilog   = 0
igas   = 0
likel1 = ""
likel2 = ""
likel3 = ""
likel4 = ""
likel5 = ""
likel6 = ""
for i in range(npar):
  if (ret[i].lower() == 'y'):
    if (par[i][0] == 'x' and (rcmp == 'clr')):
      likel1 = likel1 + "xi" + par[i][1:]
      likel2 = likel2 + par[i]
      likel3 = likel3 + "np.exp(xi" + par[i][1:] + ")/clrs"
      if (len(species_r) == 1):
        likel4 = likel4 + "f0[0]"
      else:
        likel4 = likel4 + "f0[species_r=='" + par[i][1:].lower() + "']"
      likel5 = likel5 + par[i]
      likel6 = likel6 + "xi" + par[i][1:]
      if (log[i].lower() == 'log'):
        ilog = ilog + 1
      if (igas < ngas and i < npar):
        likel2 = likel2 + ","
        likel3 = likel3 + ","
        likel6 = likel6 + ","
      igas = igas + 1
      if (igas < ngas):
        likel4 = likel4 + ","
        likel5 = likel5 + ","
    else:
      var = par[i]
      if par[i].find(":") != -1:
        var = par[i].split(":")[1]
      if (par[i][0] == 'x'):
        if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
          var = var.replace("x","f")
        if (rcmp == 'ppr'):
          var = var.replace("x","p")
      if (log[i].lower() == 'lin'):
        likel1 = likel1 + var
      if (log[i].lower() == 'log'):
        likel1 = likel1 + "l" + var
        likel2 = likel2 + var
        likel3 = likel3 + "10**(l" + var + ")"
        ilog = ilog + 1
        if (ilog < nlog):
          likel2 = likel2 + ","
          likel3 = likel3 + ","
      if (par[i][0] == 'x'):
        var = par[i]
        if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
          var = var.replace("x","f")
        if (rcmp == 'ppr'):
          var = var.replace("x","p")
        if (len(species_r) == 1):
          likel4 = likel4 + "f0[0]"
        else:
          likel4 = likel4 + "f0[species_r=='" + par[i][1:].lower() + "']"
        if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
          likel5 = likel5 + var
        if (rcmp == 'ppr'):
          likel5 = likel5 + var + '/pmax'
        igas = igas + 1
        if (igas < ngas):
          likel4 = likel4 + ","
          likel5 = likel5 + ","
    if (iret < nret-1):
      likel1 = likel1 + ","
    if (iret == nret-1):
      likel1 = likel1 + " = theta"
    iret = iret + 1
targetl1 = likel1
targetl2 = "# not performing clr retrieval"
if (rcmp == 'clr'):
  targetl2 = "xi   = np.float32([" + likel6 + "])\n  clrs = np.sum(np.exp(xi)) + np.exp(-np.sum(xi))"
targetl3 = "# no log-retrieved parameters"
targetlp1 = "# not performing ppr retrievals"
if (rcmp == 'ppr'):
  targetlp1 = 'pmax = ' + likel5.replace("/pmax","").replace(",","+")
  if pmx:
    #targetlp2 = 'pmax = ' + likel5.replace("/pmax","").replace(",","+")
    targetlp1 = targetlp1 + '+pmax'
if (nlog > 0):
  targetl3 = likel2 + " = " + likel3
targetl4 = "# no retrieved gases"
if (ngas > 0):
  targetl4 = likel4 + " = " + likel5

# set up prior syntax
targetp1 = targetl1
targetp2 = targetl3
targetpp1 = targetlp1
if (npc >= 1):
  targetp6 = ''
else:
  targetp6 = 'True'
if ( (rcmp == 'clr') and nlog-nlgas >= 1 ):
  targetp2 = priorl1 + " = " + priorl2
if ( (rcmp == 'clr') and nlog-nlgas  < 1 ):
  targetp2 = "# no log-retrieved non-gas parameters"
targetp3 = "# no retrieved gases or performing clr retrieval"
if (rcmp != 'clr'):
  targetp3 = targetl4
iret    = 0
ilog    = 0
igas    = 0
priorl1 = "lng = 0.0 "
priorl2 = "if "
for i in range(npar):
  if (ret[i].lower() == 'y'):
    if (par[i][0] == 'x' and rcmp == 'clr'):
      priorl2 = priorl2 + "ximin <= xi" + par[i][1:] + " <= ximax and "
    else:
      var = par[i]
      if par[i].find(":") != -1:
        var = par[i].split(":")[1]
      if (par[i][0] == 'x'):
        if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
          var = var.replace("x","f")
        if (rcmp == 'ppr'):
          var = var.replace("x","p")
      if (shp[i].lower() == 'g'):
        priorl1 = priorl1 + "- 0.5*(" + var + " - " + str(p1[i]) + ")**2/" + str(p2[i]) + "**2"
      if (shp[i].lower() == 'f'):
        priorl2 = priorl2 + str(p1[i]) + " <= " + var + " <= " + str(p2[i]) + " and "
if (rcmp != 'clr'):
  if ( (rcmp == 'vmr') or (rcmp == 'mmr') ):
    priorl2 = priorl2 + "np.sum(f0) <= 1 and "
#  if (rcmp == 'ppr'):
#    priorl2 = priorl2 + "ptot <= pmax and "
priorl2  = priorl2 + otherp
targetp6 = targetp6 + otherpc # other cloud priors
if (priorl2[-4:] == " and "):
  priorl2 = priorl2[0:-4]
targetp4 = priorl1
targetp5 = priorl2

# read in base file
with open('t.rfast_retrieve', 'r') as file :
  filedata = file.read()

# replace targets with correct syntax
filedata = filedata.replace('TARGETG1',targetg1)
filedata = filedata.replace('TARGETG2',targetg2)
filedata = filedata.replace('TARGETG3',targetg3)
filedata = filedata.replace('TARGETL1',targetl1)
filedata = filedata.replace('TARGETL2',targetl2)
filedata = filedata.replace('TARGETL3',targetl3)
filedata = filedata.replace('TARGETLp1',targetlp1)
filedata = filedata.replace('TARGETL4',targetl4)
filedata = filedata.replace('TARGETP1',targetp1)
filedata = filedata.replace('TARGETP2',targetp2)
filedata = filedata.replace('TARGETP3',targetp3)
filedata = filedata.replace('TARGETPp1',targetpp1)
filedata = filedata.replace('TARGETP4',targetp4)
filedata = filedata.replace('TARGETP5',targetp5)
filedata = filedata.replace('TARGETP6',targetp6)
filedata = filedata.replace('TARGETUF1',targetuf1)
filedata = filedata.replace('TARGETUT1',targetut1)
filedata = filedata.replace('TARGETUA1',targetuA1)
filedata = filedata.replace('TARGETUO1',targetuo1)
filedata = filedata.replace('TARGETUC1',targetuc1)
filedata = filedata.replace('TARGETUF2',targetuf2)
filedata = filedata.replace('TARGETUT2',targetut2)
filedata = filedata.replace('TARGETUA2',targetuA2)
filedata = filedata.replace('TARGETUO2',targetuo2)
filedata = filedata.replace('TARGETUC2',targetuc2)

# write new file
with open('rfast_retrieve.py', 'w') as file:
  file.write(filedata)

# similar to above, except for analysis code
targeta1  = targetg1
targetap1 = targetlp1
if (ngas > 0):
  targetb5 = 'gnam = ' + gnam
else:
  targetb5 = 'gnam = []'
if (nlgas > 0):
  targetc5 = 'glog = ' + glog
else:
  targetc5 = 'glog = []'
if (rcmp == 'clr'):
  targeta1 = targetg1.replace("xi","lf").replace("/gx","").replace("log","log10")
targeta2 = targetg2
targeta4 = targetg3.replace("guess = [","truths = [")
if (rcmp == 'clr'):
  targeta4 = targeta4.replace("xi","lf")
targeta5 = "gind = ["
iret   = 0
igas   = 0
anlyz1 = "names  = ["
for i in range(npar):
  if (ret[i].lower() == 'y'):
    if (log[i].lower() == 'log'):
      anlyz1 = anlyz1 + 'r"log "+' + lab[i]
    else:
      anlyz1 = anlyz1 + lab[i]
    if (iret < nret-1):
      anlyz1 = anlyz1 + ","
    if (iret == nret-1):
      anlyz1 = anlyz1 + "]"
    if (par[i][0] == 'x'):
      targeta5 = targeta5 + str(iret)
      igas = igas + 1
      if (igas < ngas):
        targeta5 = targeta5 + ","
    iret = iret + 1
targeta3 = anlyz1
targeta5 = targeta5 + "]"
targeta6 = targetl1.replace(" = theta"," = samples[pos_max][0][nd0:ndim]")
if (rcmp == 'clr'):
  targeta6 = targeta6.replace("xi","lf")
targeta7 = targetl3
if (rcmp == 'clr'):
  targeta7 = targeta7.replace("np.exp(xi","10**(lf").replace("/clrs","")
targeta8 = targetl4
targetd5 = "pmx = False"
targete5 = "# not retrieving pmax"
targetf5 = "# not retrieving pmax"
if pmx:
  targetd5 = "pmx = True"
  targete5 = 'ipmax = ' + str(npmx)
  if not lpmx:
    targetf5 = 'pmax = samples[:,:,ipmax] + ptot'
  else:
    targetf5 = 'pmax = np.power(10,samples[:,:,ipmax]) + ptot'

# read in base file
with open('t.rfast_analyze', 'r') as file :
  filedata = file.read()

# replace targets with correct syntax
filedata = filedata.replace('TARGETA1',targeta1)
filedata = filedata.replace('TARGETA2',targeta2)
filedata = filedata.replace('TARGETA3',targeta3)
filedata = filedata.replace('TARGETA4',targeta4)
filedata = filedata.replace('TARGETA5',targeta5)
filedata = filedata.replace('TARGETB5',targetb5)
filedata = filedata.replace('TARGETC5',targetc5)
filedata = filedata.replace('TARGETD5',targetd5)
filedata = filedata.replace('TARGETE5',targete5)
filedata = filedata.replace('TARGETF5',targetf5)
filedata = filedata.replace('TARGETA6',targeta6)
filedata = filedata.replace('TARGETA7',targeta7)
filedata = filedata.replace('TARGETAp1',targetap1)
filedata = filedata.replace('TARGETA8',targeta8)
filedata = filedata.replace('TARGETUF1',targetuf1)
filedata = filedata.replace('TARGETUT1',targetut1)
filedata = filedata.replace('TARGETUA1',targetuA1)
filedata = filedata.replace('TARGETUO1',targetuo1)
filedata = filedata.replace('TARGETUC1',targetuc1)
filedata = filedata.replace('TARGETUF2',targetuf2)
filedata = filedata.replace('TARGETUT2',targetut2)
filedata = filedata.replace('TARGETUA2',targetuA2)
filedata = filedata.replace('TARGETUO2',targetuo2)
filedata = filedata.replace('TARGETUC2',targetuc2)

# write new file
with open('rfast_analyze.py', 'w') as file:
  file.write(filedata)

# document retrieved parameters to file
shutil.copy(filename_ret,dirout+fnr+'_rpars.log')
if not os.path.isfile(dirout+filename_ret):
  shutil.copy(filename_ret,dirout+filename_ret)