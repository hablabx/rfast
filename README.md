# rfast
A fast tool for planetary spectral forward and inverse modeling.

Below, there is a description of how to 
generate a simulated spectrum, add noise, perform inverse modeling, 
and plot results (also contained in the readme_quickstart).

Software provided here requires a co-located input data folder (path specified to the 
`datdir` variable in the rfast inputs file), which can be downloaded from Zenodo here:
https://zenodo.org/records/25064475

After downloading the input data zip file, unzip it and pass the path to your inputs script.

## Running an rfast Retrieval

In general, an rfast retrieval requires the user to create (or modify the provided templates) 
an `rfast_inputs.scr` and an `rfast_rpars.txt` file. The `rfast_inputs.scr` file specifies everything about the 
ground truth model desired, file names, instrument setup, etc. The `rfast_rpars.txt` file specifies the variables 
you want to be retrieved and their priors. 

A retrieval generally starts with the creation of a ground truth spectrum using the forward model:
```
python rfast_genspec.py rfast_inputs.scr
```
This should create a simulated spectrum (the fiducial case contained in the template files is a reflected light spectrum
of modern Earth), stored in a ".raw" file.

Next, simulated observations are created with instrument noise with the following:
```
python rfast_noise.py rfast_inputs.scr
```
Note, simulated data points are, by default, centered on the truth spectrum; but, their location can be 
randomized by setting `rnd=True` in the inputs scr file. This `rfast_noise.py` routine creates a ".dat" file that is named
using the "fnn" extension parameter in the runscript. In the template case contained here, this ".dat" file will be 
named `earth_refl_demo_snr20.dat`, for example. 

Retrievals are managed, in part, by the `rfast_rpars.txt` file. This file indicates every 
parameter that can be retrieved on. For each parameter, the user can toggle on/off whether
a parameter is retrieved, if it is retrieved in log versus linear space, if a Gaussian or 
flat prior is adopted, and parameters that define the prior. For a flat prior, "prior 1" 
is the parameter lower limit and "prior 2" is the parameter upper limit. For a Gaussian 
prior, "prior 1" is the central value of the Gaussian and "prior 2" is the 1-sigma width 
of the Gaussian. Units are the same as in `rfast_inputs.scr`.

To set up a retrieval, and after adjusting `rfast_rpars.txt` to your needs, simply do:
```
python rfast_initret.py rfast_inputs.scr rfast_rpars.txt
```
Which creates files `rfast_retrieve.py` and `rfast_analyze.py` from templates.

Now, to execute your retrieval, do:
```
python rfast_retrieve.py rfast_inputs.scr
```
This should create a .h5 file that stores the results of the spectral retrieval.

Rudimentary analyses (i.e., figures) of the emcee results (stored in the .h5 file) is provided with:
```
python rfast_analyze.py rfast_inputs.scr
```
