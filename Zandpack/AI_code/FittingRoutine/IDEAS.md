### Ideas for further exploration

- The input matrices for the fit are already given in half precision by default, so there
  might be a factor of two or so to get by converting the intermediate results to float32 / complex64 
  throughout the fitting procedure. This would have to be benchmarked and tested of course, to see if 
  the results are as stable and good as with the current implementation. 
