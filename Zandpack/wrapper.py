#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 16 16:47:40 2026

@author: aleks
"""
import numpy as np
import os, sisl, time, inspect, datetime
from Zandpack.plot import J, DM, JP
from copy import deepcopy
from pickle import load
from Zandpack.PadeDecomp import Hu_poles, FD_expanded
from Zandpack.Help import TDHelper
from Zandpack.wrapper_funcs import  _build_ramp_field
from textwrap import dedent
from numba import njit

glob_test = False
# custom mv uses a replacement for dH/dQ @ dQ(t) in the linearized electron interaction.
use_custom_mv = False
dH_use_c128   = True
sparse_dH     = True
try:
    if os.environ["ZANDPACK_CUSTOM_MV"].lower()=="true":
        use_custom_mv = True
except:
    pass
try:
    if os.environ["ZANDPACK_DH_C64"].lower()=="true":
        dH_use_c128=False
except:
    pass
try:
    if os.environ["ZANDPACK_SPARSE_LIN_DH"].lower()=="true":
        sparse_dH=True
    elif os.environ["ZANDPACK_SPARSE_LIN_DH"].lower()=="false":
        sparse_dH=False
except:
    pass

# Wrapper classes for more easily control a zandpack calculation
# directly from python.

class Input:   # Handles the Initial.py file
    def __init__(self, 
                 name, t0=0.0, t1=50.0, eps=1e-7, 
                 usesave=True,
                 LoadFromFull=True,
                 checkpoints = None,
                 save_checkpoints=False,
                 print_timings=False,
                 stepsize=0.1,
                 saveevery=50,
                 n_dm_compress=10, 
                 save_PI = False,
                 save_pole_currents = False,
                 verbose=True,
                 orthogonal=True,
                 compress_mat=True,
                 dm_triu_only=True,
                 dm_occ_only=False,
                 initial_file="Initial.py",
                 bias_file="Bias.py",
                 ):
        """Initialize the Input class. This class will specify the contents of the Initial.py and Bias.py files."""
        self.name = name
        self.t0   = t0 
        self.t1   = t1
        self.eps  = eps
        self.usesave = usesave
        self.loadfromfull=LoadFromFull
        self.checkpoints = checkpoints
        if checkpoints is None:
            self.checkpoints = np.linspace(t0,t1, 5)[1:]
        self.save_checkpoints = save_checkpoints
        self.print_timings = print_timings
        self.stepsize=stepsize
        self.n_dm_compress=n_dm_compress
        self.save_PI = save_PI
        self.save_pole_currents = save_pole_currents
        self.verbose = verbose
        self.orthogonal = True
        self.saveevery = saveevery
        self.compress_mat=compress_mat
        self.dm_triu_only=dm_triu_only
        self.dm_occ_only=dm_occ_only
        self.initial_file=initial_file
        self.bias_file=bias_file

    # Defaults for keywords that were added after older pickles were written.
    # Unpickling bypasses __init__, so these have to be backfilled here.
    _late_defaults = {"compress_mat": True, "dm_triu_only": True,
                      "dm_occ_only": False, "save_pole_currents": False,
                      "initial_file": "Initial.py", "bias_file": "Bias.py"}
    def __setstate__(self, state):
        self.__dict__.update({**self._late_defaults, **state})

    def write_initial(self, prefix):
        """
        Write the Initial.py file using the parameters defined in the initialization, or has been set manually after initialization.
        The prefix argument specifies the folder in which this file will be written.
        """
        text = "from Zandpack.td_constants import hbar\n"
        text+= "from Zandpack.Loader import load_dictionary\n"
        text+= "import numpy as np\n"
        text+="name=\""+str(self.name)+"\"\n"
        text+="t0="+str(self.t0)+"\n"
        text+="t1="+str(self.t1)+"\n"
        text+="eps="+str(self.eps)+"\n"
        text+="usesave="+str(self.usesave)+"\n"
        text+="LoadFromFull="+str(self.loadfromfull)+"\n"
        text+="checkpoints="+str([float(v) for v in self.checkpoints])+"\n"
        text+="save_checkpoints="+str(self.save_checkpoints)+"\n"
        text+="print_timings="+str(self.print_timings)+"\n"
        text+="stepsize="+str(self.stepsize)+"\n"
        text+="n_dm_compress="+str(self.n_dm_compress)+"\n"
        text+="save_PI="+str(self.save_PI)+"\n"
        # getattr: older pickled Input instances do not have this attribute
        text+="save_pole_currents="+str(getattr(self, "save_pole_currents", False))+"\n"
        text+="saveevery="+str(self.saveevery)+"\n"
        text+="Adir = name + \'/Arrays/\'\n"
        text+="Arrs = load_dictionary(Adir)\n"
        text+="compress_mat="+str(self.compress_mat)+"\n"
        text+="dm_triu_only="+str(self.dm_triu_only)+"\n"
        text+="dm_occ_only="+str(self.dm_occ_only)+"\n"
        # Fallback for older versions:
        if hasattr(self, "initial_file"):
            with open(prefix + "/"+self.initial_file, "w") as f:
                f.write(text)
            if self.verbose:
                print("Wrote "+self.initial_file+" file")
        else:
            with open(prefix + "/Initial.py", "w") as f:
                f.write(text)
            if self.verbose:
                print("Wrote Initial.py file")
        
    def write_bias(self, prefix, more_imports = None, mpi4py=True,
                   os_envvar=[], bias=None, dH=None, 
                   hook = None, use_lin=False, dm_diff_tol = None, 
                   lines_inside_bias= None,
                   lines_outside_bias=None, put_lob_last=False, 
                   check_H_hermitian=False, dH_field="simple"):
        if dm_diff_tol is None:
            try:
                dm_diff_tol = float(os.environ["ZP_DMDIFFTOL"])
            except (KeyError, ValueError):
                dm_diff_tol = 1e-4
        
        """
        Writes the Bias.py file, where the timedependent bias functions are defined, together with the dH function, which specifies
        how the Hamiltonian depends on time, spatial coordinates and density. The dissipator function is also defined here. 
        
        Arguments:
            prefix: Directory in which the calculation is taking place (Is supplied by the Control class by default)
            more_imports: string or list of strings. If lines_inside_bias and / or lines_outside_bias depends on other libraries,
                          import them here by writing out the import command (import otherlib..... )
            mpi4py: whenever to import mpi4py, unless doing non-standard things, keep True.
            os_envvar: import environment variables using os.environ. They are imported as  "_envvar_name" 
                      (Eg. export VAR1=1.0 will be imported as _VAR1=os.environ["VAR1"] in the script.)
            bias: string or python function. See examples, they are given by the Control class, which in turn gets it from the user-defined 
                  bias function. 
            dH  : Custom suplied dH function, not needed unless doing non-standard things. (Recommend dont touch)
            hook: The hook to whatever DFT-code is used. Supplied by the Control class usually. (Recommend dont touch)
            use_lin:  Looks like a dead variable?
            dm_diff_tol: When checking if the DM that was linearized around is close to the DM now present in the given input files,
                         this is the required tolerance. (set the ZP_DMDIFFTOL variable if you think your DM is fine, but you get trouble during this check.)
            lines_inside_bias: list of code-lines to add to the bias function inside Bias.py.
            lines_outside_bias: list of code-lines to add outside the bias function inside Bias.py.
            put_lob_last: If sometimes if there are some cross-dependencies, it can be useful to set this to true, 
                          which will put the lines from lines_outside_bias further down the Bias.py input script.
            check_H_hermitian: Runs some checks if the H(sigma) produced by the dH function is hermitian. Use for debugging. 
            dH_field: How the external (ramp) field varies inside the device region, i.e. the shape of the on-site
                      potential there. Three forms are accepted:
                        "simple"        Linear ramp from bias(t,0) at the left electrode orbital plane to
                                        bias(t,1) at the right one. Identical to the knot list "0:@0 1:@1".
                        "<pos>:<val>    A knot list, e.g. "0:@0 0.3:@0 0.7:0.35 1:@1", giving a piecewise
                         <pos>:<val>    linear profile: linear between knots, held constant outside the
                         ..."           outermost ones. A flat region is two equal values, a ramp two
                                        different ones. pos is the coordinate along the transport direction,
                                        normalised to 0 (first electrode orbital plane) and 1 (last), or in
                                        Angstrom if the string is prefixed with "a:". val is a number in eV
                                        (same units as what bias returns) or @<lead> / @last, meaning
                                        bias(t, lead). At least two knots with strictly increasing positions
                                        are required; anything malformed raises ValueError from write_bias
                                        instead of writing a broken Bias.py.
                        [line1, ...]    Raw source lines defining ramp_field(r, t) yourself. Each line is
                                        indented by 4 spaces and inserted inside the rank==0 block, so the
                                        def line and its indented body must both be supplied.
                      Whatever the form, the profile reaches the Hamiltonian via TDHelper.approxfield2mat, which
                      symmetrises it as 0.5*(f_i + f_j)*S and Lowdin transforms it, so the requested shape is
                      reproduced only up to that midpoint averaging. If Hlp.orb_pos is unavailable (no
                      pivot_o2a.npy / Positions.npy in the Arrays folder) the whole block is skipped and
                      ramp_field silently returns 0.0, i.e. no field at all.
        """
        text = "import numpy as np\n"
        text+= "import sisl, os\n"
        text+= "from Zandpack.Help import TDHelper\n"
        if mpi4py:
            text+="from mpi4py import MPI; rank = MPI.COMM_WORLD.Get_rank(); size = MPI.COMM_WORLD.Get_size()\n"
        else:
            text+="rank=0 \n"
        if more_imports is not None:
            if isinstance(more_imports, str):
                text += more_imports + "\n"
            if isinstance(more_imports, list):
                for l in more_imports:
                    text += l + "\n"
        for ev in os_envvar:
            text += "_"+ev+"=os.environ[\"" +ev+"\"]\n"
        text+= "name=\""+str(self.name)+"\"\n"
        text+= "orth= "+str(self.orthogonal)+"\n"
        text+= "Hlp = TDHelper(name); nlead=Hlp.num_leads\n"
        text+= "L   = Hlp.Lowdin; iL = Hlp.invLowdin\n"
        text+= "# Standard functions for various transformations \n# between orthogonal and nonorthogonal basis\n"
        # Shorthands to change basis more easily. 
        text+= "def sigO2NO(DMlike): return L  @ DMlike @ L\n"
        text+= "def sigNO2O(DMlike): return iL @ DMlike @ iL\n"
        text+= "def HamO2NO(Hlike):  return iL @ Hlike  @ iL\n"
        text+= "def HamNO2O(Hlike):  return L  @ Hlike  @ L\n"
        text+= "def sig2mul_O(dm):\n"
        text+= "    nodm = sigO2NO(dm)\n"
        text+= "    return Hlp.S @ nodm + nodm @ Hlp.S\n"
        text+= "def sig2mul_NO(dm):\n"
        text+= "    return Hlp.S @ dm + dm @ Hlp.S\n"
        text+= "def dissipator(t,sig): return 0.0\n"
        text+= "if Hlp.orb_pos is not None and rank == 0:\n    P1 = np.average(Hlp.pos_elecorbs[0],axis=0)\n"
        text+= "    P2 = np.average(Hlp.pos_elecorbs[1],axis=0)\n"
        text+= "    drc= P2 - P1; drc *= 1/np.linalg.norm(drc)\n"
        text+= "    Po = (Hlp.orb_pos - P1).dot(drc) \n"
        text+= "    X0 = Po.min(); X1 = Po.max()\n"
        if dH_field=="simple":
            text+= "    def ramp_field(r,t):\n"
            text+= "        # Modify this at will. \n        # this is a crude 2E version \n"
            text+= "        X = (r - P1).dot(drc); F = bias(t,0) + (bias(t,1) - bias(t,0)) *(X - X0)/(X1 - X0)\n"
            text+= "        return F \n"
        elif isinstance(dH_field, list):
            for _v in dH_field:
                for _l in _v.splitlines():
                    text += "    " + _l + "\n"
        elif isinstance(dH_field, str):
            text += _build_ramp_field(dH_field)
        else:
            text += "ERROR: Ramp field function was not defined properly. This plain text will give an error."
        text +="else: \n    def ramp_field(r,t): return 0.0\n"
        text +="def Ramp(t): \n"
        text +="    return Hlp.approxfield2mat(t, ramp_field, orthogonal=orth)\n"
        text +="\n"
        if isinstance(hook, dftb_hook):
            text += "try:\n"
            text += "    S_ee = float(os.environ[\"S_EE\"])\n"
            text += "except:\n"
            text += "    S_ee = 1.0\n"
        else:
            text += "try:\n"
            text += "    S_ee = float(os.environ[\"S_EE\"])\n"
            text += "except:\n"
            text += "    S_ee = 1.0\n"

        if isinstance(bias, str):
            text += dedent(bias)
        else:
            text += dedent(inspect.getsource(bias))
        text+='\n'
        text+="def dH(t, sig):\n"
        text+="    out = np.zeros(sig.shape,dtype=complex)\n"
        text+="    out+= Ramp(t)\n"
        text+="    DL  = [bias(t, a) for a in range(nlead) ]\n"
        text+="    out+=  Hlp.lead_dev_dyncorr(DeltaList = DL, orthogonal=orth)\n"
        text+="    out+= kohn_sham(sig, orthogonal=orth)\n"
        if lines_inside_bias is not None:
            for l in lines_inside_bias:
                text+="    " +l + "\n"
        text+="    return out\n"
        if lines_outside_bias is not None and put_lob_last == False:
            for l in lines_outside_bias:
                text += l +"\n"
        
        if hook is None:
            text+="def kohn_sham(sig):\n"
            text+="    return 0.0"
        else:
            text+="from "+hook.scriptname.replace(".py","") +" import H_from_DFT\n"
            text+="# below, if linearization is active, we check if the DM used for linearization and the \n"
            text+="# and orthogonal DM from the Arrays directory are the same (in the orth.basis or nonorth. depending on the case)\n"
            text+="if rank == 0:\n"
            text+="    bareH0 = Hlp.bare_H0(orthogonal=orth)\n"
            if hook.scheme == 'lin_mul':
                text+="from Zandpack.wrapper import Mull_Lin_NO as Linear\n"
                text+="lin_dh = Linear(\"MullikenLin_NO.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() < "+str(dm_diff_tol)+"\n"
                text+="    if np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sigO2NO(sig))) - bareH0\n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sig) - bareH0\n"
            elif hook.scheme == 'lin_odm':
                text+="from Zandpack.wrapper import DM_Lin_O as Linear\n"
                text+="lin_dh = Linear(\"DM_Lin_O.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-Hlp.DM0).max() < "+str(dm_diff_tol)+"\n"
                text+="    if np.abs(lin_dh.dm0-Hlp.DM0).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sig)) - bareH0 \n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sigNO2O(sig)) - bareH0 \n"
            elif hook.scheme == 'lin_nodm':
                text+="from Zandpack.wrapper import DM_Lin_NO as Linear\n"
                text+="lin_dh = Linear(\"DM_Lin_NO.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() < "+str(dm_diff_tol)+"\n"
                text+="    if np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sigO2NO(sig))) - bareH0\n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sig) - bareH0 \n"
            elif hook.scheme == 'lin_nodm_od':
                text+="from Zandpack.wrapper import DM_Lin_NO_OD as Linear\n"
                text+="lin_dh = Linear(\"DM_Lin_NO_OD.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() < "+str(dm_diff_tol)+"\n"
                text+="    if np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sigO2NO(sig))) - bareH0 \n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sig) - bareH0 \n"
            elif hook.scheme == 'full':
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O(H_from_DFT(sigO2NO(sig))) - bareH0\n"
                text+="    else:\n"
                text+="        return H_from_DFT(sig) - bareH0\n"
            elif hook.scheme == 'lin_dftb':
                text+="from Zandpack.wrapper import DFTB_Lin as Linear\n"
                text+="lin_dh = Linear(\"Lin_DFTB.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() < "+str(dm_diff_tol)+", \"Error: \"+str(np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max())\n"
                text+="    if np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sigO2NO(sig))) - bareH0\n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sig) - bareH0\n"
            elif hook.scheme == 'lin_dftb_spinpol':
                text+="from Zandpack.wrapper import DFTB_Lin_spinpol as Linear\n"
                text+="lin_dh = Linear(\"Lin_DFTB_spinpol.npz\", rank, S_ee)\n"
                text+="if rank == 0:\n"
                text+="    assert lin_dh.FileNotFound == False\n"
                text+="    assert np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() < "+str(dm_diff_tol)+", \"Error: \" +str(np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max())\n"
                text+="    if np.abs(lin_dh.dm0-sigO2NO(Hlp.DM0)).max() > 1e-7:\n"
                text+="        print(\"It seems the DM changed since you linearized the Hamiltonian?\")\n"
                text+="ldH = lin_dh.linearized_H\n"
                text+="def kohn_sham(sig, orthogonal=True):\n"
                text+="    if orthogonal:\n"
                text+="        return HamNO2O( lin_dh.H0 + ldH(sigO2NO(sig))) - bareH0\n"
                text+="    else:\n"
                text+="        return lin_dh.H0 + ldH(sig) - bareH0\n"
            if check_H_hermitian:
                text += "if rank == 0:\n"
                text += "    from Zandpack.Help import check_H_herm\n"
                text += "    if orth:\n"
                text += "        check_H_herm(Hlp.DM0,          Hlp.H0,          "+str(self.t0)+", dH)\n"
                text += "    else:\n"
                text += "        check_H_herm(sigO2NO(Hlp.DM0), HamO2NO(Hlp.H0), "+str(self.t0)+", dH)\n"
        
        if lines_outside_bias is not None and put_lob_last:
            for l in lines_outside_bias:
                text += l +"\n"
        if hasattr(self, "bias_file"):
            with open(prefix + "/"+self.bias_file, "w") as f:
                f.write(text)
            if self.verbose:
                print("Wrote "+self.bias_file+" file")
        else:
            with open(prefix + "/Bias.py", "w") as f:
                f.write(text)
            if self.verbose:
                print("Wrote Bias.py file")

    def pickle(self, filename):
        """Saves input class to file"""
        import pickle as pkl
        f = open(filename +'.input', 'wb')
        pkl.dump(self, f)
        f.close()
    def copy(self):
        out = deepcopy(self)
        return out
    def filenames(self):
        out = {"bias_file":"Bias.py", "initial_file":"Initial.py"}
        if hasattr(self, "initial_file") and hasattr(self, "bias_file"):
            out =  {"bias_file":self.bias_file, "initial_file":self.initial_file}
        return out

def fmt_str_cmd(s):
    if isinstance(s, np.ndarray):
        s2 = str([float(i) for i in list(s)])
    else:
        s2 = str(s)
    for v in ["[", "]", "(", ")", " "]:
        s2 = s2.replace(v, "")
    return s2

class Control: # Replaces bash scripting
    def __init__(self, input_class, source_files=None, logfile = 'cmds_1.txt', 
                 livelog="cmds.txt", 
                 prepend_env_vars = ["OMP_NUM_THREADS=1", "NUMBA_NUM_THREADS=1"],
                 n_elec = 2,
                 ):
        if n_elec != 2:
            print("You are setting a non-standard number of electrodes. This is a notice.")
        self.input = input_class
        # source files is the folder written by TD_Transport 
        # when using "tofile"
        self.srcf        = source_files
        self.working_dir = None
        self.textlog     = []
        self._rawlog     = []
        self.basedir     = os.getcwd()
        self.txtlogfile  = logfile
        self.livelog     = livelog
        self.prepend_env_vars  = prepend_env_vars
        self._first_logwrite   = True
        self.default_td_folder = None
        self.n_elec      = n_elec
    @property
    def scf_status(self):
        """
        Return whenever the SCF code has successfully run.
        """
        self.into_wd()
        try:
            msg = open("SCF_MESSAGE.txt",'r').read()
            if "success" in msg.lower():
                out =  True
            else:
                out =  False
        except:
            print('SCF hasnt run yet it seems')
            out =  False
        self.out_wd()
        return out
    @property
    def outlabel(self):
        if not hasattr(self,"_outfilelabel"):
            return ""
        return self._outfilelabel
    def set_outfilelabel(self, label):
        """
        Label to be appended to the outfiles produced by the instance
        Args: 
            label: str
        """
        self._outfilelabel = label
    def get_n_elecs(self):
        if not hasattr(self, "n_elec"):
            print("Youre using an older version Control-instance which has no n_elec specfied, returning 2.")
            return 2
        else:
            return self.n_elec
    def get_helper(self):
        return TDHelper(self.working_dir + "/" + self.input.name)
    @property
    def psinought_status(self):
        """
        Return whenever the psinought code has successfully run.
        """
        self.into_wd()
        try:
            msg = open("psinought_dpsi_MESSAGE.txt",'r').read()
            if "success" in msg.lower():
                dpsi  =  True
            else:
                dpsi  =  False
        except:
            print('It seems psinought has not run / finished')
            dpsi=False
        try:
            msg = open("psinought_dsig_MESSAGE.txt",'r').read()
            if "success" in msg.lower():
                dsig  =  True
            else:
                dsig  =  False
        except:
            dsig=False
        self.out_wd()
        return {'dpsi_conv': dpsi, 'dsig_conv':dsig}
    def set_default_folder(self, folder):
        self.default_td_folder = folder
    def set_direc(self, folder):
        self.working_dir = folder
        self.wdir_abspath = os.getcwd() + folder
    def into_wd(self):
        #self.orig_dir = os.getcwd()
        os.chdir(self.working_dir)
        self.textlog += ['cd into '+str(self.working_dir)+'\n']
        self._rawlog += ['cd '+self.working_dir+"\n"]
        
    def out_wd(self):
        os.chdir(self.basedir)
        self.textlog += ['cd into '+str(self.basedir)+'\n']
        self._rawlog += ['cd '+self.basedir]
    def create_wd(self):
        if self.working_dir is None:
            print("WARNING! You need to set working directory...")
            return
        if os.path.isdir(self.working_dir) == False:
            self.systemcall('mkdir ' + self.working_dir)
    def init(self, overwrite=True):
        """
        Initializes the calculation directory using the files from the source input files.
        """
        self.create_wd()
        if os.path.isdir(self.working_dir+"/"+self.input.name+'_SRC'):
            if overwrite:
                cmd = "rm -rf "+self.working_dir+"/"+self.input.name+'_SRC'
                self.systemcall(cmd)
                cmd = "cp -R "+self.srcf + " "+self.working_dir+"/"+self.input.name+'_SRC'
                self.systemcall(cmd)
                print("Removed: " +self.working_dir+"/"+self.input.name+'_SRC')
                print("and put in copy from "+self.srcf)
            else:
                pass
        else:
            cmd = "cp -R "+self.srcf + " "+self.working_dir+"/"+self.input.name+'_SRC'
            self.systemcall(cmd)
    def write_bias(self, prefix=None, **kwargs):
        """
        Calls the write_bias function of the Input class to write the Bias.py script. 
        Parses kwargs to Input.write_bias.
        """
        if prefix is None:
            _prefix = self.working_dir
        else:
            _prefix = prefix
        self.input.write_bias(_prefix, **kwargs)
    def write_initial(self, prefix=None, **kwargs):
        """
        Calls the write_initial function of the Input class to write the Initial.py script. 
        Parses kwargs to Input.write_initial.
        """
        if prefix is None:
            _prefix = self.working_dir
        else:
            _prefix = prefix
        self.input.write_initial(_prefix, **kwargs)
    def set_hook(self, hook, write = True, **kwargs):
        """
        Sets the hook which is to be used to interface with the external DFT-code.
        hook: Instance of one either dftb_hook, transiesta_hook or a custom hook. 
        write: Bool, whenever to write the hook script using kwargs
        
        """
        self.hook = hook
        if write:
            self.write_hook(**kwargs)
    def write_hook(self, **kwargs):
        self.hook.write_hook(self.input.name, self.working_dir, self.basedir,  
                             **kwargs)
    def init_from_other(self, file_or_dir, newname):
        """
        This function is useful if you have a working directory and you want to reuse
        the input files for another calculation.
        """
        self.create_wd()
        self.systemcall("cp -rs $PWD/"+file_or_dir
                        + " $PWD/"+self.working_dir+"/"+newname)
    def copy_state(self, other_controller):
        B = other_controller
        self.create_wd()
        self.init_from_other(B.working_dir +'/'+B.input.name, self.input.name)
        self.create_subfolder(self.input.name+"_save")
        self.init_from_other(B.working_dir+'/'+B.input.name+"_save/last_psi.npy", 
                             self.input.name+"_save/last_psi.npy")
        self.init_from_other(B.working_dir+'/'+B.input.name+"_save/last_omg.npy", 
                             self.input.name+"_save/last_omg.npy")
    def create_subfolder(self, name):
        self.into_wd()
        os.mkdir(name)
        self.textlog+=['made subfolder '+name+'\n']
        self._rawlog+=['mkdir '+name+'\n']
        self.out_wd()
    def systemcall(self, cmd):
        """
        Wrapper that uses os.system to execute bash commands.
        Also logs the command and times it.
        """
        now = time.ctime()
        t1 = time.time()
        if glob_test==False:
            exst = os.system(cmd)
            exst = str(exst)
        else:
            exst = '?'
        t2 = time.time()
        self.rawlog(now+"\n")
        self.rawlog(cmd + '\n')
        self.rawlog("exit status: " +exst+ '\n')
        self.rawlog(str(datetime.timedelta(seconds=t2-t1))+'\n\n')
    def rawlog(self, s):
        if type(self.livelog) is str:
            if os.path.isfile(self.livelog) == False:
                mode = "w"
            else:
                mode = "a"
            with open(self.livelog,mode) as f:
                f.write(s)
        if self._first_logwrite:
            self.livelog = os.getcwd() + "/"+self.livelog
            self._first_logwrite = False
        self._rawlog += [s]
    @property
    def sigma(self):
        """Returns: 
            Device density matrix, (nk, no, no) numpy array.
        """
        dmpath = self.basedir+"/"+self.working_dir+'/'+self.input.name+'/Arrays/DM_Ortho.npy'
        try:
            return np.load(dmpath)
        except:
            print("failed to load from "+dmpath)
    
    @property
    def psi0(self):
        """Returns: 
            Auxilliary mode wavevectors (nk, n_elec, n_poles, neig, no) numpy array.
        """
        psipath = self.basedir+"/"+self.working_dir+'/'+self.input.name+'_save/last_psi.npy'
        try:
            return np.load(psipath)
        except:
            print("failed to load from "+psipath)
    @property
    def scf_H(self):
        """Returns: 
            The Hamiltonian of the device region with the self-consistent density matrix. (nk,no,no) numpy array.
            In the orthogonal basis.
        """
        Hpath = self.basedir+"/"+self.working_dir+'/'+self.input.name+'/Arrays/SCF_Hlast_Ortho.npy'
        try:
            return np.load(Hpath)
        except:
            print("Failed to load H from "+Hpath+". Did you run SCF first?")
    def check(self, filename = None):
        """
        Sanity check on the tails of the pole-expanded Fermi-function.
        The pole-expanded fermi-function is here compared to the exact fermi-function
        in all the eigenvalues of the Hamiltonian. 
        """
        
        HO = self.scf_H
        Hdevi=np.abs(HO - HO.conj().transpose(0,2,1)).max()
        if Hdevi>1e-5:
            print("Your Hamiltonian is not Hermitian, check your calculation")
        if HO is None:
            print("No scf H in the directory.")
        else:
            assert np.allclose(HO, np.conj(HO.transpose(0,2,1)))
            e = np.linalg.eigvalsh(HO)
            N_F = np.load(self.basedir+"/"+self.working_dir+'/'+self.input.name+'/Arrays/num_poles_fermi.npy') // 2 
            kT = np.load(self.basedir+"/"+self.working_dir+'/'+self.input.name+'/Arrays/kT_i.npy').min()
            x,c = Hu_poles(N_F)
            F1 = FD_expanded(e.ravel(), x, 1 / kT, coeffs = c)
            def fd(E):
                return 1 / (1 + np.exp(E / kT))
            F2 = fd(e.ravel())
            maxdiff = np.abs(F1 - F2).max()
            if filename is not None:
                with open(filename, "w") as f:
                    print("maxdiff: " + str(maxdiff), file=f)
                    print("\nHermitian deviation: "+str(Hdevi),file=f)
            
            if np.abs(F1 - F2).max()<1e-10:
                print("Fermi expansion very good")
            elif np.abs(F1 - F2).max()<1e-8:
                print("Fermi expansion good")
            elif np.abs(F1 - F2).max()<1e-5:
                print("Fermi expansion mediocre")
            elif np.abs(F1 - F2).max()>=1e-5:
                print("Fermi expansion bad")
            print("maxdiff: " + str(maxdiff))
    
    def modify_occupation(self, N_F=None,     eigtol=None, 
                                mu_i = None,  kT_i=None,
                                newlead=None, scale_gamma=None,
                                custom_exec = None):
        """
        
        If None is given, the default value of the tool is used
        These can be seen using taking modify_occupations --help
        Parameters
        ----------
        N_F : TYPE, optional
            Number of poles in the Fermi function. .
        eigtol : TYPE, optional
             eigenvalues with absval smaller than this is neglected.
        mu_i : list / 1d array, len(mu_i) = #elecs
            DESCRIPTION. 
        kT_i : list / 1d array, len(mu_i) = #elecs
            DESCRIPTION. 
        newlead : a script contaning functions for adding another lead
            DESCRIPTION. 
        scale_gamma : list of scalars, that will scale the given lead with the factor.
            DESCRIPTION. 
        """
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        kwargs["file"]    = self.input.name+'_SRC'
        kwargs["outfile"] = self.input.name
        for k in arg_values.args:
            if k=='self':
                continue
            if k=='custom_exec':
                continue
            kwargs[k] = arg_values.locals[k]
        outfile = "modocc"+self.outlabel+".out"
        if custom_exec is None:
            self.run_cmd_standard("modify_occupations", " > "+outfile, **kwargs)
        else:
            self.run_cmd_standard(custom_exec, " > "+outfile, **kwargs)
    def make_ts_contour(self, E1   = None, N_C= None,  N_F = None, 
                               fact = None, kT = None,  name= None,
                               pp_path = None, custom_exec = None):
        """
        
        Runs the make_ts_contour tool
        Parameters
        ----------
        E1 : TYPE, optional
            lower point of contour
        N_C : TYPE, optional
            number of points for the wide arch 
        N_F : TYPE, optional
            number of points for the finer part close to z=0 (?? ).
        fact : TYPE, optional
             fact * kT  is the cutoff for the fermi part 
        kT : TYPE, optional
            thermal energy
        name : TYPE, optional
            output contour name
        pp_path : TYPE, optional
            Transiesta is called through a SiP class, it needs a .psf/.psml
            file directory. 
        -------
        """
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        for k in arg_values.args:
            if k=='self':
                continue
            if k=='custom_exec':
                continue
            kwargs[k] = arg_values.locals[k]
        outfile = "tscont"+self.outlabel+".out"
        if custom_exec is None:
            self.run_cmd_standard("make_ts_contour", " > "+outfile, **kwargs)
        else:
            self.run_cmd_standard(custom_exec, " > "+outfile, **kwargs)
            
    def run_scf(self, Contour = None,  kT     = None, kweights = None, 
                      drho_tol= None,  history= None, weight   = None, 
                      DM_start_file=None, nprocs= None, backend = None, 
                      DM_out_file  =None, UfUd  = None, real_line_integral=None, 
                      real_line_min=None, real_line_max=None, real_line_N=None,
                      real_line_exact_fermi=None, Nonequilibrium = None, 
                      DM_randomness  = None, random_on_diag_only = None, 
                      memory_conserve= None, fact_kT= None, tolerance  = None,
                      quadvec_workers= None, Bias   = None, save_last_H= None, 
                      write_dm_every=None, write_progress=None, adaptive_mixer = False,
                      max_iter=None,
                      custom_exec = None):
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        kwargs["file"]=self.input.name
        for k in arg_values.args:
            if k=='self':
                continue
            if k=='custom_exec':
                continue
            kwargs[k] = arg_values.locals[k]
        kwargs.update(self.input.filenames())
        print('Running SCF')
        exc = " ".join(self.prepend_env_vars + ["SCF"])
        outfile = "scf"+self.outlabel+".out"
        if custom_exec is None:
            self.run_cmd_standard(exc," > "+outfile, **kwargs)
        else:
            self.run_cmd_standard(custom_exec," > "+outfile, **kwargs)
    def run_psinought(self,maxiter=None, checkderivative=None,dl=None,
                           steptol=None, add_random=None, random_weight=None,
                           L_info =None, Axb_solver=None, start_psi = None,
                           memory_save = None, Xpp_optim = None,  printfile=None,
                           extreme_memory_save = None, Woodbury_inv =None,
                           prec_to_disk=None, outer_einsum=None,
                           use_preconditioner = None, custom_exec = None,
                           collect_steady_state=False,
                           ):
        """
        Please note the argument "Woodbury_inv" is a slightly different name
        compared to the actual psinought tool. This is because one cannot write the 
        argument with the dash in the arg name.... Woodbury_inv is changed
        to Woodbury-inv during the passing of arguments in the actual terminal call. 
        """
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        kwargs["file"]=self.input.name
        for k in arg_values.args:
            if k=='self':
                continue
            if k == 'custom_exec':
                continue
            if k=="Woodbury_inv":
                k2 ="Woodbury-inv"
                kwargs[k2] = arg_values.locals[k]
            else:
                kwargs[k] = arg_values.locals[k]
        kwargs.update( self.input.filenames())
        exc = " ".join(self.prepend_env_vars + ["psinought"])
        print('Running psinought')
        outfile = "psi0"+self.outlabel+".out"
        if custom_exec is None:
            self.run_cmd_standard(exc," > "+outfile, **kwargs)
        else:
            self.run_cmd_standard(custom_exec, " > "+outfile, **kwargs)
    def run_vc(self, hw, ampl, mpi="mpirun ", 
               voltage=0.0, NPHOT=3, outfile="vc_out.npz",
               kT=0.025, epsrel=1e-7, epsabs=1e-7, limit=800,
               Wmat=False, Wmat_fact=1.0, Wideband=False, 
               Wideband_fact = 1.0, use_ai_se_version=True,
               slurm_array_rank=0,slurm_array_size=1,
               mode="current", energies=None,spectral_eta=None,
               ):
        """
        Arguments:
            hw:   [hw0, hw1, Nhw], list of two floats and an integer.
            ampl: [ampl0, ampl1, Nampl], list of two floats and an integer.
            mpirun: How mpirun should be called ("mpirun, mpirun -np X, etc.")
            voltage: float, steady state symmetric bias (V_L=-V_R).
            NPHOT: int >= 0, Cutoff for the number of Floquet blocks in the supermatrix structure.
            outfile: str, where the is result saved to.
            kT: float, thermal temperature, same for all electrodes.
            epsrel: float, relative integration tolerance, see scipy.integrate for more info.
            epsabs: float, absolute integration tolerance, see scipy.integrate for more info.
            limit: upper limit for number of function evaluations, see scipy.integrate for more info.
            Wmat: bool, (set =Yes or something) the local field is included as a linear ramp.
            Wmat_fact: float,  scaling of the local field (keep 1.0 unless you have a good reason)
            Wideband: bool, If the wideband approximation should be used.
            Wideband_fact: float, scaling of the wideband self energies.
            use_ai_se_version: Used an AI optimized version of the Lorentzian_SE class from the FittedSelfEnergy module.
            slurm_array_rank : further parallelization, slurm rank
            slurm_array_size : further parallelization, slurm #ranks
            mode : current (default) or spectral.
        """
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        kwargs["device"]  = self.input.name
        kwargs["hw"]      = ",".join([str(s) for s in hw])
        kwargs["ampl"]    = ",".join([str(s) for s in ampl])
        if energies is not None:
            kwargs["energies"] = ",".join([str(s) for s in energies])
        ### The Wmat and Wideband keywords are a bit clumsy to set
        if isinstance(Wmat, bool):
            if Wmat==True:
                kwargs["Wmat"]="True"
            else:
                kwargs["Wmat"]="None"
        elif isinstance(Wmat, str):
            kwargs["Wmat"] = Wmat
        else:
            print(Wmat)
            assert 1 == 0, "Wmat was not recognized. Exiting"
        if spectral_eta is None:
            kwargs["spectral_eta"] = "None"
        else:
            kwargs["spectral_eta"] = str(spectral_eta)
        kwargs["Wideband"]= "True" if Wideband else "False"
        _skip=["self","hw","ampl","Wmat","Wideband","energies",
               "spectral_eta"]
        if mode == "spectral":
            print("Running spectral viljas-cuevas calculation, note only hw[0] is used (first argument of the function, usually a list)")
        for k in arg_values.args:
            if k in _skip:
                continue
            else:
                kwargs[k] = arg_values.locals[k]
        exc = " ".join(self.prepend_env_vars + [mpi, "viljas-cuevas"])
        print('Running Viljas-Cuevas code.')
        if slurm_array_size==1:
            outfile_write = "tg"+self.outlabel+".out"
        else:
            outfile_write = "tg"+self.outlabel+"_sr_"+str(slurm_array_rank)+".out"
        self.run_cmd_standard(exc," >> "+outfile_write, **kwargs)
    
    def run_cmd_standard(self, CMD, out, **kwargs):
        cmd = CMD + " Dir=$PWD "
        for kw in kwargs.keys():
            val = kwargs[kw]
            if val is not None:
                v    = fmt_str_cmd(val)
                cmd += " "+kw+"="+v
        self.into_wd()
        self.systemcall(cmd + out)
        self.textlog += ['Ran '+cmd + "\n"]
        self.out_wd()
    def run_zand(self, mpi="mpirun ", custom_exec = None):
        self.textlog += ['Executing zand....\n']
        exc = " ".join(self.prepend_env_vars + [mpi, "zand"])
        print('Running zand')
        if custom_exec is None:
            self.run_cmd_standard(exc, " > zand.out",)
        else:
            self.run_cmd_standard(custom_exec, " > zand.out",)
    def run_nozand(self, mpi="mpirun ", custom_exec = None, 
                   init_sig = None,
                   init_psi = None,
                   init_omg = None,
                   out_dir  = None,
                   ):
        this_frame = inspect.currentframe()
        arg_values = inspect.getargvalues(this_frame)
        kwargs = {}
        for k in arg_values.args:
            if arg_values.locals[k] is None or k in ["self", "mpi", "custom_exec"]:
                pass
            else:
                kwargs[k] = arg_values.locals[k]
        if not hasattr(self, "default_td_folder"):
            # Fallback for any older instances saved to disk:
            if out_dir is None:
                self._latest_nozand_calc = self.input.name + "_save"
            else:
                self._latest_nozand_calc = out_dir
        else:
            # New behavior
            if out_dir is None and isinstance(self.default_td_folder, str):
                self._latest_nozand_calc = self.default_td_folder
                kwargs["out_dir"] = self.default_td_folder
            elif out_dir is None:
                self._latest_nozand_calc = self.input.name + "_save"
            else:
                self._latest_nozand_calc = out_dir
        kwargs.update( self.input.filenames())
        self.textlog += ['Executing nozand....\n']
        exc = " ".join(self.prepend_env_vars + [mpi, "nozand"])
        print('Running nozand')
        outfile = "nozand"+self.outlabel+".out"
        if custom_exec is None:
            self.run_cmd_standard(exc, " > "+outfile, **kwargs)
        else:
            self.run_cmd_standard(custom_exec, " > "+outfile, **kwargs)
        
    def write_log(self,ftxt):
        with open(ftxt, "w") as f:
            for l in self.textlog:
                f.write(l)
    def write_rawlog(self):
        ftxt = self.txtlogfile
        with open(ftxt, "w") as f:
            for l in self._rawlog:
                f.write(l)
    def read_current(self):
        return J([self.working_dir+"/"+self.input.name+'_save'])
    def read_dm(self):
        return DM([self.working_dir+"/"+self.input.name+'_save'])
    def read_pole_currents(self):
        """Pole resolved currents, (t, [Jp_0, ..]) with Jp_k of shape (n_t, nk, NX)"""
        return JP([self.working_dir+"/"+self.input.name+'_save'])
    def read_poles(self):
        # out = []
        D   = self.working_dir+"/"+self.input.name + "/Arrays/"
        # kTa = np.load(D + "kT_i.npy")
        # mua = np.load(D + "mu_i.npy")
        #for ia in range(self.get_n_elecs()):
            # plr  = np.load( D + "Centres_Lorentzian_"+str(ia) + ".npy")
            # pli  = np.load( D + "Broadening_Lorentzian_"+str(ia) + ".npy")
            # pl   = plr + 1j*pli
            # numL =  np.load(D + "num_lorentzians.npy")
            # pf   = (np.load(D + "Xpp.npy")[0, ia, numL:, 0] - mua[ia])/kTa[ia]
            # P    = np.hstack([pl, pf])
            # out.append(P)
        #    out.append(np.load(D + "Xpp.npy")[0, ia, numL:, 0])
        return np.load(D + "Xpp.npy")[:, :, :, 0]
    def pickle(self, filename):
        """Saves controller to file"""
        import pickle as pkl
        f = open(filename +'.control', 'wb')
        pkl.dump(self, f)
        f.close()
    def hook_linearize(self):
        print('Running hook linearization')
        if self.scf_status == False:
            print("There is no postive message from the SCF tool that the DM has been converged. \
                  Are you sure you are linearizing around equilibrium?")
        self.into_wd()
        scr = self.hook.scriptname.replace(".py","")
        if self.hook.scheme == 'lin_odm':
            fnc = 'linearize_odm'
        elif self.hook.scheme == 'lin_mul':
            fnc = 'linearize_mulliken'
        elif self.hook.scheme == 'lin_nodm':
            fnc = 'linearize_nodm'
        elif self.hook.scheme == 'lin_nodm_od':
            fnc = 'linearize_nodm_offdiag'
        elif self.hook.scheme == 'lin_dftb':
            fnc = "linearize_dftb"
        elif self.hook.scheme == 'lin_dftb_spinpol':
            fnc = "linearize_dftb"
        elif self.hook.scheme == 'full':
            print('Dont use hook_linearize when the hook scheme is \"full\"!')
            fnc = "empty"
        cmd = "python -c \"from "+scr+" import "+fnc+" as F; F() \" > hook_linearize.out"
        self.systemcall(cmd)
        self.out_wd()
    def archive_calculation(self, arc_name, keep_psi_omg_in_arc = False, clean_original = True, lossy_dm_tol=1e-8):
        self.into_wd()
        try:
            folder = self._latest_nozand_calc
        except:
            folder = self.input.name+"_save"
        outfile = "compressPI"+self.outlabel + ".out"
        self.systemcall("lossypi           Dir=$PWD folder="+folder+" tol="+str(lossy_dm_tol) + " > " + outfile)
        outfile = "compressDM"+self.outlabel + ".out"
        self.systemcall("lossydm           Dir=$PWD folder="+folder+" tol="+str(lossy_dm_tol) + " > " + outfile)
        outfile = "compressJ"+self.outlabel + ".out"
        self.systemcall("compress_currents Dir=$PWD folder="+folder + " n="+str(self.get_n_elecs()) + " > " + outfile)
        # Only exists when the run wrote pole resolved currents. getattr covers
        # older pickled Input instances, which have no save_pole_currents.
        if getattr(self.input, "save_pole_currents", False):
            outfile = "compressJp"+self.outlabel + ".out"
            self.systemcall("compress_pole_currents Dir=$PWD folder="+folder + " n="+str(self.get_n_elecs()) + " > " + outfile)
        outfile = "nozand"+self.outlabel+".out"
        self.systemcall("xz "+outfile)
        self.systemcall("mv "+outfile+".xz "+folder+"/")
        archive_calculation(folder, arc_name, 
                            keep_psi_omg_in_arc = keep_psi_omg_in_arc,
                            clean_original = clean_original)
        self.out_wd()

class transiesta_hook:
    def __init__(self, indev, scheme, nsc=(1,1,1)):
        if type(indev) is str:
            dev = load(open(indev, 'rb'))
        else:
            dev = indev
        self.fermi_level = dev.read_fermi_level_from_out()
        self.devg  = sisl.get_sile(dev.dir+'/siesta.XV').read_geometry()
        self.devg.set_nsc(nsc)
        dev2 = dev.clone(dev.dir+'_dm2h')
        self.devg.write(dev2.dir+'/geom.xyz')
        self.dev = dev2
        self.orig_dev = dev
        self.set_onlyhsetup()
        self.scheme    = scheme
        self.use_full  = True
        self.scriptname = None
        assert scheme in ['lin_odm', 'lin_nodm', 'lin_mul','full'], "The given scheme is not implemented."
    def set_onlyhsetup(self):
        self.dev.write_more_fdf(["HSetupOnly true \n", 
                                 "SaveHS true\n",
                                 "User.Basis.NetCDF true\n",
                                 "DirectPhi true\n",
                                 ], 
                                name="DEFAULT")
    def write_hook(self,ArrayDir, wdir, bdir,  suffix ='', 
                   dq=0.005, Rmax = 12.5, use_orig_S=False, siesta_mpi = "",
                   Stol = 0.5):
        scriptname = 'transiesta'
        if len(suffix)>0:
            scriptname += '_'+suffix
        scriptname+= '.py'
        if self.dev.solution_method=='transiesta':
            dmtype='TSDE'
        else:
            dmtype='DM'
        gnsc = list(self.devg.nsc)
        gnsc = [int(v) for v in gnsc]
        self.scriptname = scriptname
        code = (f"""\
import sisl, os
import numpy as np
from tqdm import tqdm
init_dm_from = \"{self.orig_dev.dir+"/"+self.orig_dev.sl}\"; sgs = sisl.get_sile
DevDir = \"{self.dev.dir}\"; Devsl = \"{self.dev.sl}\"
dmfile = DevDir+"/"+Devsl+'.'+"{dmtype}"
wdir, bdir = \"{wdir}\", \"{bdir}\"
gdev = sgs(bdir+'/'+DevDir+'/geom.xyz').read_geometry()
gdev.set_nsc({gnsc}); E_F = {self.fermi_level}
gorb = sisl.get_sile(bdir+'/'+DevDir+"/RUN.fdf").read_geometry()
Rorb = gorb.xyz[gorb.o2a(np.arange(gorb.no))]
piv  = np.load(\"{ArrayDir}\"+\"/Arrays/pivot.npy\")
_L   = np.load(\"{ArrayDir}\"+\"/Arrays/S^(-0.5).npy\")
_L   = np.linalg.inv(_L); S = _L @ _L
L    = np.load(\"{ArrayDir}\"+\"/Arrays/S^(-0.5).npy\")
iL   = np.linalg.inv(L)
# Standard functions for various transformations \n# between orthogonal and nonorthogonal basis
def sigO2NO(DMlike): return L  @ DMlike @ L
def sigNO2O(DMlike): return iL @ DMlike @ iL
def HamO2NO(Hlike):  return iL @ Hlike  @ iL
def HamNO2O(Hlike):  return L  @ Hlike  @ L
nlead= int(np.load(\"{ArrayDir}\"+\"/Arrays/num_leads.npy\"))
ncS = S.copy()
for ilead in range(nlead):
    if {use_orig_S}:
        ncS += np.load(\"{ArrayDir}\"+\"/Arrays/Sig1_NO_\"+str(ilead)+\".npy\")
Rorb = Rorb[piv].copy()
Dij  = np.linalg.norm(Rorb[:,None,:] - Rorb[None,:,:],axis=2)
I, J = [], []
for i in piv:
    for j in piv: I+=[i]; J+=[j]
ts,I,J= False, np.array(I), np.array(J)
dmf = sgs(bdir+'/'+init_dm_from+'.'+"{dmtype}").read_density_matrix()
if "{dmtype}"=="TSDE":
    edmf = sgs(bdir+'/'+init_dm_from+'.'+"{dmtype}").read_energy_density_matrix()
    ts   = True
W = sisl.io.siesta.tsdeSileSiesta(bdir+"/"+dmfile)
def DFT():
    os.chdir(bdir+'/'+DevDir)
    W.write_density_matrices(dmf, edmf, E_F)
    os.system("{siesta_mpi} siesta RUN.fdf > RUN.out")
    if os.path.isfile("siesta.HSX"):
        Hload = sgs('siesta.HSX').read_hamiltonian(geometry = gdev)
        Hload.set_nsc((1,1,1))
        os.system("rm siesta.HSX")
    elif os.path.isfile("siesta.0.HSX"):
        Hload = sgs('siesta.0.HSX').read_hamiltonian(geometry = gdev)
        Hload.set_nsc((1,1,1))
        os.system("rm siesta.0.HSX")
    else:
        assert 1 == 0, "Couldnt find any Hamiltonian. Check the siesta directory??"
    os.chdir(bdir+'/'+wdir)
    Hload.shift(-E_F)
    return Hload
def dm2DM(nosig):
    ravelled = nosig[0].ravel()
    for i in range(len(I)):
        dmf[I[i],J[i],0] = 2*ravelled[i].real
        if ts: edmf[I[i],J[i],0] = 0.0
def H_from_DFT(nosig):
    dm2DM(nosig)
    return DFT().Hk()[:,piv][piv,:].toarray()
from scipy.linalg import solve_sylvester, fractional_matrix_power
S_S = solve_sylvester; FMP = fractional_matrix_power
dq  = {dq}
Rmax = {Rmax}

def linearize_mulliken():
    dm0  = np.load(\"{ArrayDir}\"+\"/Arrays/DM_Ortho.npy\")
    dm0  = sigO2NO(dm0)
    try:
        other_dm = np.load('MullikenLin_NO.npz')["DM0"]
        other_dq = np.load('MullikenLin_NO.npz')["dq"]
        if np.allclose(dm0, other_dm) and np.allclose(dq, other_dq):
            print("Found MullikenLin_NO.npz with matching DM!")
            return 
        else:
            pass
    except:
        pass
    def sig2mul(dm): return S @ dm + dm @ S
    def mul2sig(Q):
        if len(Q.shape) == 2: out =  S_S(S,S, Q)
        else:                 out =  np.array([S_S(S[i],S[i],Q[i] ) for i in range(len(Q))])
        return out
    Q0, H0 = sig2mul(dm0), H_from_DFT(dm0)
    no   = dm0.shape[-1]
    dHdQ = np.zeros((no, no, no),dtype=np.complex64)
    for i in range(no):
        Qv = Q0.copy()
        if Qv[0,i,i]+dq > 1.0:
            sgn=-1.
        else:
            sgn= 1.
        Qv[0,i,i] += dq * sgn
        res = (H_from_DFT(mul2sig(Qv)) - H0)/(dq * sgn)
        idx = np.where(Dij[i]<Rmax)[0]
        for I in idx:
            for J in idx:
                dHdQ[i,I,J] = res[I,J]
    np.savez_compressed("MullikenLin_NO.npz", 
                        dHdQ=dHdQ, DM0=dm0, 
                        H0=H0,     Q0=Q0, 
                        dq=dq, S=S, Rmax = Rmax, dm_in_ortho_basis=False)
def linearize_odm():
    dm0  = np.load(\"{ArrayDir}\"+\"/Arrays/DM_Ortho.npy\")
    try:
        other_dm = np.load('DM_Lin_O.npz')["DM0"]
        other_dq = np.load('DM_Lin_O.npz')["dq"]
        if np.abs(dm0 - other_dm).max()<(dq/10) and np.allclose(dq, other_dq):
            print("Found DM_Lin_O.npz with matching DM!")
            return 
        else:
            pass
    except:
        pass
    H0   = H_from_DFT(sigO2NO(dm0))
    no   = dm0.shape[-1]
    dHdQ = np.zeros((no, no, no),dtype=np.complex64)
    for i in tqdm(range(no)):
        dm = dm0.copy()
        if dm[0,i,i] + dq > 0.5:
            sgn = -1.0
        else:
            sgn =  1.0
        dm[0,i,i] += dq * sgn
        res = (H_from_DFT(sigO2NO(dm)) - H0)/(dq * sgn)
        idx = np.where(Dij[i]<Rmax)[0]
        for I in idx:
            for J in idx:
                dHdQ[i,I,J] = res[I,J]
    np.savez_compressed("DM_Lin_O.npz", 
                        dHdQ=dHdQ, DM0=dm0, 
                        H0=H0, Rmax=Rmax, 
                        dq=dq, S=S, dm_in_ortho_basis=True)

def linearize_nodm():
    dm0  = np.load(\"{ArrayDir}\"+\"/Arrays/DM_Ortho.npy\")
    dm0  = sigO2NO(dm0)
    try:
        other_dm = np.load('DM_Lin_NO.npz')["DM0"]
        other_dq = np.load('DM_Lin_NO.npz')["dq"]
        if np.abs(dm0 - other_dm).max()<(dq/10) and np.allclose(dq, other_dq):
            print("Found DM_Lin_NO.npz with matching DM!")
            return 
        else:
            pass
    except:
        pass
    H0   = H_from_DFT(dm0)
    no   = dm0.shape[-1]
    dHdQ = np.zeros((no, no, no),dtype=np.complex64)
    for i in tqdm(range(no)):
        dm = dm0.copy()
        if dm[0,i,i] + dq > 0.5:
            sgn = -1.0
        else:
            sgn =  1.0
        dm[0,i,i] += dq * sgn
        res = (H_from_DFT(dm) - H0)/(dq * sgn)
        idx = np.where(Dij[i]<Rmax)[0]
        for I in idx:
            for J in idx:
                dHdQ[i,I,J] = res[I,J]
    np.savez_compressed("DM_Lin_NO.npz", 
                        dHdQ=dHdQ, DM0=dm0, 
                        H0=H0, Rmax=Rmax, 
                        dq=dq, S=S, dm_in_ortho_basis=False)

def linearize_nodm_offdiag():
    dm0  = np.load(\"{ArrayDir}\"+\"/Arrays/DM_Ortho.npy\")
    dm0  = sigO2NO(dm0)
    try:
        other_dm = np.load('DM_Lin_NO_OD.npz')["DM0"]
        other_dq = np.load('DM_Lin_NO_OD.npz')["dq"]
        if np.abs(dm0 - other_dm).max()<(dq/10) and np.allclose(dq, other_dq):
            print("Found DM_Lin_NO_OD.npz with matching DM!")
            return 
        else:
            pass
    except:
        pass
    H0   = H_from_DFT(dm0)
    no   = dm0.shape[-1]
    idx_pairs = []
    for i in range(no):
        for j in range(i,no):
            if np.abs(S[0,i,j])>{Stol}:
                idx_pairs += [(i,j)]
    dHdQ = np.zeros((len(idx_pairs), no, no),dtype=np.complex64)
    for I in tqdm(range(len(idx_pairs))):
        i,j = idx_pairs[I]
        try:
            dm = dm0.copy()
            sgn = 1.0
            dm[0,i,j] += dq
            dm[0,j,i] += dq
            e = np.linalg.eigvalsh(dm)
            assert (e<1+dq/2).all()
        except:
            sgn = -1.0
            dm = dm0.copy()
            dm[0,i,j] -= dq
            dm[0,j,i] -= dq
            e = np.linalg.eigvalsh(dm)
            if not (e>-dq/2).all():
                dm  = dm0.copy()
                sgn = 1.0
                dm[0,i,j] += dq
                dm[0,j,i] += dq
        

        res = (H_from_DFT(dm) - H0)/(dq * sgn)
        dHdQ[I,:,:] = res
    np.savez_compressed("DM_Lin_NO_OD.npz", 
                        dHdQ=dHdQ, DM0=dm0, 
                        H0=H0, Rmax=Rmax, idx_pairs = np.array(idx_pairs), 
                        dq=dq, S=S, dm_in_ortho_basis=False )

def empty():
    return None
""")
        with open(wdir+'/'+scriptname, "w") as f:
            f.write(code)


class dftb_hook:
    def __init__(self, indev, scheme, nsc=(1,1,1)):
        if type(indev) is str:
            dev = load(open(indev, 'rb'))
        else:
            dev = indev
        self.fermi_level = dev.read_fermi_level_from_out()
        self.devg  = sisl.get_sile(dev.dir+'/RUN.fdf').read_geometry()
        self.devg.set_nsc(nsc)
        dev2 = dev.clone(dev.dir+'_dm2h')
        dev2.dic["dftb_charge"].file = dev2.dic["dftb_charge"].file.replace(dev.dir, dev.dir+'_dm2h')
        self.devg.write(dev2.dir+'/geom.xyz')
        self.dev = dev2
        self.orig_dev = dev
        self.scheme    = scheme
        self.use_full  = True
        self.scriptname = None
        assert scheme in ['full', 'lin_dftb'], "The given scheme is not implemented (DFTB hook)."
    def write_hook(self,ArrayDir, wdir, bdir,  suffix ='', 
                   dq=0.01, Rmax = 12.5, use_orig_S=False):
        if (self.scheme=="lin_dftb_spinpol" or 
            (self.scheme == "full" and self.dev.spin_pol in ["polarized", "polarised"] )):
            
            self.write_hook_spinpol(ArrayDir, wdir, bdir, suffix=suffix,
                                    dq = dq, Rmax = Rmax, 
                                    use_orig_S = use_orig_S)
            return
        if self.dev.spin_pol in ["polarized", "polarised"] and self.scheme != "full":
            print(self.scheme)
            print("Your device is spin-polarized, but you dont use the spin-polarized scheme. Why?")
            assert 1 == 0, "spin polarized device detected, but the hook is not lin_dftb_spinpol"
        
        scriptname = 'dftb'
        if len(suffix)>0:
            scriptname += '_'+suffix
        scriptname+= '.py'
        gnsc = list(self.devg.nsc)
        gnsc = [int(v) for v in gnsc]
        self.scriptname = scriptname
        self.dev.pickle(wdir+"/"+"namethatwillnotbeused")
        code = (f"""\
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
save_sk = True
getH, q0, Rmp = None, None, None
dq = {dq}
def H_from_DFT(A):
    assert 1 == 0, "ERROR: H_from_DFT in dftb.py script called with rank != 0!!! "
if rank == 0:
    import sisl
    from Zandpack.Help import TDHelper
    from pickle import load
    import numpy as np
    name = "{ArrayDir}"
    from time import time
    import os
    Dev = load(open('namethatwillnotbeused.SiP','rb'))
    mu  = Dev.read_fermi_level_from_out() 
    k    = np.array((.0, .0, .0))
    wdir = os.getcwd()
    def updateH():
        os.chdir("..")
        Dev.run_dftb_in_dir(silent= True, subprocess=True, wait=True)
        os.chdir(wdir)
    def evaluateHk():
        os.chdir("..")
        out = Dev.fast_dftb_hk(k = k, gamma_only = True)
        os.chdir(wdir)
        return out 
    def q2Q(q):
        Qv[piv] = q[:]
        return Qv
    def updateQ(Qv):
        os.chdir("..")
        Q.set_Q(Qv)
        os.chdir(wdir)
    piv   = np.load(name+'/Arrays/pivot.npy')
    Q    = Dev.dic['dftb_charge']
    _Q0  = Q.dic['init_Q'].copy()
    Qv   = _Q0.copy()
    q0   = _Q0[piv]
    try:
        print("sk calculate failed, fallback to reading previously calculated one!")
        sk = np.load("DFTB+_SK.npz")["arr_0"]
    except:
        os.chdir("..")
        sk = Dev.fast_dftb_hk(k = k, label = 'overreal')
        os.chdir(wdir)
        if save_sk:
            np.savez_compressed("DFTB+_SK.npz", sk)

    Hlp = TDHelper(name)
    _S  = Hlp.ncS
    _L  = Hlp.Lowdin
    def sigO2NO(DMlike): return _L  @ DMlike @ _L
    def sig2mul(dm_no):  return np.diag((dm_no @ _S + _S @ dm_no )[0]).real
    def H_from_DFT(DMNO):
        qv = sig2mul(DMNO)
        return getH(qv)
    def getH(qv):
        updateQ(q2Q(qv))
        updateH()
        hk  = evaluateHk()
        hk -= mu*sk
        return hk[piv,:][:,piv]
    def linearize_dftb():
        dm0  = np.load(name+"/Arrays/DM_Ortho.npy")
        dm0  = sigO2NO(dm0)
        try:
            other_dm = np.load('Lin_DFTB.npz')["DM0"]
            other_dq = np.load('Lin_DFTB.npz')["dq"]
            if np.allclose(dm0, other_dm) and np.allclose(dq, other_dq):
                print("Found Lin_DFTB.npz with matching DM!")
                return 
            else:
                pass
        except:
            pass
        Q0, H0 = sig2mul(dm0), H_from_DFT(dm0)
        no     = dm0.shape[-1]
        dHdQ   = np.zeros((no, no, no),dtype=np.complex64)
        for i in range(no):
            Qv = Q0.copy()
            if Qv[i]+dq > 1.0:
                sgn=-1.
            else:
                sgn= 1.
            Qv[i] += dq * sgn
            res = (getH(Qv) - H0)/(dq * sgn)
            dHdQ[i,:,:] = res
        np.savez_compressed("Lin_DFTB.npz", 
                            dHdQ=dHdQ, DM0=dm0, 
                            H0=H0,  Q0=Q0, 
                            dq=dq, S=_S,
                            dm_in_ortho_basis=False)

""")
        with open(wdir+'/'+scriptname, "w") as f:
            f.write(code)
    def write_hook_spinpol(self,ArrayDir, wdir, bdir,  suffix ='', 
                           dq=0.01, Rmax = 12.5, use_orig_S=False):
        scriptname = 'dftb_spinpol'
        if len(suffix)>0:
            scriptname += '_'+suffix
        scriptname+= '.py'
        gnsc = list(self.devg.nsc)
        gnsc = [int(v) for v in gnsc]
        self.scriptname = scriptname
        self.dev.pickle(wdir+"/"+"namethatwillnotbeused")
        code = (f"""\
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
save_sk = True
getH, q0, Rmp = None, None, None
dq = {dq}
def H_from_DFT(A):
    assert 1 == 0, "ERROR: H_from_DFT in dftb.py script called with rank != 0!!! "
if rank == 0:
    import sisl
    from Zandpack.Help import TDHelper
    from pickle import load
    import numpy as np
    name = "{ArrayDir}"
    from time import time
    import os
    Dev  = load(open('namethatwillnotbeused.SiP','rb'))
    mu   = Dev.read_fermi_level_from_out()
    k    = np.array((.0, .0, .0))
    wdir = os.getcwd()
    def updateH():
        os.chdir("..")
        Dev.run_dftb_in_dir(silent= True, subprocess=True, wait=True)
        os.chdir(wdir)
    def evaluateHk():
        os.chdir("..")
        out = np.zeros((2, no_full, no_full),dtype=complex)
        out[0] = Dev.fast_dftb_hk(k = k, gamma_only = True, label="hamreal1")
        out[1] = Dev.fast_dftb_hk(k = k, gamma_only = True, label="hamreal2")
        os.chdir(wdir)
        return out
    def q2Q(q):
        Qv[:,piv] = q[:]
        return Qv
    def updateQ(Qv):
        os.chdir("..")
        Q.set_Q_spinpol(Qv)
        os.chdir(wdir)
    piv   = np.load(name+'/Arrays/pivot.npy')
    Q    = Dev.dic['dftb_charge']
    _Q0  = Q.dic['init_Q'].copy()
    Qv   = _Q0.copy()
    q0   = _Q0[:,piv]
    try:
        print("sk calculate failed, fallback to reading previously calculated one!")
        sk = np.load("DFTB+_SK.npz")["arr_0"]
    except:
        os.chdir("..")
        sk = Dev.fast_dftb_hk(k = k, label = 'overreal')
        os.chdir(wdir)
        if save_sk:
            np.savez_compressed("DFTB+_SK.npz", sk)
    no_full = sk.shape[-1]
    
    Hlp = TDHelper(name)
    _S  = Hlp.ncS
    _L  = Hlp.Lowdin
    def sigO2NO(DMlike): return _L  @ DMlike @ _L
    def sig2mul(dm_no):
        f1,f2 = 0.5, 0.5
        no  = dm_no.shape[-1]
        out = np.zeros((2, no),dtype=np.float64)
        P   = np.diagonal((dm_no @ _S + _S @ dm_no ),axis1=1, axis2=2).real
        out[0] = (P[0] + P[1])*f1
        out[1] = (P[0] - P[1])*f2
        return out
    def H_from_DFT(DMNO):
        qv = sig2mul(DMNO)
        return getH(qv)
    def getH(qv):
        updateQ(q2Q(qv))
        updateH()
        hk  = evaluateHk()
        hk -= mu*sk
        return hk[:,piv,:][:,:,piv]
    def linearize_dftb():
        dm0  = np.load(name+"/Arrays/DM_Ortho.npy")
        dm0  = sigO2NO(dm0)
        try:
            other_dm = np.load('Lin_DFTB_spinpol.npz')["DM0"]
            other_dq = np.load('Lin_DFTB_spinpol.npz')["dq"]
            if np.allclose(dm0, other_dm) and np.allclose(dq, other_dq):
                print("Found Lin_DFTB_spinpol.npz with matching DM!")
                return 
            else:
                pass
        except:
            pass
        Q0, H0 = sig2mul(dm0), H_from_DFT(dm0)
        no     = dm0.shape[-1]
        dHdQ   = np.zeros((2, no, 2, no, no),dtype=np.complex64)
        for i in range(no):
            Qv = Q0.copy()
            if Qv[0,i]+dq > 1.0:
                sgn=-1.
            else:
                sgn= 1.
            Qv[0,i] += dq * sgn
            res = (getH(Qv) - H0)/(dq * sgn)
            dHdQ[0,i,:,:,:] = res
        for i in range(no):
            Qv = Q0.copy()
            if Qv[1,i]+dq > 0.0:
                sgn=-1.
            else:
                sgn= 1.
            Qv[1,i] += dq * sgn
            res = (getH(Qv) - H0)/(dq * sgn)
            dHdQ[1,i,:,:,:] = res
        
        np.savez_compressed("Lin_DFTB_spinpol.npz", 
                             dHdQ=dHdQ, DM0=dm0, 
                             H0=H0,      Q0=Q0, 
                             dq=dq,       S=_S,
                             dm_in_ortho_basis=False)
""")
        with open(wdir+'/'+scriptname, "w") as f:
            f.write(code)

class DFTB_Lin_spinpol:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            # dHdQ in: (dH_{spin2, jo,ko} / dQ_{spin1, io} = M_{spin1 , i, spin2, jo, ko})
            if dH_use_c128:
                self.dHdQ = f["dHdQ"].transpose(2,3,4,0,1).copy().astype(np.complex128)
                self.dH_dtype = np.complex128
            else:
                self.dHdQ = f["dHdQ"].transpose(2,3,4,0,1).copy().astype(np.complex64)
                self.dH_dtype = np.complex64
            self.dm0  = f["DM0"]
            self.H0   = f["H0"]
            self.q0   = f["Q0"]
            self.dq   = f["dq"]
            self.S    = f["S"]
            self.FileNotFound = False
            self.S_ee = S_ee
            self.use_custom_mv  = use_custom_mv
            if sparse_dH: # global flag in top of file, probably true
                self.sparseH()
            assert f["dm_in_ortho_basis"] == False
        except:
            self.FileNotFound = True
    def sparseH(self):
        no           = self.dHdQ.shape[-1]
        idx_i, idx_j = np.where((np.abs(self.dHdQ)>1e-10).any(axis=(0,3,4)))
        self._idx_i  = idx_i
        self._idx_j  = idx_j
        size_before  = self.dHdQ.size + 0
        self.dHdQ    = self.dHdQ[:,idx_i, idx_j, :, :].reshape(2, len(self._idx_i), 2 * no).copy()
        self.outdH   = np.zeros((2, no, no), dtype=self.dH_dtype)
        print("Threw away the zeros of dHdQ! (sparsity: "+str(np.round(self.dHdQ.size / size_before, 5))+") ")
    
    def linearized_H(self, sigNO):
        f1,f2 = 0.5, 0.5
        no    = sigNO.shape[-1]
        q  = np.zeros((2, no),dtype=np.float64)
        P0 = (np.einsum("ij,ji -> i", sigNO[0], self.S[0]) + np.einsum("ij,ji -> i", sigNO[0], self.S[0])).real
        P1 = (np.einsum("ij,ji -> i", sigNO[1], self.S[1]) + np.einsum("ij,ji -> i", sigNO[1], self.S[1])).real
        q[0] = (P0 + P1)*f1
        q[1] = (P0 - P1)*f2
        dq = q - self.q0
        if self.use_custom_mv == False:
            _q  = (dq * self.S_ee).astype(self.dH_dtype).reshape(2 * no)
            if sparse_dH:
                dH = np.matvec(self.dHdQ, _q) # reshape the last two indices to match _q
                sparse_insert_spinpol(self._idx_i, self._idx_j, dH, self.outdH)
                return self.outdH
            dH = np.zeros((2, no, no), dtype=self.dH_dtype)
            np.matvec(self.dHdQ.reshape(2, no,no, 2 * no), _q, out = dH)
            return dH
        else:
            assert 1 == 0, "This mode is not supported right now"
            #dH[0] = Mv_3_1(self.dHdQ[0], (dq[0] * self.S_ee).astype(self.dH_dtype))
            #dH[1] = Mv_3_1(self.dHdQ[1], (dq[1] * self.S_ee).astype(self.dH_dtype))
            return dH

class DFTB_Lin:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            if dH_use_c128:
                self.dHdQ = f["dHdQ"].transpose(1,2,0).copy().astype(np.complex128)
                self.dH_dtype = np.complex128
            else:
                self.dHdQ = f["dHdQ"].transpose(1,2,0).copy().astype(np.complex64)
                self.dH_dtype = np.complex64
            self.dm0  = f["DM0"]
            self.H0   = f["H0"]
            self.q0   = f["Q0"]
            self.dq   = f["dq"]
            self.S    = f["S"]
            self.FileNotFound = False
            self.S_ee = S_ee
            self.use_custom_mv  = use_custom_mv
            if sparse_dH: # global flag in top of file, probably true
                self.sparseH()
            assert f["dm_in_ortho_basis"] == False
        except:
            self.FileNotFound = True
    def sparseH(self):
        no           = self.dHdQ.shape[0]
        # bugfix, all -> any
        idx_i, idx_j = np.where((np.abs(self.dHdQ)>1e-10).any(axis=2))
        self._idx_i  = idx_i
        self._idx_j  = idx_j
        self.dHdQ    = self.dHdQ[idx_i, idx_j, :].copy()
        self.outdH   = np.zeros((no, no), dtype=self.dH_dtype)
        print("Threw away the zeros of dHdQ! (sparsity: "+str(np.round(self.dHdQ.size / no**3, 5))+") ")
    def linearized_H(self, sigNO):
        Q = self.S @ sigNO + sigNO @ self.S
        q = np.diag(Q[0])
        dq = q - self.q0
        if self.use_custom_mv == False:
            dH =       self.dHdQ @ ((dq * self.S_ee).astype(self.dH_dtype) )
            if sparse_dH:
                sparse_insert(self._idx_i, self._idx_j, dH, self.outdH)
                return self.outdH
            return dH
        else:
            assert sparse_dH==False
            dH = Mv_3_1(self.dHdQ, (dq * self.S_ee).astype(self.dH_dtype))
            return dH
@njit
def sparse_insert(idxi, idxj, vals, out):
    n = len(idxi)
    for I in range(n):
        i, j = idxi[I], idxj[I]
        out[i,j] = vals[I]

@njit
def sparse_insert_spinpol(idxi, idxj, vals, out):
    n = len(idxi)
    for js in range(2):
        for I in range(n):
            i, j = idxi[I], idxj[I]
            out[js,i,j] = vals[js, I]

    
class Mull_Lin_NO:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            self.dHdQ = f["dHdQ"].transpose(1,2,0).copy()
            self.dm0  = f["DM0"]
            self.H0   = f["H0"]
            self.Q0   = f["Q0"]
            self.q0   = np.diag(self.Q0[0])
            self.dq   = f["dq"]
            self.S    = f["S"]
            self.FileNotFound = False
            self.S_ee = S_ee
            assert f["dm_in_ortho_basis"] == False
        except:
            self.FileNotFound = True
        
    def linearized_H(self, sigNO):
        Q = self.S @ sigNO + sigNO @ self.S
        q = np.diag(Q[0])
        dq = q - self.q0
        dH = self.dHdQ @ (dq * self.S_ee)
        return dH

class DM_Lin_O:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            self.dHdQ = f["dHdQ"].transpose(1,2,0).copy()
            self.dm0  = f["DM0"]
            self.H0   = f["H0"]
            self.dq   = f["dq"]
            self.S    = f["S"]
            self.q    = np.diag(self.dm0[0])
            self.FileNotFound = False
            self.S_ee = S_ee
            assert f["dm_in_ortho_basis"] == True
        except:
            self.FileNotFound = True
    def linearized_H(self, sigO):
        dq = np.diag(sigO[0]) - self.q
        dH = self.dHdQ @ (dq * self.S_ee)
        return dH

class DM_Lin_NO:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            self.dHdQ = f["dHdQ"].transpose(1,2,0).copy()
            self.dm0  = f["DM0"]
            self.H0   = f["H0"]
            self.dq   = f["dq"]
            self.S    = f["S"]
            self.q    = np.diag(self.dm0[0])
            self.FileNotFound = False
            self.S_ee = S_ee
            assert f["dm_in_ortho_basis"] == False
        except:
            self.FileNotFound = True
    def linearized_H(self, sigNO):
        dq = np.diag(sigNO[0]) - self.q
        dH = self.dHdQ @ (dq * self.S_ee)
        return dH


# This function improves on the memory bottleneck that dHdQ @ dQ(t)
# exhibits
@njit(fastmath=True)
def Mv_3_1(A,v):
    n1,n2,n3 = A.shape
    out = np.zeros((n1,n2),dtype=A.dtype)
    for i in range(n1):
        for j in range(n2):
            s = 0.0 + 0.0j
            for l in range(n3):
                s+= A[i,j,l] * v[l]
            out[i,j] = s
    return out

@njit
def get_elements(M, idx):
    n = out = len(idx)
    out = np.zeros(len(idx),dtype=np.complex128)
    for I in range(n):
        i,j = idx[I]
        out[I] = M[i,j]
    return out

class DM_Lin_NO_OD:
    def __init__(self, file, rank, S_ee):
        if rank != 0:
            return
        try:
            print("S_ee = " +str(S_ee))
            f = np.load(file)
            self._f = f
            self.dHdQ  = f["dHdQ"].transpose(1,2,0).copy()
            self.dm0   = f["DM0"]
            self.H0    = f["H0"]
            # self.dq   = f["dq"]
            self.idx_O = f["idx_pairs"]
            self.dq    = f["dq"]
            self.S     = f["S"]
            self.q     = get_elements(self.dm0[0], self.idx_O)
            self.FileNotFound = False
            self.S_ee = S_ee
            assert f["dm_in_ortho_basis"] == False
        except:
            self.FileNotFound = True
    def linearized_H(self, sigNO):
        dq = get_elements(sigNO[0], self.idx_O) - self.q
        dH = self.dHdQ @ (dq * self.S_ee)
        return dH

def archive_calculation(name, arc_name, keep_psi_omg_in_arc = False, clean_original = True, lossydm = False):
    os.system("cp -R "+name + " " + arc_name)
    time.sleep(2.0)
    if keep_psi_omg_in_arc == False:
        os.system("rm "+arc_name + "/last_psi.npy")
        os.system("rm "+arc_name + "/last_omg.npy")
    if clean_original:
        os.system("rm "+name+"/DM*.npy")
        os.system("rm "+name+"/DM*.npz")
        os.system("rm "+name+"/LossyDensityMatrix.npz")
        os.system("rm "+name+"/LossyDensityMatrix.npz.xz")
        os.system("rm "+name+"/LossyPI.npz")
        os.system("rm "+name+"/LossyPI.npz.xz")
        # The current removal was not added before, but the prefer_full=True default value in mpi_tools should(?) make this inconsequencial.
        os.system("rm "+name+"/Currents.npz")
        os.system("rm "+name+"/Currents.npz.xz")
        os.system("rm "+name+"/nozand*out.xz")
        os.system("rm "+name+"/current*.npy")
        os.system("rm "+name+"/times*.npy")
        os.system("rm "+name+"/Jp_*.npy")
        os.system("rm "+name+"/Jp_*.npz")
        os.system("rm "+name+"/PoleCurrents.npz")
        os.system("rm "+name+"/PoleCurrents.npz.xz")
    time.sleep(1.0)
    # File write to indicate succesful archival of the calculation, LLM suggestion.  
    with open(arc_name + "/ARCHIVE_COMPLETE.txt", "w") as f:
        f.write(datetime.datetime.now().isoformat() + "\n")

def load_object(A):
    import pickle
    return pickle.load(open(A,'rb'))
