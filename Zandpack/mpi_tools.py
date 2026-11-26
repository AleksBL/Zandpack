import numpy as np
import os
import re
import numba as nb
from tqdm import tqdm
from Zandpack.Loader import flexload
from Zandpack.td_constants import hbar
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_simpson
import lzma, io

ld = os.listdir

def atoi(text):
    return int(text) if text.isdigit() else text

def natural_keys(text):
    return [ atoi(c) for c in re.split('(\d+)',text) ]

def combine_currents(dirs, n=2, prefer_full=True, currents_arc=False):
    """ 
        dirs :  the *_save directory/ies where a Zand calculation has been done
        n    : number of electrodes
        
        Like combine_dm, this function can read the currents from the
        compressed Currents.npz / Currents.npz.xz archive written by the
        compress_currents cmdtool. If the raw current_* chunk files are
        still present they take precedence (prefer_full=True). Set
        prefer_full=False to force reading of the archive. If
        currents_arc=True, the raw np.load archive handle is returned
        instead of (t, [J_0, J_1, ...]).
    """
    C = [[] for i in range(n)]
    T = []
    count = 0
    for d in dirs:
        f = ld(d)
        if "Currents.npz.xz" in f:
            with lzma.open(d+"/"+"Currents.npz.xz", "rb") as f:
                arc = np.load(io.BytesIO(f.read()))
        elif "Currents.npz" in f:
            arc = np.load(d+"/"+"Currents.npz")
        else:
            arc = None
        f = ld(d)
        f = [v for v in f if 'current_' in v]
        if len(f)>0 and prefer_full:
            pass
        else:
            if currents_arc:
                return arc
            t  = arc["t"]
            JJ = [arc["J_"+str(i)] for i in range(n)]
            return t, JJ
        
        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if 'times' in v]
        tf.sort(key=natural_keys)
        for ff in f:
            vals = ff.split('_')
            if len(vals)==2:
                pass
            else:
                L     = int(vals[1])
                #_Jt = np.load(d+'/'+ff)
                _Jt = flexload(d+'/'+ff)
                C[L] += [_Jt]
        
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
        count += 1
    CC  =  [np.vstack(C[i]) for i in range(n)]
    T   =   np.hstack(T)[:-count]
    return T, CC

def combine_pole_currents(dirs, n=2, prefer_full=True, pole_arc=False):
    """ 
        dirs :  the *_save directory/ies where a Zand calculation has been done
        n    : number of electrodes

        Like combine_currents, but for the pole resolved currents, which are
        written as Jp_<lead>_<step> when save_pole_currents=True in Initial.py.

        The chunks carry one axis more than the currents: Jp_k[t, ik, x], where
        the last axis runs over the Ntot = N_L + 2*N_F contour poles (not over
        the lead eigenvalues and not the x-axis of the omega matrices). The
        scaling is the same as for current_<lead>, so Jp_k.sum(axis=2)
        reproduces current_<lead>.

        The chunks may be plain .npy or savez_compressed .npz, both are read
        through flexload. If they have been packed into PoleCurrents.npz or
        PoleCurrents.npz.xz by the compress_pole_currents cmdtool, they are read
        from there instead. Raw chunks take precedence (prefer_full=True); set
        prefer_full=False to force the archive. If pole_arc=True, the raw
        np.load archive handle is returned instead of (t, [Jp_0, Jp_1, ...]).

        The time axis is taken from the times* chunks when they are still
        present. compress_currents deletes those and may run before
        compress_pole_currents, so otherwise the 't' array of Currents.npz[.xz]
        or PoleCurrents.npz[.xz] is used.
    """
    C = [[] for i in range(n)]
    T = []
    for d in dirs:
        f = ld(d)
        if "PoleCurrents.npz.xz" in f:
            with lzma.open(d+"/"+"PoleCurrents.npz.xz", "rb") as fh:
                arc = np.load(io.BytesIO(fh.read()))
        elif "PoleCurrents.npz" in f:
            arc = np.load(d+"/PoleCurrents.npz")
        else:
            arc = None
        f = ld(d)
        f = [v for v in f if v[0:3] == "Jp_"]
        if len(f)>0 and prefer_full:
            pass
        else:
            assert arc is not None, ("No Jp_* chunks and no PoleCurrents.npz[.xz] "
                                     "in " + str(d) +
                                     " (is save_pole_currents=True in Initial.py?)")
            if pole_arc:
                return arc
            return arc["t"], [arc["Jp_"+str(i)] for i in range(n)]

        f.sort(key=natural_keys)
        _n0 = len(C[0])
        for ff in f:
            L     = int(ff.split('_')[1])
            C[L] += [flexload(d+'/'+ff)]
        _n_dir = sum(c.shape[0] for c in C[0][_n0:])  # saved steps in this dir

        tf = [v for v in ld(d) if 'times' in v]
        if len(tf) > 0:
            tf.sort(key=natural_keys)
            _t_dir = np.hstack([np.load(d+'/'+ff) for ff in tf])
            # Each directory contributes one surplus times entry (the state
            # before its first saved step); drop it only when it is there.
            if len(_t_dir) - _n_dir == 1:
                _t_dir = _t_dir[:-1]
        else:
            # times* may already be archived: compress_currents deletes them and
            # is free to run before this tool. The time axis is the same for the
            # currents and for the pole currents, so reuse any archive with a
            # 't' array.
            for _name in ("Currents.npz.xz", "Currents.npz",
                          "PoleCurrents.npz.xz", "PoleCurrents.npz"):
                if _name in ld(d):
                    if _name[-3:] == ".xz":
                        with lzma.open(d+"/"+_name, "rb") as fh:
                            _t_dir = np.load(io.BytesIO(fh.read()))["t"]
                    else:
                        _t_dir = np.load(d+"/"+_name)["t"]
                    break
            else:
                assert 1 == 0, ("No times* chunks and no archive with a 't' "
                                "array in " + str(d) + ": run "
                                "compress_pole_currents before "
                                "compress_currents, or keep the times* files")
        T += [_t_dir]
    NK, NX = C[0][0].shape[1:]  # (n_t, NK, NX) chunks
    for i in range(n):
        for c in C[i]:
            assert c.shape[1:] == (NK, NX), ("Inconsistent Jp_* chunk shape: "
                                             + str(c.shape) + " vs " + str((NK, NX)))
    CC  =  [np.vstack(C[i]) for i in range(n)]
    T   =   np.hstack(T)
    assert len(T) == len(CC[0]), ("Time axis has " + str(len(T)) + " entries "
                                  "but the pole currents have " + str(len(CC[0])))
    return T, CC

def combine_currents_old(dirs, n=2):
    """ 
        dirs :  the *_save directory/ies where a Zand calculation has been done
        n    : number of electrodes
        
    """
    C = [[] for i in range(n)]
    T = []
    count = 0
    for d in dirs:
        f = ld(d)
        f = [v for v in f if 'current_' in v]
        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if 'times' in v]
        tf.sort(key=natural_keys)
        for ff in f:
            vals = ff.split('_')
            if len(vals)==2:
                pass
            else:
                L     = int(vals[1])
                #_Jt = np.load(d+'/'+ff)
                _Jt = flexload(d+'/'+ff)
                C[L] += [_Jt]
        
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
        count += 1
    CC  =  [np.vstack(C[i]) for i in range(n)]
    T   =   np.hstack(T)[:-count]
    return T, CC

def rectified_charge(dirs, n = 2, wgts =[0.5, -0.5], idx = 0):
    res = []
    for d in dirs:
        t,j = combine_currents([d])
        Jt  = np.zeros(len(t))
        for k in range(n):
            Jt += wgts[k] * j[k][:, idx]
        res.append([t[1:].copy(), cumulative_simpson(Jt, x = t)])
    return res

def combine_dm(dirs, times_label = 'DMt', insert_tril= False, split = None, split_rank = None, 
               prefer_lossy_dm = True, lossy_dm_arc=False, prefer_full=True):
    """
    like combine_currents, but for the density matrix instead.
    """

    DM = []
    T  = []
    count = 0
    
    for d in dirs:
        f = ld(d)
        if "LossyDensityMatrix.npz.xz" in f:
            with lzma.open(d+"/"+"LossyDensityMatrix.npz.xz", "rb") as f:
                arc = np.load(io.BytesIO(f.read()))
        elif "LossyDensityMatrix.npz" in f:
            arc = np.load(d+"/"+"LossyDensityMatrix.npz")
        else:
            arc = None
        f = ld(d)
        f = [v for v in f if 'DM' in v and 'DMt' not in v]
        if len(f)>0 and prefer_full:
            pass
        else:
            if lossy_dm_arc:
                return arc
            dm = arc["dm"].transpose(3,0,1,2).copy()
            if insert_tril:
                herm_insert_tril(dm)
            return arc["tdm"], dm
        
        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if times_label in v]
        tf.sort(key=natural_keys)
        if split is not None and split_rank is not None:
            assert split < len(f)
            idx = np.arange(len(f))
            idx = np.array_split(idx, split)[split_rank]
            f = [f[i] for i in idx]
            tf= [tf[i] for i in idx]
        for ff in f:
            _dm = flexload(d+'/'+ff)
            if insert_tril:
                herm_insert_tril(_dm)
            DM += [_dm]
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
        count += 1
    DM  =  np.vstack(DM)
    T   =   np.hstack(T)#[:-count]
    return T, DM

@nb.njit
def herm_insert_tril(A):
    n1,n2 = A.shape[-2:]
    for i in range(n1):
        for j in range(0,i):
            A[..., i,j] = np.conj(A[..., j,i])

def combine_pi(dirs, times_label = 'DMt', prefer_full = True):
    """
    like combine_currents, but for the PI matrix instead.

    Reads the raw PIa* chunks when they are present (prefer_full=True) and
    falls back to the LossyPI.npz / LossyPI.npz.xz archive written by the
    lossypi cmdtool otherwise. Set prefer_full=False to force the archive.
    The chunks may be plain .npy or savez_compressed .npz, both are read
    through flexload.

    The archive path returns after the first directory, like combine_dm.
    """

    DM = []
    T  = []
    count = 0
    
    for d in dirs:
        f = ld(d)
        f = [v for v in f if 'PIa' in v]
        if len(f) > 0 and prefer_full:
            pass
        else:
            if "LossyPI.npz.xz" in ld(d):
                with lzma.open(d+"/LossyPI.npz.xz", "rb") as fh:
                    arc = np.load(io.BytesIO(fh.read()))
            elif "LossyPI.npz" in ld(d):
                arc = np.load(d+"/LossyPI.npz")
            else:
                assert 1 == 0, ("No PIa* chunks and no LossyPI.npz[.xz] in "
                                + str(d))
            return arc["tpi"], arc["pi"].transpose(4,0,1,2,3).copy()

        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if times_label in v]
        tf.sort(key=natural_keys)
        for ff in f:
            DM += [flexload(d+'/'+ff)]
        
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
        count += 1
    DM  =   np.vstack(DM)
    T   =   np.hstack(T)
    # PI has no value at the final time of the run, so the DMt axis carries
    # one surplus entry per directory. Drop it, but only when it is really
    # there: with n_dm_compress > 1 the stride can already have absorbed it.
    if len(T) - len(DM) == count:
        T = T[:-count]
    return T, DM

def closest_dm(times, Dir, dt_avg, times_label = 'DMt'):
    DM = []
    T  = []
    f = ld(Dir)
    f = [v for v in f if 'DM' in v and 'DMt' not in v]
    f.sort(key=natural_keys)
    tf = [v for v in ld(Dir) if times_label in v]
    
    tf.sort(key=natural_keys)
    bidx = []
    
    for i,ff in enumerate(tf):
        _t  = np.load(Dir+'/'+ff)
        bidx += [i]*len(_t)
        T    += [_t]
    
    indices = []
    globT   = np.hstack(T)
    dTt     = np.array([np.abs(globT - ti).min() for ti in times])
    for j,_t in enumerate(times):
        indices += [ [ [], [] ] ]
        for i, td in enumerate(T):
            dt  = np.abs(td - _t)
            if dt_avg > 0:
                idx = np.where(dt < dt_avg)[0]
            else:
                idx = np.where(dt == dTt[j])[0]
            if len(idx) > 0:
                indices[j][0] += [i]
                indices[j][1] += [idx]
                
    for info in indices:
        _DM = []
        for ib, b in enumerate(info[0]):
            _dm = np.load(Dir + '/' + f[b])[info[1][ib]]
            _DM += [_dm]
        DM += [np.average(np.vstack(_DM), axis = 0)]
    DM = np.array(DM)
    return DM

# def occupation_number(dirs, times_label = 'DMt'):
#     from tqdm import tqdm
#     N = []
#     T = []
#     for d in dirs:
#         f = ld(d)
#         f = [v for v in f if 'DM' in v and 'DMt' not in v]
#         f.sort(key=natural_keys)
#         tf = [v for v in ld(d) if times_label in v]
#         tf.sort(key=natural_keys)
#         for ff in tqdm(f):
#             _dm = np.load(d+'/'+ff)
#             N  += [np.trace(_dm,axis1 = 2,axis2=3)]
#         for ff in tf:
#             T+=[np.load(d+'/'+ff)]
#     N   =  np.vstack(N)
#     T   =   np.hstack(T)
#     return T, N

def occupation_number(dirs, times_label = "DMt", insert_tril = False, S = None, splitN = None, X = None):
    """
    splitN is here to make it possible to split the DM loading into #splitN chunks
    thereby saving memory.
    S if given should be the overlap matrix to properly account for 
    a device overlap.
    if you have put dm_triu_only in the TDcalculation, set insert_tril=True
    if you give X, then you will be calculating the expectation value of X 
    during the time-dependent calculation, as if the central region was an isolated 
    molecule (which is strictly speaking wrong).
    """
    if splitN is None:
        t,dm = combine_dm(dirs, times_label = times_label, insert_tril = insert_tril)
        if X is not None:
            for i in range(dm.shape[0]):
                dm[i] = dm[i] @ X
        if S is None:
            return t, np.trace(dm, axis1=2, axis2=3)
        else:
            for i in range(dm.shape[0]):
                dm[i] = dm[i] * S
            return t, np.sum(dm, axis=(2,3))
            #return t, np.sum(dm * S[None, :,:,:],axis=(2,3))
    else:
        ct = []
        cN = []
        for i in range(splitN):
            t,dm = combine_dm(dirs, times_label = times_label, 
                                    insert_tril = insert_tril, 
                                    split       = splitN, 
                                    split_rank  = i )
            ct += [t]
            if X is not None:
                dm = dm @ X
            if S is None:
                cN += [np.trace(dm,axis1=2,axis2=3)]
            else:
                cN += [np.sum(dm * S[None,:,:,:], axis=(2,3))]
        return np.hstack(ct), np.vstack(cN)

def read_all_currents(Direc, name, n=2):
    F = find_matches(os.listdir(Direc), name)
    out = {}
    for f in F:
        try:
            out[f]=combine_currents([Direc + f], n=n)
        except:
            print("Failed to read currents in " + Direc + f)
    return out

def eval_all(Direc, name, X=None,  times_label = "DMt", insert_tril = False, S = None, splitN = None):
    F = find_matches(os.listdir(Direc), name)
    out = {}
    for f in F:
        try:
            out[f] = occupation_number([Direc + f], times_label=times_label ,insert_tril=insert_tril, 
                                       S=S, splitN=splitN, X=X)
        except:
            print("Failed on " + Direc + f)
    return out

def find_matches(L, name):
    return [fi for fi in L if name in fi]

def partial_charges(dirs, times_label = 'DMt', Transform=None):
    from tqdm import tqdm
    Ni= []
    T = []
    M = Transform
    for d in dirs:
        f = ld(d)
        f = [v for v in f if 'DM' in v and 'DMt' not in v]
        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if times_label in v]
        tf.sort(key=natural_keys)
        
        for ff in tqdm(f):
            _dm = np.load(d+'/'+ff)
            idx = np.arange(_dm.shape[-1])
            if M is not None:
                Ni  += [(M@_dm@M)[..., idx, idx]]
            else:
                Ni  += [_dm[..., idx, idx]]
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
    Ni  =  np.vstack(Ni)
    T   =  np.hstack(T)
    return T, Ni

def rolling_minmax(x,y,W):
    res = np.zeros((len(x), 2), dtype=y.dtype)
    for i in range(len(x)):
        xi   = x[i]
        dt   = np.abs(x-xi)
        idx  = np.where(dt<W)[0]
        Ymin = y[idx].min()
        Ymax = y[idx].max()
        res[i,:] = Ymin, Ymax
    return res

def interp_and_fft(x,y,N, x0= None, x1 = None, fact= None, eV=False):
    if x0 is not None and x1 is not None and fact is not None:
        idx = np.where((x>x0)*(x<x1))[0]
        N =  fact * len(idx)
        xx = np.linspace(x[idx].min(), x[idx].max(),N)
        f  = interp1d(x,y)
        yy = f(xx)
        yy = np.pad(yy,(N//2, N//2))
        dx = xx[1] - xx[0]
    else:
        xx = np.linspace(x.min(), x.max(), N)
        f  = interp1d(x,y)
        yy = f(xx)
        yy = np.pad(yy,(N//2, N//2))
        dx = xx[1] - xx[0]
    if eV:
        S = 2 * np.pi * hbar
    else:
        S = 1.0
    return np.fft.rfft(yy), S*np.fft.rfftfreq(2*N, dx)
def interp_and_fft_complex(x,y,N, eV = False):
    if eV:
        S = 2 * np.pi * hbar
    else:
        S = 1.0
    xx = np.linspace(x.min(), x.max(), N)
    fr  = interp1d(x,y.real)
    fi  = interp1d(x,y.imag)
    yy = fr(xx) + 1j * fi(xx)
    yy = np.pad(yy,(N//2, N//2))
    dx = xx[1] - xx[0]
    return np.fft.fft(yy), S*np.fft.fftfreq(2 * N, dx)

def get_J_fft(Dir, w, t0=-10, t1=50,fact=4,n_elec = 2, signal = None):
    """ w: 1D or 2D array, matching n_elec and nk,
        signal: tuple (t, sig) to override the reading of the current.
    """
    t,j = combine_currents([Dir], n=n_elec)
    W = np.array(w)
    if signal is None:
        if W.ndim == 1:
            J = np.array(j)
            S = (J.transpose(1,2,0)@W).sum(axis=1)
        if W.ndim == 2:
            S = np.zeros(len(t), dtype=complex)
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    S += j[i][:,j]*W[i,j]
    else:
        t,S = signal
    return interp_and_fft(t, S, -1, x0=t0, x1=t1, fact=fact)

def spectr_gaussian(t, tc, s, A, t0=-10.0, t1 = 50.0, fact=4, eV= False):
    y = A*np.array([np.exp(-((t[i] - tc)/s)**2) for i in range(len(t))] )
    idx = np.where((t>t0)*(t<t1))[0]
    N =  fact * len(idx)
    xx = np.linspace(t[idx].min(), t[idx].max(),N)
    f  = interp1d(t,y)
    yy = f(xx)
    yy = np.pad(yy,(N//2, N//2))
    dx = xx[1] - xx[0]
    if eV:
        S = 2 * np.pi * hbar
    else:
        S = 1.0

    return np.fft.rfft(yy), S*np.fft.rfftfreq(2*N, dx)

    


#def compute_neumann_entropy(dirs,times_label = 'DMt'):
#    S = []
#    T = []
#    for d in dirs:
#        f = ld(d)
#        f = [v for v in f if 'DM' in v and 'DMt' not in v]
#        f.sort(key=natural_keys)
#        tf = [v for v in ld(d) if times_label in v]
#        tf.sort(key=natural_keys)
#        for ff in tqdm(f):
#            _dm = np.load(d+'/'+ff)
#            e,v = np.linalg.eigh(_dm)
#            S += [-(e*np.log(e)).sum(axis=2)]
#        
#        for ff in tf:
#            T+=[np.load(d+'/'+ff)]
#    S = np.vstack(S)
#    T = np.hstack(T)
#    return T,S


def galperin_entropy_old(dm, eigtol=-1e-4):
    e1,v1 = np.linalg.eigh(dm)
    #filter
    if e1.min()<0:
        print('Warning: DM has <0 eigenvalues')
        if e1.min()<eigtol:
            print('Error: DM eigenvalues too negative!')
            assert 1==0
        e1[e1<1e-15]=1e-15
    sig  = v1@(e1[..., None]*v1.transpose(0,1,3,2).conj())
    sigG = np.eye(sig.shape[-1]) - sig
    e2   =  np.linalg.eigvalsh(sigG)
    S = -(e1*np.log(e1)).sum(axis=-1)-(e2*np.log(e2)).sum(axis=-1)
    return S

def galperin_entropy(dm, eigtol=-1e-4):
    e1 = np.linalg.eigvalsh(dm)
    # Filter
    if e1.min()<0:
        print('Warning: DM has <0 eigenvalues')
        if e1.min()<eigtol:
            print('Error: DM eigenvalues too negative!')
            assert 1==0
    e1[e1<1e-15]         = 1e-15
    e1[e1>(1.0 - 1e-7)] = 1.0 - 1e-7
    e2 = 1-e1
    S = -(e1*np.log(e1)).sum(axis=-1)-(e2*np.log(e2)).sum(axis=-1)
    #print(e1.min(), e1.max())
    #print(e2.min(), e2.max())
    return S

def mutual_information(dm, parts, eigtol = -1e-4, return_S=False):
    Sf = galperin_entropy(dm, eigtol=eigtol)
    MI = np.zeros(Sf.shape)
    for p in parts:
        inds = np.array(p)
        MI += galperin_entropy(dm[..., inds[:, None], inds[None,:]], eigtol=eigtol)
    MI -= Sf
    if return_S:
        return MI, Sf
    return MI


def compute_neumann_entropy(dirs,times_label = 'DMt'):
    S = []
    T = []
    for d in dirs:
        f = ld(d)
        f = [v for v in f if 'DM' in v and 'DMt' not in v]
        f.sort(key=natural_keys)
        tf = [v for v in ld(d) if times_label in v]
        tf.sort(key=natural_keys)
        for ff in tqdm(f):
            _dm = np.load(d+'/'+ff)
            e,v = np.linalg.eigh(_dm)
            S += [-(e*np.log(e)).sum(axis=2)]
        
        for ff in tf:
            T+=[np.load(d+'/'+ff)]
    S = np.vstack(S)
    T = np.hstack(T)
    return T,S
def trim_DM_dir(Dir, n, base_len = 50, dtype = np.complex64):
    files = os.listdir(Dir)
    for f in files:
        if 'DM' in f:
            dm_load = np.load(Dir+'/'+f)
            if len(dm_load)<base_len:
                pass
            else:
                np.save(Dir+'/'+f, dm_load[::n].astype(dtype))

def Project_DM_on_QPfile(DMdir, QPf, ik = 0, n = 1, times_label = 'DMt'):
    EQP, tQP, vQP, iSE = filter_duplicates(QPf)
    f = ld(DMdir)
    f = [v for v in f if 'DM' in v and 'DMt' not in v]
    f.sort(key=natural_keys)
    tf = [v for v in ld(DMdir) if times_label in v]
    tf.sort(key=natural_keys)
    
    Container = []
    
    for i in range(len(f)):
        DMt = np.load(DMdir+'/'+ f[i])[:,ik].copy().astype(np.complex128)
        t   = np.load(DMdir+'/'+tf[i])[::n]
        if len(DMt)!=len(t): t = t[:-1]
        Container += subrutine_Project_DM(t, DMt, tQP, vQP, EQP, iSE)
        
    return np.array(Container)

@nb.njit
def subrutine_Project_DM(t, DM, tQP, vecs, Ev, iSE):
    #dt = np.abs(t - tQP)
    container = [np.zeros(4)] # Container list object of real[(3,)]
    arr3      = np.zeros(4)   # arr3 is gonna take the values and get copied
    
    for i in range(len(t)):
        ti,dm_i = t[i], DM[i]
        dt      = np.abs(ti - tQP)            #Find closest QP states
        J       = np.where(dt == dt.min())[0]
        for j in J:
            e,v,ise = Ev[j], vecs[j], iSE[j]
            arr3[0] = ti.real
            arr3[1] = e.real
            arr3[2] = np.real(v.conj().dot(dm_i).dot(v))
            arr3[3] = np.abs(ise)
            container += [arr3.copy()]
    
    return container[1:]



def load_QP(qpfile):
    if '.npz' not in qpfile:
        qpfile = qpfile+'.npz'
    QP = np.load(qpfile)
    return QP

def QP_Bands(qpfile):
    QP = load_QP(qpfile)
    Es = get_last_QP_energy(QP['Evec'])
    Es = Es[QP['Conv']>0]
    ts = QP['t'][QP['Conv']>0]
    return ts, Es


def filter_duplicates(qpfile, etol = 5e-5, dottol=0.99):
    QP = load_QP(qpfile)
    idx= QP['Conv']>0
    Es =  get_last_QP_energy(QP['Evec'][idx])
    ts  = QP['t'][idx]
    vecs= QP['vec'][idx]
    iSE = get_last_QP_energy(QP['iSE'][idx])
    
    return _Filter_duplicates(Es, ts, vecs, iSE, etol, dottol)

@nb.njit
def get_last_QP_energy(Evec):
    ncalc, itmax = Evec.shape
    out   = np.zeros((ncalc), dtype = np.complex128)
    for i in range(ncalc):
        for j in range(itmax-1,-1,-1):
            if np.isnan(Evec[i,j]) == False:
                out[i] = Evec[i,j]
                break
    return out

@nb.njit
def _Filter_duplicates(Es, ts, vecs, iSE, etol, dottol):
    dup = np.zeros(len(Es))
    ns  = len(Es)
    for i in range(ns):
        Ei = Es[i]
        ti = ts[i]
        vic= vecs[i].conj()
        for j in range(i+1,ns):
            Ej = Es[j]
            tj = ts[j]
            vj = vecs[j]
            if abs(ti - tj)<1e-10:
                if abs(Ei - Ej)<etol and abs((vic.dot(vj)))>dottol:
                    dup[j] = 1
    return Es[dup<1],ts[dup<1], vecs[dup<1], iSE[dup<1]



# See siesta_python, cmdtools
# @nb.njit
# def CoulombPot(ri, rj, frontfac, lower = 0.1):
#     # 1/r potential
#     dij = np.linalg.norm(ri-rj)
#     if dij>lower:
#         return frontfac / dij
#     else:
#         return Pot_singhandle((ri+rj)/2, 0.2)

# @nb.njit
# def Pot_singhandle(Ri,dR):
#     # Dummy singularity handler
#     return 4 * np.pi * dR

# @nb.njit
# def Coulomb_integrals(S, R, Pot, stol=1e-3, frontfac = 0.25):
#     IJKL = [np.array([-1,-1,-1,-1])]
#     V  = [0.0]
#     no = S.shape[0]
#     for i in range(no):
#         for l in range(no):
#             if abs(S[i,l])>stol:
#                 Ril = (R[i] + R[l])/2
#                 for j in range(no):
#                     for k in range(no):
#                         if abs(S[j,k])>stol:
#                             Rjk = (R[j] + R[k])/2
#                             IJKL += [np.array([i,j,k,l])]
#                             V    += [Pot(Ril, Rjk, frontfac)]
#     return IJKL, V





