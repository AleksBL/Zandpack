#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 25 10:54:51 2022

@author: aleksander
"""

import numpy as np
import numba
from Zandpack import k0nfig as config
from scipy.linalg.blas import zgemv
njit   = numba.njit
prange = numba.prange
assert config.NUMBA
@numba.vectorize([numba.float64(numba.complex128),numba.float32(numba.complex64)])
def abs2(x):
    return x.real**2 + x.imag**2
# Generic operations 
_MatMul   = np.matmul
_multiply = np.multiply
def MM(A, B, OUT):
    _MatMul(A, B, out = OUT)

def step_fourth(Y1, Y2, Y3, CH):
    MM(Y1.transpose(1, 2, 3,             0), CH, Y1[-1])
    MM(Y2.transpose(1, 2, 3, 4, 5,       0), CH, Y2[-1])
    MM(Y3.transpose(1, 2, 3, 4, 5, 6, 7, 0), CH, Y3[-1])

def TERR(y1, y2, y3, CT):
    M1 = y1.transpose(1, 2, 3,        0)@CT
    M2 = y2.transpose(1, 2, 3, 4, 5,    0)@CT
    M3 = y3.transpose(1, 2, 3, 4, 5, 6, 7, 0)@CT
    res = (abs2(M1).sum() + abs2(M2).sum()+abs2(M3).sum())**0.5
    return res

@njit
def make_tril_zero(A):
    n1 = A.shape[-2]
    for i in range(n1):
        for j in range(0,i):
            A[... , i,j] = 0.0

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL)
def OuterSubtraction(A,B,C ,out):
    nk,na,nx,noT = A.shape
    NA,NX,NO = B.shape[1:4]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            for cc in range(NO):
                                out[k,a,x,c,aa,xx,cc] += (A[k,a,x,c] - B[k,aa,xx,cc]) * C[k,a,x,c,aa,xx,cc]

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL)
def OuterSubtraction_and_hmult(A,B,C,out,h):
    nk,na,nx,noT = A.shape
    NA,NX,NO = B.shape[1:4]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            for cc in range(NO):
                                out[k,a,x,c,aa,xx,cc] += (A[k,a,x,c] - B[k,aa,xx,cc]) * C[k,a,x,c,aa,xx,cc]
                                out[k,a,x,c,aa,xx,cc] *= h

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL)
def OuterSubtraction_and_hmult_hard_opti(A,B,C,out,h):
    nk,na,nx,noT = A.shape
    NA,NX,NO = B.shape[1:4]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            val = A[k,a,x,0] - B[k,aa,xx,0]
                            for cc in range(NO):
                                out[k,a,x,c,aa,xx,cc] += val * C[k,a,x,c,aa,xx,cc]
                                out[k,a,x,c,aa,xx,cc] *= h

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL, fastmath=config.FASTMATH)
def OuterSubtraction_hard_opti(A,B,C,out):
    nk,na,nx,noT = A.shape
    NA,NX,NO     = B.shape[1:4]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                outer_kax = (A[k,a,x,0] - B[k,:,:,0])
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            out[k,a,x,c,aa,xx,:]+= outer_kax[aa,xx]*C[k,a,x,c,aa,xx,:]

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL, fastmath=config.FASTMATH)
def OuterSubtraction_hard_opti_V2(A,B,C,out):
    nk,na,nx,noT = A.shape
    NA,NX,NO     = B.shape[1:4]
    NO2          = C.shape[6]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                outer_kax = (A[k,a,x,0] - B[k,:,:,0])
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            tmpval = outer_kax[aa,xx]
                            for cc in range(NO2):
                                out[k,a,x,c,aa,xx,cc] += tmpval*C[k,a,x,c,aa,xx,cc]


@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL, fastmath=config.FASTMATH)
def OuterSubtraction_hard_opti_V2_Add_fpole_opti(A,B,C,out,Add, fp_loc, fp_all):
    """ Also adds the term Add under the loop, 
        and is optimized to not touch the zeros in omega
    """
    nk,na,nx,noT = A.shape
    NA,NX,NO     = B.shape[1:4]
    NO2          = C.shape[6]
    assert Add.shape == C.shape
    assert nx==len(fp_loc)
    assert NX==len(fp_all)
    for x in prange(nx):
        is_fp_loc = fp_loc[x]
        for k in range(nk):
            for a in range(na):
                outer_kax = (A[k,a,x,0] - B[k,:,:,0])
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            is_fp_all = fp_all[xx]
                            if is_fp_loc and is_fp_all:
                                pass
                            else:
                                tmpval = outer_kax[aa,xx]
                                for cc in range(NO2):
                                    out[k,a,x,c,aa,xx,cc] += tmpval*C[k,a,x,c,aa,xx,cc] + Add[k,a,x,c,aa,xx,cc]

@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL, fastmath=config.FASTMATH)
def OuterSubtraction_hard_opti_V2_NOADD_fpole_opti(A,B,C,out, fp_loc, fp_all):
    """ Also adds the term Add under the loop, 
        and is optimized to not touch the zeros in omega
    """
    nk,na,nx,noT = A.shape
    NA,NX,NO     = B.shape[1:4]
    NO2          = C.shape[6]
    assert nx==len(fp_loc)
    assert NX==len(fp_all)
    for x in prange(nx):
        is_fp_loc = fp_loc[x]
        for k in range(nk):
            for a in range(na):
                outer_kax = (A[k,a,x,0] - B[k,:,:,0])
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            is_fp_all = fp_all[xx]
                            if is_fp_loc and is_fp_all:
                                pass
                            else:
                                tmpval = outer_kax[aa,xx]
                                for cc in range(NO2):
                                    out[k,a,x,c,aa,xx,cc] += tmpval*C[k,a,x,c,aa,xx,cc]


@njit
def nullify_omg_part(A, null_idx, nlrz, i):
    """ Also adds the term Add under the loop, 
        and is optimized to not touch the zeros in omega
    """
    assert A.ndim == 8
    n1,n2,n3,n4,n5,n6,n7,n8 = A.shape
    for j in range(n2):
        for k in range(n3):
            for l in null_idx:
                for m in range(n5):
                    for n in range(n6):
                        for o in range(nlrz, n7):
                            for p in range(n8):
                                A[i,j,k,l,m,n,o,p] = 0.0

###################
###################
@njit(parallel = config.NUMBA_OUTER_SUBTRACTION_PARALLEL)
def OuterSubtractionAssign(A,B,C ,out):
    nk,na,nx,noT = A.shape
    
    NA,NX,NO = B.shape[1:4]
    for x in prange(nx):
        for k in range(nk):
            for a in range(na):
                for c in range(noT):
                    for aa in range(NA):
                        for xx in range(NX):
                            for cc in range(NO):
                                out[k,a,x,c,aa,xx,cc] = (A[k,a,x,c] - B[k,aa,xx,cc]) * C[k,a,x,c,aa,xx,cc]


@njit(fastmath =config.FASTMATH)
def hermitian_kaij2ravel(mat, out):
    no      = mat.shape[2]
    assert out.shape[2] == no*(no+1)
    count   = 0
    for i in range(no):
        for j in range(i,no):
            out[:,:,count] = mat[:,:,i,j]
            count+=1

@njit(fastmath =config.FASTMATH)
def add_ravelled_hermitian(ravel, out):
    no     = out.shape[2]
    count  = 0
    assert ravel.shape[2] == no*(no+1)
    for i in range(no):
        out[:,:,i,i] += ravel[:,:,count]
        count += 1
        for j in range(i+1,no):
            out[:,:,i,j] += ravel[:,:,count]
            out[:,:,j,i] += np.conj(ravel[:,:,count])
            count += 1




# for reworked version

def TERR2_sig(y1, CT):
    return abs2(y1.transpose(1, 2, 3,        0)@CT).sum()
def TERR2_psi(y2, CT):
    return abs2(y2.transpose(1, 2, 3, 4, 5,    0)@CT).sum()
def TERR2_omg(y3, CT):
    return abs2(y3.transpose(1, 2, 3, 4, 5, 6, 7, 0)@CT).sum()

def step_fourth_sig(Y1, CH):
    MM(Y1.transpose(1, 2, 3,             0), CH, Y1[-1])
def step_fourth_psi(Y2, CH):
    MM(Y2.transpose(1, 2, 3, 4, 5,       0), CH, Y2[-1])
def step_fourth_omg(Y3, CH):
    MM(Y3.transpose(1, 2, 3, 4, 5, 6, 7, 0), CH, Y3[-1])

def step_fourth_zgemv(Y, CH):
    # CH reallocation, very cheap. 
    CHc = np.ascontiguousarray(CH, dtype=np.complex128)
    # beta should take the value of CH[-1]
    # Here this is asserted.
    assert CH[-1] == 1.0
    n1 = Y.shape[0] - 1                    # all, except the last index.
    M  = int(np.prod(Y.shape[1:]))
    Y[-1].reshape(M)[:] = \
          zgemv(alpha=1.0, a=Y[0:n1].reshape(n1, M).T, x=CHc[:n1],
          beta=1.0, y=Y[-1].reshape(M), trans=0, overwrite_y=1)
    

def DM_other_mat_analysis(dm, Lmat):
    out = [np.zeros((dm.shape[0], 3, 3),dtype=complex)
           for l in Lmat]
    for ik in range(dm.shape[0]):
        L2  = [l[ik] for l in Lmat]
        res = DM_other_mat_analysis_inner(dm[ik], L2)
        for i in range(len(Lmat)):
            out[i][ik] = res[i]
    return out
       
def DM_other_mat_analysis_inner(dm, Lmat):
    e,v = np.linalg.eigh(dm)
    idx1 =  e >= 0.90
    idx2 = (e <  0.90)*(e>0.1)
    idx3 =  e <= 0.1
    vocc = v[:,idx1]
    vmed = v[:,idx2]
    vuoc = v[:,idx3]
    O = []
    P   = [vocc, vmed, vuoc]
    for L in Lmat:
        out = np.zeros((3, 3),dtype=complex)
        for m in range(3):
            for n in range(3):
                res = (P[m].conj().T) @ L @ P[m]
                out[m, n] =  np.trace(res)
        O.append(out)
    return O

def transform_vec_Tv(vec, T):
    for i1 in range(vec.shape[0]):
        for i2 in range(vec.shape[1]):
            for i3 in range(vec.shape[2]):
                for i4 in range(vec.shape[3]):
                    vec[i1, i2, i3, i4, :] = T[i1] @ vec[i1, i2, i3, i4, :]
def transform_vec_vT(vec, T):
    for i1 in range(vec.shape[0]):
        for i2 in range(vec.shape[1]):
            for i3 in range(vec.shape[2]):
                for i4 in range(vec.shape[3]):
                    vec[i1, i2, i3, i4, :] = vec[i1, i2, i3, i4, :] @ T[i1]



@njit(fastmath=config.FASTMATH)          # boundscheck=True while developing
def gather_A4_nb(g, out, k_idx, xi_idx, hh, tile):
    nk = k_idx.size                      # NOT g.shape[0]: g may hold more k than out
    npole = g.shape[1]
    nxi = xi_idx.size
    Ti, Tp = tile.shape
    for k in range(nk):
        kk = k_idx[k]                    # hoisted: one scalar load per k
        for i0 in range(0, nxi, Ti):
            i1 = min(i0 + Ti, nxi)
            for p0 in range(0, npole, Tp):
                p1 = min(p0 + Tp, npole)
                for p in range(p0, p1):
                    for i in range(i0, i1):
                        tile[i - i0, p - p0] = g[kk, p, xi_idx[i]]
                for i in range(i0, i1):
                    for p in range(p0, p1):
                        out[k, i, p] = hh * tile[i - i0, p - p0]