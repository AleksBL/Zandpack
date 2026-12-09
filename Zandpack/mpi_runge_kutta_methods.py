#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb 19 20:16:48 2022

@author: aleksander

A is the fractional sampling positions
B is the Butcher table
CH the new guess of the solution y(ti)
CT is the vector giving the error
The format assumes an array where the function evaluations are sorted as

Arr_sampling = [k1,k2,..., k_{RK_N, y0]


"""

import numpy as np
import os
from Zandpack.k0nfig import RK_Method

try:
    # RK_Method = RK45, RK78, DOP54, cash-karp, BS5
    RK_Method = os.environ['RK_method']
except:
    pass

if RK_Method == 'RK45':
    # Ref: Wikipedia Runge-kutta-fehlberg
    RK_N = 6 # Steps
    A = np.array([0, 1/4, 3/8, 12/13, 1, 1/2])
    B = np.array([[np.nan   ,      np.nan,    np.nan ,    np.nan, np.nan, np.nan, 1],
                  [1/4      ,      np.nan,    np.nan ,    np.nan, np.nan, np.nan, 1],
                  [3/32     ,      9/32  ,    np.nan ,    np.nan, np.nan, np.nan, 1],
                  [1932/2197, -7200/2197 , 7296/2197 ,    np.nan, np.nan, np.nan, 1],
                  [439/216  , -8         , 3680/513  , -845/4104, np.nan, np.nan, 1],
                  [-8/27    , 2          , -3544/2565, 1859/4104, -11/40, np.nan, 1]
                  ]
                  )
    
    C  = np.array([25/216, 0, 1408 / 2565 , 2197 / 4104, -1/5, np.nan     ])
    CH = np.array([16/135, 0, 6656 /12825 , 28561/56430, -9/50 , 2/55,  1 ])
    CT = np.array([1/360 , 0, -128/4275   , -2197/75240,  1/50 , 2/55     ])
    
    idxholder    = {0:None,
                    1:[0,6],
                    2:[0,1,6],
                    3:[0,1,2,6],
                    4:[0,1,2,3,6],
                    5:[0,1,2,3,4,6],
                    }
    def hnew_func(h, TE,eps): 
        return 0.9 * h * (eps / TE) ** 0.2
    

if RK_Method == 'RK78':
    
    # Fehlberg 7/8 method from NASA
    # REF: Fehlberg, Erwin. "Classical fifth-and seventh-order Runge-Kutta formulas with stepsize control." Computing 4 (1969): 93-106.
    # Also see https://github.com/aerospaceresearch/orbitdeterminator/blob/master/orbitdeterminator/util/rkf78.py
    
    RK_N = 13
    arr = np.array
    
    A   = arr([0., 2/27, 1/9, 1/6, 5/12, 1/2, 5/6, 1/6, 2/3, 1/3, 1, 0, 1])
    #          1       2       3       4       5       6       7       8       9       10      11      12     13
    B   = np.zeros((13,14)) * np.nan
    B[1,0]     = 2/27
    B[2,0:2]   = 1/36,          1/12
    B[3,0:3]   = 1/24,          0, 1/8
    B[4,0:4]   = 5/12,          0, -25/16,   25/16
    B[5,0:5]   = 1/20   ,       0, 0,        1/4,           1/5
    B[6,0:6]   = -25/108,       0, 0,        125/108    ,  -65/27,           125/54
    B[7,0:7]   = 31/300,        0, 0,        0          ,   61/225        , -2/9        ,   13/900
    B[8,0:8]   = 2.0,           0, 0,       -53/6,          704/45        , -107/9      ,   67/90,          3.0
    B[9,0:9]   = -91/108,       0, 0,        23/108     ,  -976/135       ,  311/54     ,  -19/60,          17/6,     -1/12
    B[10,0:10] = 2383/4100,     0, 0,       -341/164    ,   4496/1025     , -301/82     ,   2133/4100,      45/82,     45/164,      18/41
    B[11,0:11] = 3/205,         0, 0,        0          ,      0          , -6/41       ,  -3/205,         -3/41,      3/41,        6/41,        0
    B[12,0:12] = -1777/4100,    0, 0,       -341/164    ,   4496/1025     , -289/82     ,   2193/4100,      51/82,     33/164,      12/41  ,     0,  1.0
    B[1:,  13] = 1 
    # CT error, CH is new guess
    CT         = (41/840) * arr([1, 0, 0, 0, 0, 0, 0, 0,0,0,1,-1, -1])
    CH         =            arr([0, 0, 0, 0, 0, 34/105, 9/35, 9/35, 9/280, 9/280, 0, 41/840, 41/840, 1])
    
    idxholder    = {0:'jjj',
                    1: [0,13],
                    2: [0,1,13],
                    3: [0,  2,13],
                    4: [0,  2,3,13],
                    5: [0,    3,4,13],
                    6: [0,    3,4,5,13],
                    7: [0,      4,5,6,13],
                    8: [0,    3,4,5,6,7,13],
                    9: [0,    3,4,5,6,7,8,13],
                    10:[0,    3,4,5,6,7,8,9,13],
                    11:[0,        5,6,7,8,9,10,13], 
                    12:[0,    3,4,5,6,7,8,9,10,11,13]
                   }
    
    def hnew_func(h, TE, eps):
        fact = 0.9 * (eps / TE) ** (1 / 8)
        fact = max(fact, 0.125)
        fact = min(fact,4.0)
        return h * fact
    
if RK_Method == 'DOP54':
    # https://en.wikipedia.org/wiki/Dormand%E2%80%93Prince_method
    
    RK_N  = 7
    V = np.zeros((7,8))*np.nan
    V[0,0]   = 0
    V[1,0:2] = 1/5,  1/5
    V[2,0:3] = 3/10, 3/40,       9/40
    V[3,0:4] = 4/5,  44/45,     -56/15,      32/9
    V[4,0:5] = 8/9,  19372/6561,-25360/2187, 64448/6561, -212/729
    V[5,0:6] = 1,    9017/3168, -355/33,     46732/5247,  49/176,   -5103/18656
    V[6,0:7] = 1,    35/384,     0,          500/1113,   125/192,    -2187/6784, 11/84
    
    b5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0 ])
    b4 = np.array([5179/57600,0,7571/16695,393/640, -92097/339200, 187/2100, 1/40])
    A  = V[:,0].copy()
    B  = V[:,1:].copy()
    B  = np.zeros((7,8))
    B[:,:7]  = V[:,1:]
    B[1:, 7] = 1.0
    CT       = b5-b4
    CH       = b5.copy()
    CH       = np.hstack((CH, np.array([1.])))
    idxholder    = {0:'useless string',
                    1:[0,7],
                    2:[0,1,7],
                    3:[0,1,2,7],
                    4:[0,1,2,3,7],
                    5:[0,1,2,3,4,7],
                    6:[0,1,2,3,4,5,7]}
    def hnew_func(h, TE, eps): 
        return 0.9 * h * ((eps / TE) ** 0.2)
    
    
if RK_Method=='cash-karp':
    # https://www.wikiwand.com/en/Cash%E2%80%93Karp_method
    RK_N = 6
    A    = np.array([.0, 1/5, 3/10, 3/5, 1, 7/8])
    B    = np.array([[np.nan    ,      np.nan,    np.nan ,    np.nan   , np.nan  , np.nan, 1],
                     [1/5       ,      np.nan,    np.nan ,    np.nan   , np.nan  , np.nan, 1],
                     [3/40      ,      9/40  ,    np.nan ,    np.nan   , np.nan  , np.nan, 1],
                     [3/10      ,     -9/10  ,      6/5  ,    np.nan   , np.nan  , np.nan, 1],
                     [-11/54    ,      5/2   ,    -70/27 ,    35/27    , np.nan  , np.nan, 1],
                     [1631/55296,    175/512 , 575/13824 , 44274/110592, 253/4096, np.nan, 1]
                     ]
                    )
    b5 = np.array([37/378    , 0,   250/621  ,  125/594,    0,          512/1771])
    b4 = np.array([2825/27648, 0, 18575/48384, 13525/55296, 277/14336,  1/4])
    
    CT           = b5-b4
    CH           = b5.copy()
    CH           = np.hstack((CH, np.array([1.])))
    idxholder    = {0:None,
                    1:[0,6],
                    2:[0,1,6],
                    3:[0,1,2,6],
                    4:[0,1,2,3,6],
                    5:[0,1,2,3,4,6],
                    }
    
    def hnew_func(h, TE,eps): 
        return 0.9 * h * (eps / TE) ** 0.2
if RK_Method == 'BS5':
    # Bogacki-Shampine 5(4) pair (RKSUITE coefficients), 8 stages (7 + FSAL stage).
    # Ref: P. Bogacki, L.F. Shampine, "An efficient Runge-Kutta (4,5) pair",
    #      Comput. Math. Appl. 32(6), 1996, 15-28. doi:10.1016/0898-1221(96)00141-1
    # Cross-checked vs JuliaDiffEq BS5 / numipedia; see AleksBL/Zandpack issue #19.
    # Verified: order-4 conditions exact for b4 and b5; R(z)=exp(z) to z^5 (b5);
    # real-axis stability extent ~3.988 (DOPRI5: ~3.307). Local extrapolation:
    # 5th-order solution propagates, CT = b5 - b4 is the error estimate.
    RK_N = 8
    A = np.array([0, 1/6, 2/9, 3/7, 2/3, 3/4, 1, 1])
    B = np.array([
        [np.nan,         np.nan,          np.nan,           np.nan,        np.nan,      np.nan,       np.nan,        np.nan, 1],
        [1/6,            np.nan,          np.nan,           np.nan,        np.nan,      np.nan,       np.nan,        np.nan, 1],
        [2/27,           4/27,            np.nan,           np.nan,        np.nan,      np.nan,       np.nan,        np.nan, 1],
        [183/1372,      -162/343,         1053/1372,        np.nan,        np.nan,      np.nan,       np.nan,        np.nan, 1],
        [68/297,        -4/11,            42/143,           1960/3861,     np.nan,      np.nan,       np.nan,        np.nan, 1],
        [597/22528,      81/352,          63099/585728,     58653/366080,  4617/20480,  np.nan,       np.nan,        np.nan, 1],
        [174197/959244, -30942/79937,    8152137/19744439, 666106/1039181,-29421/29068,482048/414219,np.nan,        np.nan, 1],
        [587/8064,       0,               4440339/15491840, 24353/124800,  387/44800,  2152/5985,   7267/94080,   np.nan, 1],
    ])
    b5 = np.array([587/8064, 0, 4440339/15491840, 24353/124800, 387/44800, 2152/5985, 7267/94080, 0])
    b4 = np.array([2479/34992, 0, 123/416, 612941/3411720, 43/1440, 2272/6561, 79937/1113912, 3293/556956])
    CT = b5 - b4                          # error estimate, includes FSAL stage k8
    CH = np.hstack((b5, np.array([1.])))  # CH[-1] = 1 (y_n slot); CH[7] = 0 (k8 not in update)
    idxholder = {0: None,
                 1: [0, 8],
                 2: [0, 1, 8],
                 3: [0, 1, 2, 8],
                 4: [0, 1, 2, 3, 8],
                 5: [0, 1, 2, 3, 4, 8],
                 6: [0, 1, 2, 3, 4, 5, 8],
                 7: [0, 2, 3, 4, 5, 6, 8]}   # B[7,1] = 0 exactly -> index 1 skipped
    def hnew_func(h, TE, eps):
        return 0.9 * h * (eps / TE) ** 0.2

# if RK_Method == 'DVERK':
#     RK_N = 8
#     A = np.array([0, 1/6, 4/15, 2/3, 5/6, 1, 1/15, 1])
#     B = np.zeros((8, 9))*np.nan
#     B[1,0]   =  1/6
#     B[2,0:2] =  4/75,       16/75
#     B[3,0:3] =  5/6,       -8/3,     5/2
#     B[4,0:4] = -165/64,     55/6,   -425/64,        85/96
#     B[5,0:5] =  12/5,      -8,       4015/612,     -11/36,    88/255
#     B[6,0:6] = -8263/15000, 124/75, -643/680,      -81/250,   2484/10625,  0
#     B[7,0:7] =  3501/1720, -300/43,  297275/52632, -319/2322, 24068/84065, 0, 3850/26703
    
#     b1 = np.array([3/40,   0, 875/2244, 23/72, 264/1955, 0, 125, 43/616])
#     b2 = np.array([13/160, 0, 2375/5984, 5/16, 12/85, 3/44, 0, 0])
#     CT = b1-b2
#     CH = np.zeros(len(b2))



for i in range(1,RK_N):
    assert abs(B[i,idxholder[i]].sum() - B[i][np.logical_not(np.isnan(B[i]))].sum())<1e-14
    
    ### REF: Explicit Runge-Kutta Methods with Estimates of the Local Truncation Error
    ### Author(s): J. H. Verner
    
    
    
    # A   = arr([0., 1/4, 1/12, 1/8, 2/5, 1/2, 6/7, 1/7, 2/3, 2/7, 1, 1/3, 1])
    # #          1       2       3       4       5       6       7       8       9       10      11      12     13
    # B   = np.zeros((13,14)) * np.nan
    # B[1,0]     = 1/4
    # B[2,0:2]   = 5/72, 1/72
    # B[3,0:3]   = 1/32,          0, 3/32
    # B[4,0:4]   = 106/125,       0, -408/125, 352/125
    # B[5,0:5]   = 1/48   ,       0, 0,        8/33,  125/528
    # B[6,0:6]   = -1263/2401,    0, 0,        39936/26411,  -64125/26411,     5520/2401
    # B[7,0:7]   = 37/392,        0, 0,        0          ,   1625/9408  ,    -2/15,          61/6720
    # B[8,0:8]   = 17176/25515,   0, 0,       -47104/25515,   1325/504,       -41792/25515,   20237/145800,   4312/6075
    # B[9,0:9]   =-23834/180075,  0, 0,       -77824/1980825,-636635/633864,   254048/300125,-183/7000,       8/11,     -324/3773
    # B[10,0:10] = 12733/7600   , 0, 0,       -20032/5225,    456485/80256,   -42599/7125,    339227/912000, -1029/4108, 1701/1408,   5145/2432
    # B[11,0:11] =-27061/204120 , 0, 0,        40448/280665, -1353775/1197504, 17662/25515,  -71687/1166400,  98/225,    1/16,        3773/11664, 0
    # B[12,0:12] = 11203/8680   , 0, 0,       -38144/11935,   2354425/458304, -84046/16275,   673309/1636800, 4704/8525, 9477/10912, -1029/992,   0, 729/341
    # B[1:,  13] = 1 
    # # CT error, CH is new guess
    # CT         = np.array([-1/480, 0, 0, 0, 0,-16/375, -2401/528000, 2401/132000, 243/14080, -2401/19200, -19/450,  243/1760, 31/720])
    # CH         = np.array([31/720, 0, 0, 0, 0, 16/75,   16807/79200, 16807/79200, 243/1760 ,            0,       0, 243/1760, 31/720,  1])
    
    # idxholder    = {0:None,
    #                 1:[0,13],
    #                 2:[0,1,13],
    #                 3:[0,1,2,13],
    #                 4:[0,1,2,3,13],
    #                 5:[0,1,2,3,4,13],
    #                 6:[0,1,2,3,4,5,13],
    #                 7:[0,1,2,3,4,5,6,13],
    #                 8:[0,1,2,3,4,5,6,7,13],
    #                 9:[0,1,2,3,4,5,6,7,8,13],
    #                 10:[0,1,2,3,4,5,6,7,8,9,13],
    #                 11:[0,1,2,3,4,5,6,7,8,9,10,13], 
    #                 12:[0,1,2,3,4,5,6,7,8,9,10,11,13]
    #               }
    
    
    












