#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:06:22 2022

@author: aleksander
"""
import numpy as np
from Zandpack.k0nfig import Check_partition_scheme as _Check
from Zandpack.k0nfig import Supress_parallel_K as SupK


def get_sources(nw):
    if nw==4:
        return [[1],[2],[3]]
    if nw==7:
        return [[1,2], [3,4], [5,6]]
    if nw==13:
        return [[1,2,3,4], [5,6,7,8], [9,10,11,12]]


def get_sources_scheme2(nw):
    assert nw > 1
    return [i for i in range(nw)][1:]

def partition_scheme2(i, nw, nk, nl, nx):
    """
    Splits arrays between mpi-nodes.
    
    If the number of k-points is greater than the number of nodes,
    the arrays are split the k-index.
    
    Otherwise the arrays are split in the lead and pole indices as
    The lead is sliced as   [0..., N_lead]  ->  L1=[0,...,N_lead//2], L2=[ N_lead//2, ... , N_lead//2]
    The poles are sliced as [0 ... N_poles] ->  Xn=[n * (N_poles//(N_nodes/2)), (n+1) * (N_poles//(N_nodes/2))]
    
    node 0:
       master node
    node 1: 
        (L1 & L2) and X0
    node 2:
        L1   and X1
    node 3:
        L2   and X1
    node 4:
        L1   and X2
    node 5:
        L2   and X2
    
    
    etc.....
    
    Splitting is hardcoded atm and supports:
    N number of nodes:
    
    N = 
      2
      3
      4
      7
      8
      12
      16
      20 (hpc)
      24 (Niflheim)
      28
      32 (hpc)
      40 (Niflheim)
      48
      56 (Niflheim)
    """


    M = ['Sigma', 'Worker']
    
    K = np.arange(nk).astype(int)
    L = np.arange(nl).astype(int)
    X = np.arange(nx).astype(int)
    if nk>=nw and not SupK:
        return partition_scheme_for_k(i, nw, nk, nl, nx)
    
    
    if nw == 2:
        if i == 0: return [M[0], K, L, X]
        if i == 1: return [M[1]+'0', K, L, X]
    if nw == 3:
        if i == 0: return [M[0],     K, L,          X]
        if i == 1: return [M[1]+'0', K, L[0:nl//2], X]
        if i == 2: return [M[1]+'1', K, L[nl//2: ], X]
    if nw == 4:
        number = nx//3
        if i == 0: return [M[0],     K, L,          X]
        if i == 1: return [M[1]+'0', K, L, X[0       :1*number]]
        if i == 2: return [M[1]+'1', K, L, X[1*number:2*number]]
        if i == 3: return [M[1]+'2', K, L, X[2*number:        ]]
    if nw == 7:
        number  = nx//3
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                    X                   ]
        if i == 1: return [M[1]+'0', K, L[       :number2  ], X[        :1*number]]
        if i == 2: return [M[1]+'1', K, L[       :number2  ], X[1*number:2*number]]
        if i == 3: return [M[1]+'2', K, L[       :number2  ], X[2*number:        ]]
        if i == 4: return [M[1]+'3', K, L[number2:         ], X[        :1*number]]
        if i == 5: return [M[1]+'4', K, L[number2:         ], X[1*number:2*number]]
        if i == 6: return [M[1]+'5', K, L[number2:         ], X[2*number:        ]]
    if nw == 8:
        N1  = 4
        nxp     = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 3)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart = [0, N1] + nL
        #print(xpart)
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i == 6: return [M[1]+'5', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i == 7: return [M[1]+'6', K, L[number2:       ], X[xpart[3]:xpart[4]]]
    # Make n=12 & 16
    if nw == 12:
        N1  = nx//10
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 5)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5', K, L[       :number2], X[xpart[5]:xpart[6]]]
        
        if i == 7: return [M[1]+'6', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i == 8: return [M[1]+'7', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i == 9: return [M[1]+'8', K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==10: return [M[1]+'9', K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==11: return [M[1]+'10',K, L[number2:       ], X[xpart[5]:xpart[6]]]
    if nw == 16:
        N1  = nx//14
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 7)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5', K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6', K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7', K, L[       :number2], X[xpart[7]:xpart[8]]]
        
        if i == 9: return [M[1]+'8', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i ==10: return [M[1]+'9', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i ==11: return [M[1]+'10',K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==12: return [M[1]+'11',K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==13: return [M[1]+'12',K, L[number2:       ], X[xpart[5]:xpart[6]]]
        if i ==14: return [M[1]+'13',K, L[number2:       ], X[xpart[6]:xpart[7]]]
        if i ==15: return [M[1]+'14',K, L[number2:       ], X[xpart[7]:xpart[8]]]
    
    if nw == 20:
        N1  = nx//18
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 9)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5', K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6', K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7', K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8', K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9', K, L[       :number2], X[xpart[9]:xpart[10]]]
        
        if i ==11: return [M[1]+'10', K, L[number2:      ], X[xpart[1]:xpart[2]]]
        if i ==12: return [M[1]+'11', K, L[number2:      ], X[xpart[2]:xpart[3]]]
        if i ==13: return [M[1]+'12', K, L[number2:      ], X[xpart[3]:xpart[4]]]
        if i ==14: return [M[1]+'13', K, L[number2:      ], X[xpart[4]:xpart[5]]]
        if i ==15: return [M[1]+'14', K, L[number2:      ], X[xpart[5]:xpart[6]]]
        if i ==16: return [M[1]+'15', K, L[number2:      ], X[xpart[6]:xpart[7]]]
        if i ==17: return [M[1]+'16', K, L[number2:      ], X[xpart[7]:xpart[8]]]
        if i ==18: return [M[1]+'17', K, L[number2:      ], X[xpart[8]:xpart[9]]]
        if i ==19: return [M[1]+'18', K, L[number2:      ], X[xpart[9]:xpart[10]]]
    if nw == 24:
        N1  = nx//22
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 11)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5', K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6', K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7', K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8', K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9', K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10',K, L[       :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11',K, L[       :number2], X[xpart[11]:xpart[12]]]
        
        if i ==13: return [M[1]+'12', K, L[number2:      ], X[xpart[1]:xpart[2]]]
        if i ==14: return [M[1]+'13', K, L[number2:      ], X[xpart[2]:xpart[3]]]
        if i ==15: return [M[1]+'14', K, L[number2:      ], X[xpart[3]:xpart[4]]]
        if i ==16: return [M[1]+'15', K, L[number2:      ], X[xpart[4]:xpart[5]]]
        if i ==17: return [M[1]+'16', K, L[number2:      ], X[xpart[5]:xpart[6]]]
        if i ==18: return [M[1]+'17', K, L[number2:      ], X[xpart[6]:xpart[7]]]
        if i ==19: return [M[1]+'18', K, L[number2:      ], X[xpart[7]:xpart[8]]]
        if i ==20: return [M[1]+'19', K, L[number2:      ], X[xpart[8]:xpart[9]]]
        if i ==21: return [M[1]+'20', K, L[number2:      ], X[xpart[9]:xpart[10]]]
        if i ==22: return [M[1]+'21', K, L[number2:      ], X[xpart[10]:xpart[11]]]
        if i ==23: return [M[1]+'22', K, L[number2:      ], X[xpart[11]:xpart[12]]]
    
    
    if nw==28:
        N1  = nx//26
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 13)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1', K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2', K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3', K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4', K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5', K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6', K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7', K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8', K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9', K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10', K, L[      :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11', K, L[      :number2], X[xpart[11]:xpart[12]]]
        if i ==13: return [M[1]+'12', K, L[      :number2], X[xpart[12]:xpart[13]]]
        if i ==14: return [M[1]+'13', K, L[      :number2], X[xpart[13]:xpart[14]]]
        
        if i ==15: return [M[1]+'14', K, L[number2:      ], X[xpart[1]:xpart[2]]]
        if i ==16: return [M[1]+'15', K, L[number2:      ], X[xpart[2]:xpart[3]]]
        if i ==17: return [M[1]+'16', K, L[number2:      ], X[xpart[3]:xpart[4]]]
        if i ==18: return [M[1]+'17', K, L[number2:      ], X[xpart[4]:xpart[5]]]
        if i ==19: return [M[1]+'18', K, L[number2:      ], X[xpart[5]:xpart[6]]]
        if i ==20: return [M[1]+'19', K, L[number2:      ], X[xpart[6]:xpart[7]]]
        if i ==21: return [M[1]+'20', K, L[number2:      ], X[xpart[7]:xpart[8]]]
        if i ==22: return [M[1]+'21', K, L[number2:      ], X[xpart[8]:xpart[9]]]
        if i ==23: return [M[1]+'22', K, L[number2:      ], X[xpart[9]:xpart[10]]]
        if i ==24: return [M[1]+'23', K, L[number2:      ], X[xpart[10]:xpart[11]]]
        if i ==25: return [M[1]+'24', K, L[number2:      ], X[xpart[11]:xpart[12]]]
        if i ==26: return [M[1]+'25', K, L[number2:      ], X[xpart[12]:xpart[13]]]
        if i ==27: return [M[1]+'26', K, L[number2:      ], X[xpart[13]:xpart[14]]]
    
    if nw == 32:
        N1  = nx//30
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 15)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1',  K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2',  K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3',  K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4',  K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5',  K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6',  K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7',  K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8',  K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9',  K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10', K, L[       :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11', K, L[       :number2], X[xpart[11]:xpart[12]]]
        if i ==13: return [M[1]+'12', K, L[       :number2], X[xpart[12]:xpart[13]]]
        if i ==14: return [M[1]+'13', K, L[       :number2], X[xpart[13]:xpart[14]]]
        if i ==15: return [M[1]+'14', K, L[       :number2], X[xpart[14]:xpart[15]]]
        if i ==16: return [M[1]+'15', K, L[       :number2], X[xpart[15]:xpart[16]]]
        
        if i ==17: return [M[1]+'16', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i ==18: return [M[1]+'17', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i ==19: return [M[1]+'18', K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==20: return [M[1]+'19', K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==21: return [M[1]+'20', K, L[number2:       ], X[xpart[5]:xpart[6]]]
        if i ==22: return [M[1]+'21', K, L[number2:       ], X[xpart[6]:xpart[7]]]
        if i ==23: return [M[1]+'22', K, L[number2:       ], X[xpart[7]:xpart[8]]]
        if i ==24: return [M[1]+'23', K, L[number2:       ], X[xpart[8]:xpart[9]]]
        if i ==25: return [M[1]+'24', K, L[number2:       ], X[xpart[9]:xpart[10]]]
        if i ==26: return [M[1]+'25', K, L[number2:       ], X[xpart[10]:xpart[11]]]
        if i ==27: return [M[1]+'26', K, L[number2:       ], X[xpart[11]:xpart[12]]]
        if i ==28: return [M[1]+'27', K, L[number2:       ], X[xpart[12]:xpart[13]]]
        if i ==29: return [M[1]+'28', K, L[number2:       ], X[xpart[13]:xpart[14]]]
        if i ==30: return [M[1]+'29', K, L[number2:       ], X[xpart[14]:xpart[15]]]
        if i ==31: return [M[1]+'30', K, L[number2:       ], X[xpart[15]:xpart[16]]]
    if nw == 40:
        N1  = nx//38
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 19)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1',  K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2',  K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3',  K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4',  K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5',  K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6',  K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7',  K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8',  K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9',  K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10', K, L[       :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11', K, L[       :number2], X[xpart[11]:xpart[12]]]
        if i ==13: return [M[1]+'12', K, L[       :number2], X[xpart[12]:xpart[13]]]
        if i ==14: return [M[1]+'13', K, L[       :number2], X[xpart[13]:xpart[14]]]
        if i ==15: return [M[1]+'14', K, L[       :number2], X[xpart[14]:xpart[15]]]
        if i ==16: return [M[1]+'15', K, L[       :number2], X[xpart[15]:xpart[16]]]
        if i ==17: return [M[1]+'16', K, L[       :number2], X[xpart[16]:xpart[17]]]
        if i ==18: return [M[1]+'17', K, L[       :number2], X[xpart[17]:xpart[18]]]
        if i ==19: return [M[1]+'18', K, L[       :number2], X[xpart[18]:xpart[19]]]
        if i ==20: return [M[1]+'19', K, L[       :number2], X[xpart[19]:xpart[20]]]
        
        if i ==21: return [M[1]+'20', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i ==22: return [M[1]+'21', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i ==23: return [M[1]+'22', K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==24: return [M[1]+'23', K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==25: return [M[1]+'24', K, L[number2:       ], X[xpart[5]:xpart[6]]]
        if i ==26: return [M[1]+'25', K, L[number2:       ], X[xpart[6]:xpart[7]]]
        if i ==27: return [M[1]+'26', K, L[number2:       ], X[xpart[7]:xpart[8]]]
        if i ==28: return [M[1]+'27', K, L[number2:       ], X[xpart[8]:xpart[9]]]
        if i ==29: return [M[1]+'28', K, L[number2:       ], X[xpart[9]:xpart[10]]]
        if i ==30: return [M[1]+'29', K, L[number2:       ], X[xpart[10]:xpart[11]]]
        if i ==31: return [M[1]+'30', K, L[number2:       ], X[xpart[11]:xpart[12]]]
        if i ==32: return [M[1]+'31', K, L[number2:       ], X[xpart[12]:xpart[13]]]
        if i ==33: return [M[1]+'32', K, L[number2:       ], X[xpart[13]:xpart[14]]]
        if i ==34: return [M[1]+'33', K, L[number2:       ], X[xpart[14]:xpart[15]]]
        if i ==35: return [M[1]+'34', K, L[number2:       ], X[xpart[15]:xpart[16]]]
        if i ==36: return [M[1]+'35', K, L[number2:       ], X[xpart[16]:xpart[17]]]
        if i ==37: return [M[1]+'36', K, L[number2:       ], X[xpart[17]:xpart[18]]]
        if i ==38: return [M[1]+'37', K, L[number2:       ], X[xpart[18]:xpart[19]]]
        if i ==39: return [M[1]+'38', K, L[number2:       ], X[xpart[19]:xpart[20]]]
    
    if nw == 48:
        N1  = nx//46
        nxp = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 23)]
        nL= []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1',  K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2',  K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3',  K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4',  K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5',  K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6',  K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7',  K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8',  K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9',  K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10', K, L[       :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11', K, L[       :number2], X[xpart[11]:xpart[12]]]
        if i ==13: return [M[1]+'12', K, L[       :number2], X[xpart[12]:xpart[13]]]
        if i ==14: return [M[1]+'13', K, L[       :number2], X[xpart[13]:xpart[14]]]
        if i ==15: return [M[1]+'14', K, L[       :number2], X[xpart[14]:xpart[15]]]
        if i ==16: return [M[1]+'15', K, L[       :number2], X[xpart[15]:xpart[16]]]
        if i ==17: return [M[1]+'16', K, L[       :number2], X[xpart[16]:xpart[17]]]
        if i ==18: return [M[1]+'17', K, L[       :number2], X[xpart[17]:xpart[18]]]
        if i ==19: return [M[1]+'18', K, L[       :number2], X[xpart[18]:xpart[19]]]
        if i ==20: return [M[1]+'19', K, L[       :number2], X[xpart[19]:xpart[20]]]
        if i ==21: return [M[1]+'20', K, L[       :number2], X[xpart[20]:xpart[21]]]
        if i ==22: return [M[1]+'21', K, L[       :number2], X[xpart[21]:xpart[22]]]
        if i ==23: return [M[1]+'22', K, L[       :number2], X[xpart[22]:xpart[23]]]
        if i ==24: return [M[1]+'23', K, L[       :number2], X[xpart[23]:xpart[24]]]
        
        
        if i ==25: return [M[1]+'24', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i ==26: return [M[1]+'25', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i ==27: return [M[1]+'26', K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==28: return [M[1]+'27', K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==29: return [M[1]+'28', K, L[number2:       ], X[xpart[5]:xpart[6]]]
        if i ==30: return [M[1]+'29', K, L[number2:       ], X[xpart[6]:xpart[7]]]
        if i ==31: return [M[1]+'30', K, L[number2:       ], X[xpart[7]:xpart[8]]]
        if i ==32: return [M[1]+'31', K, L[number2:       ], X[xpart[8]:xpart[9]]]
        if i ==33: return [M[1]+'32', K, L[number2:       ], X[xpart[9]:xpart[10]]]
        if i ==34: return [M[1]+'33', K, L[number2:       ], X[xpart[10]:xpart[11]]]
        if i ==35: return [M[1]+'34', K, L[number2:       ], X[xpart[11]:xpart[12]]]
        if i ==36: return [M[1]+'35', K, L[number2:       ], X[xpart[12]:xpart[13]]]
        if i ==37: return [M[1]+'36', K, L[number2:       ], X[xpart[13]:xpart[14]]]
        if i ==38: return [M[1]+'37', K, L[number2:       ], X[xpart[14]:xpart[15]]]
        if i ==39: return [M[1]+'38', K, L[number2:       ], X[xpart[15]:xpart[16]]]
        if i ==40: return [M[1]+'39', K, L[number2:       ], X[xpart[16]:xpart[17]]]
        if i ==41: return [M[1]+'40', K, L[number2:       ], X[xpart[17]:xpart[18]]]
        if i ==42: return [M[1]+'41', K, L[number2:       ], X[xpart[18]:xpart[19]]]
        if i ==43: return [M[1]+'42', K, L[number2:       ], X[xpart[19]:xpart[20]]]
        if i ==44: return [M[1]+'43', K, L[number2:       ], X[xpart[20]:xpart[21]]]
        if i ==45: return [M[1]+'44', K, L[number2:       ], X[xpart[21]:xpart[22]]]
        if i ==46: return [M[1]+'45', K, L[number2:       ], X[xpart[22]:xpart[23]]]
        if i ==47: return [M[1]+'46', K, L[number2:       ], X[xpart[23]:xpart[24]]]
    
    if nw == 56:
        N1      = nx//54
        nxp     = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), 27)]
        nL      = []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        if i == 0: return [M[0],     K, L,                  X                   ]
        
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        
        if i == 2: return [M[1]+'1',  K, L[       :number2], X[xpart[1]:xpart[2]]]
        if i == 3: return [M[1]+'2',  K, L[       :number2], X[xpart[2]:xpart[3]]]
        if i == 4: return [M[1]+'3',  K, L[       :number2], X[xpart[3]:xpart[4]]]
        if i == 5: return [M[1]+'4',  K, L[       :number2], X[xpart[4]:xpart[5]]]
        if i == 6: return [M[1]+'5',  K, L[       :number2], X[xpart[5]:xpart[6]]]
        if i == 7: return [M[1]+'6',  K, L[       :number2], X[xpart[6]:xpart[7]]]
        if i == 8: return [M[1]+'7',  K, L[       :number2], X[xpart[7]:xpart[8]]]
        if i == 9: return [M[1]+'8',  K, L[       :number2], X[xpart[8]:xpart[9]]]
        if i ==10: return [M[1]+'9',  K, L[       :number2], X[xpart[9]:xpart[10]]]
        if i ==11: return [M[1]+'10', K, L[       :number2], X[xpart[10]:xpart[11]]]
        if i ==12: return [M[1]+'11', K, L[       :number2], X[xpart[11]:xpart[12]]]
        if i ==13: return [M[1]+'12', K, L[       :number2], X[xpart[12]:xpart[13]]]
        if i ==14: return [M[1]+'13', K, L[       :number2], X[xpart[13]:xpart[14]]]
        if i ==15: return [M[1]+'14', K, L[       :number2], X[xpart[14]:xpart[15]]]
        if i ==16: return [M[1]+'15', K, L[       :number2], X[xpart[15]:xpart[16]]]
        if i ==17: return [M[1]+'16', K, L[       :number2], X[xpart[16]:xpart[17]]]
        if i ==18: return [M[1]+'17', K, L[       :number2], X[xpart[17]:xpart[18]]]
        if i ==19: return [M[1]+'18', K, L[       :number2], X[xpart[18]:xpart[19]]]
        if i ==20: return [M[1]+'19', K, L[       :number2], X[xpart[19]:xpart[20]]]
        if i ==21: return [M[1]+'20', K, L[       :number2], X[xpart[20]:xpart[21]]]
        if i ==22: return [M[1]+'21', K, L[       :number2], X[xpart[21]:xpart[22]]]
        if i ==23: return [M[1]+'22', K, L[       :number2], X[xpart[22]:xpart[23]]]
        if i ==24: return [M[1]+'23', K, L[       :number2], X[xpart[23]:xpart[24]]]
        if i ==25: return [M[1]+'24', K, L[       :number2], X[xpart[24]:xpart[25]]]
        if i ==26: return [M[1]+'25', K, L[       :number2], X[xpart[25]:xpart[26]]]
        if i ==27: return [M[1]+'26', K, L[       :number2], X[xpart[26]:xpart[27]]]
        if i ==28: return [M[1]+'27', K, L[       :number2], X[xpart[27]:xpart[28]]]
        
        
        if i ==29: return [M[1]+'28', K, L[number2:       ], X[xpart[1]:xpart[2]]]
        if i ==30: return [M[1]+'29', K, L[number2:       ], X[xpart[2]:xpart[3]]]
        if i ==31: return [M[1]+'30', K, L[number2:       ], X[xpart[3]:xpart[4]]]
        if i ==32: return [M[1]+'31', K, L[number2:       ], X[xpart[4]:xpart[5]]]
        if i ==33: return [M[1]+'32', K, L[number2:       ], X[xpart[5]:xpart[6]]]
        if i ==34: return [M[1]+'33', K, L[number2:       ], X[xpart[6]:xpart[7]]]
        if i ==35: return [M[1]+'34', K, L[number2:       ], X[xpart[7]:xpart[8]]]
        if i ==36: return [M[1]+'35', K, L[number2:       ], X[xpart[8]:xpart[9]]]
        if i ==37: return [M[1]+'36', K, L[number2:       ], X[xpart[9]:xpart[10]]]
        if i ==38: return [M[1]+'37', K, L[number2:       ], X[xpart[10]:xpart[11]]]
        if i ==39: return [M[1]+'38', K, L[number2:       ], X[xpart[11]:xpart[12]]]
        if i ==40: return [M[1]+'39', K, L[number2:       ], X[xpart[12]:xpart[13]]]
        if i ==41: return [M[1]+'40', K, L[number2:       ], X[xpart[13]:xpart[14]]]
        if i ==42: return [M[1]+'41', K, L[number2:       ], X[xpart[14]:xpart[15]]]
        if i ==43: return [M[1]+'42', K, L[number2:       ], X[xpart[15]:xpart[16]]]
        if i ==44: return [M[1]+'43', K, L[number2:       ], X[xpart[16]:xpart[17]]]
        if i ==45: return [M[1]+'44', K, L[number2:       ], X[xpart[17]:xpart[18]]]
        if i ==46: return [M[1]+'45', K, L[number2:       ], X[xpart[18]:xpart[19]]]
        if i ==47: return [M[1]+'46', K, L[number2:       ], X[xpart[19]:xpart[20]]]
        if i ==48: return [M[1]+'47', K, L[number2:       ], X[xpart[20]:xpart[21]]]
        if i ==49: return [M[1]+'48', K, L[number2:       ], X[xpart[21]:xpart[22]]]
        if i ==50: return [M[1]+'49', K, L[number2:       ], X[xpart[22]:xpart[23]]]
        if i ==51: return [M[1]+'50', K, L[number2:       ], X[xpart[23]:xpart[24]]]
        if i ==52: return [M[1]+'51', K, L[number2:       ], X[xpart[24]:xpart[25]]]
        if i ==53: return [M[1]+'52', K, L[number2:       ], X[xpart[25]:xpart[26]]]
        if i ==54: return [M[1]+'53', K, L[number2:       ], X[xpart[26]:xpart[27]]]
        if i ==55: return [M[1]+'54', K, L[number2:       ], X[xpart[27]:xpart[28]]]
    else:
        NW      = nw - 2
        assert NW/2 == NW//2
        N1      = nx//NW
        nxp     = nx - N1
        numbers = [len(v) for v in np.array_split(np.arange(nxp), NW//2)]
        
        nL      = []
        for I in range(len(numbers)):
            nL += [sum(numbers[0:I+1])+N1]
        xpart   = [0, N1] + nL
        number2 = nl//2
        
        if i == 0: return [M[0],     K, L,                  X                   ]
        if i == 1: return [M[1]+'0', K, L,                  X[xpart[0]:xpart[1]]]
        if i<=NW//2+1:
            out = [M[1]+str(i-1), K, L[:number2 ], X[xpart[i-1]:xpart[i]]]
        else:
            out = [M[1]+str(i-1), K, L[number2: ], X[xpart[i-1-(NW//2)]:xpart[i-(NW//2)]]]
        return out
    
    print('No Profile for the wanted number of processes. Make your own profile in the mpi_splitter.py file!')
    assert 1 == 0

def partition_scheme_for_k(i, nw, nk, nl, nx):
    M = ['Sigma', 'Worker']
    K = np.arange(nk).astype(int)
    L = np.arange(nl).astype(int)
    X = np.arange(nx).astype(int)
    assert nk>=nw
    ki = np.array_split(K, nw-1)
    if i == 0:
        return [M[0], K,   L,   X ]
    else:
        return [M[1] + str(i-1), ki[i-1], L, X]


def find_max_orbital_idx_per_lead(GG_P, GL_P, zero_tol, fast=False):
    """
    Returns the max orbital index where all following eigenvalues are 
    below the given tolerance.
    Used in the Zand code
    
    """
    nk, nlead, nx, nc =  GG_P.shape
    psi_idx           = -np.ones((nlead, nx, nc),dtype = np.int64)
    it_2              = 0
    for a1 in range(nlead):
        for x1 in range(nx):
            for c1 in range(nc):
                if np.abs(GG_P[:,a1,x1,c1]).max()<zero_tol and np.abs(GL_P[:,a1,x1,c1]).max()<zero_tol:
                    if fast:
                        continue
                    else:
                        pass
                else:
                    psi_idx[a1,x1,c1] = it_2
                    it_2 += 1
    l = []
    for i in range(nlead):
        l += [np.where(psi_idx[i]>-1)[1].max()+1]
    noT_lead = np.array(l)
    return noT_lead

def _helper_partition_scheme3(nw, nk, nl, nx, noT_lead):
    """
    Splits the leads and poles and eigenindices 
    into chukcs to be assigned to the worker nodes in
    the Zand code.
    
    
    """
    assert nw>nl
    NW = nw - 1
    def to_int(f):
        if int(f)==0:
            return int(f)+1
        else:
            return int(f)
    
    lead_procs = [to_int(NW * noT_lead[_i]/noT_lead.sum()) for _i in range(len(noT_lead))]
    tot_procs  = sum(lead_procs)
    diff       = NW - tot_procs
    lead_procs[lead_procs.index(max(lead_procs))]+= diff
    
    cumsum     = np.cumsum(lead_procs)
    lead_pool  = [np.arange(0,lead_procs[0])]
    for i in range(len(lead_procs)-1):
        lead_pool += [np.arange(cumsum[i], cumsum[i+1])]
    
    pole_split_leads = [np.array_split(np.arange(0,nx), len(lead_workers)) 
                        for lead_workers in lead_pool]
    count = 0
    out   = []
    
    for ia, p in enumerate(pole_split_leads):
        for pp in p:
            count += 1
            out   += [[ia, pp, np.arange(0, noT_lead[ia])]]
    # Sort according to computational load.
    # The worker with the fewest orbitals and poles
    # will be done first. This worker should be first in
    # line to send its data to the master node
    priority  = np.argsort([len(o[1]) * len(o[2]) for o in out])
    out2      = [out[i] for i in priority]
    return out2

def partition_scheme3(i,nw, nk, nl, nx, noT_lead, eigsplit=1,nlrz=None):
    # Note that both in this function the rank=0 (MASTER) returns
    # orbital indices that are not consistent with the rest. These
    # orbital indices are not used anywhere for rank=0, so it doesnt
    # affect anything. However this should be noted if this ever changes

    out = _helper_partition_scheme3(nw, nk, nl, nx, noT_lead)
    M   = ['Sigma', 'Worker']
    K   = np.arange(nk).astype(int)
    L   = np.arange(nl).astype(int)
    X   = np.arange(nx).astype(int)
    orb = np.arange(0, noT_lead.max()+1)
    if i == 0: 
        return [M[0],          K, L, X, orb ]
    else:
        out = out[i-1]
        return [M[1]+str(i-1), K, np.array([out[0]]), out[1], out[2]]

_M = ("Sigma", "Worker")
def _split_counts(total, k):
    """Sizes of the ``k`` chunks that ``np.array_split(arange(total), k)`` gives."""
    q, r = divmod(int(total), int(k))
    return [q + 1 if j < r else q for j in range(int(k))]

def _pole_chunks(nlrz, nx, k):
    """Split the pole axis into ``k`` chunks, each Lorentzian then Fermi.

    The Lorentzian range ``[0, nlrz)`` and the Fermi range ``[nlrz, nx)`` are
    given to the ``k`` chunks as evenly as integer arithmetic allows, so chunk
    ``j`` receives ``ceil`` or ``floor`` of ``nlrz/k`` Lorentzian poles and of
    ``(nx-nlrz)/k`` Fermi poles. That is what equalises the omega P2 term, the
    one term whose cost depends on the kind of pole rather than only on the
    count. Every chunk is ``[Lorentzians..., Fermi...]`` ordered, which is the
    ordering mpi/nozand asserts on.

    ``nlrz=None`` means the pole kinds are unknown; the contiguous split of
    partition_scheme3 is used, which is also Lorentzian-then-Fermi ordered.
    ``k > nx`` yields empty chunks, as ``np.array_split`` does.
    """
    k = int(k)
    if k <= 0:
        raise ValueError("k must be positive, got %d" % k)
    nx = int(nx)
    if nlrz is None:
        return [c.astype(np.int64)
                for c in np.array_split(np.arange(nx, dtype=np.int64), k)]
    nlrz = int(np.clip(int(nlrz), 0, nx))
    sizes = _split_counts(nx, k)
    nl = _split_counts(nlrz, k)
    chunks = []
    lo = 0
    fo = nlrz
    for j in range(k):
        a = np.arange(lo, lo + nl[j], dtype=np.int64)
        lo += nl[j]
        nf = sizes[j] - nl[j]
        b = np.arange(fo, fo + nf, dtype=np.int64)
        fo += nf
        chunks.append(np.concatenate((a, b)).astype(np.int64))
    return chunks

def _max_chunk_load(mo, nx, nlrz, k, alpha, beta):
    """Cost of the slowest of the ``k`` chunks, in closed form.

    ``k > nx`` gives ``p = 0``, so the empty chunks contribute nothing and the
    result is the same as for ``k = nx``.
    """
    p, rx = divmod(int(nx), int(k))
    if nlrz is None:
        return float(mo) * beta * ((p + 1) if rx > 0 else p)
    q, rl = divmod(int(nlrz), int(k))
    cands = []
    if min(rl, rx) > 0:
        cands.append((q + 1, p + 1))
    if rx > rl:
        cands.append((q, p + 1))
    if rl > rx:
        cands.append((q + 1, p))
    if k > max(rl, rx):
        cands.append((q, p))
    best = 0.0
    for n_l, size in cands:
        if size >= n_l:
            best = max(best, alpha * n_l + beta * (size - n_l))
    return float(mo) * best

def _chunk_loads(mo, nx, nlrz, k, alpha, beta):
    """Modelled cost of each of the ``k`` chunks of a lead."""
    sizes = _split_counts(nx, k)
    if nlrz is None:
        nl = [0] * int(k)
    else:
        nl = _split_counts(int(np.clip(int(nlrz), 0, int(nx))), k)
    return np.array([float(mo) * (alpha * nl[j] + beta * (sizes[j] - nl[j]))
                     for j in range(int(k))], dtype=np.float64)

def _lead_cost_table(mo, nx, nlrz, alpha, beta, kcap):
    """``table[k]`` = cost of the slowest worker on this lead with ``k`` workers."""
    table = np.empty(int(kcap) + 1, dtype=np.float64)
    table[0] = np.inf
    for k in range(1, int(kcap) + 1):
        table[k] = _max_chunk_load(mo, nx, nlrz, k, alpha, beta)
    return table

def _check_feasible(nw, nlead, nx, strict=True, rank=None):
    """Raise when the worker count cannot produce a usable partition.

    Depends only on ``(nw, nlead, nx)``, which are identical on every rank, and
    carries the rank in the message so a multi rank log shows it everywhere.
    """
    nw = int(nw)
    nlead = int(nlead)
    nx = int(nx)
    who = "" if rank is None else "rank %d: " % int(rank)
    NW = nw - 1
    if NW < nlead:
        raise ValueError(
            "%spartition_scheme4 needs at least one worker per lead: nw=%d gives "
            "%d workers for nl=%d leads" % (who, nw, NW, nlead))
    if strict and NW > nlead * nx:
        raise ValueError(
            "%spartition_scheme4 is oversubscribed: nw=%d gives %d workers for "
            "nl=%d leads x nx=%d poles = %d non empty pole sets. Use nw <= %d, or "
            "pass strict=False to leave the surplus workers idle as "
            "partition_scheme3 does."
            % (who, nw, NW, nlead, nx, nlead * nx, nlead * nx + 1))

def _choose_worker_counts(nw, mo, nx, nlrz, alpha, beta, strict=True):
    """Integer worker count per lead, minimising the largest chunk load.

    Greedy on the max: hand each spare worker to the lead that currently has the
    most expensive slowest chunk. Because the table holds the exact chunk loads,
    this prefers counts that divide ``nx`` well even when the proportional
    allocation would not. Ties are broken towards the lead with fewer workers,
    so a surplus spreads out instead of piling onto one lead.
    """
    mo = np.asarray(mo, dtype=np.int64)
    nlead = int(mo.shape[0])
    nw = int(nw)
    nx = int(nx)
    _check_feasible(nw + 1, nlead, nx, strict=strict)
    oversubscribed = nw > nlead * nx
    kcap = (nw - nlead + 1) if oversubscribed else min(nx, nw - nlead + 1)
    tables = [_lead_cost_table(int(mo[ia]), nx, nlrz, alpha, beta, kcap)
              for ia in range(nlead)]
    k = np.ones(nlead, dtype=np.int64)
    for _ in range(nw - nlead):
        cand = [ia for ia in range(nlead) if k[ia] < kcap]
        if not cand:
            break
        best = max(cand, key=lambda ia: (tables[ia][k[ia]],
                                         tables[ia][k[ia]] - tables[ia][k[ia] + 1],
                                         -int(k[ia])))
        k[best] += 1
    assert int(k.sum()) == nw
    return k

def _helper_partition_scheme4(nw, nk, nl, nx, noT_lead, nlrz=None,
                              alpha=2.0, beta=1.0, strict=True):
    """Return the worker partitions, index = worker number.

    ``alpha`` is the relative cost of a Lorentzian pole and ``beta`` that of a
    Fermi pole, both multiplied by ``noT_lead[ia]``. The defaults follow the load
    model: omega P2 is of the same order as psi P5, so a Lorentzian pole costs
    about twice a Fermi pole. Because ``nlrz`` and ``nx`` are global, the ratio
    only affects which chunk a rank receives, not the worker counts.
    """
    noT_lead = np.asarray(noT_lead, dtype=np.int64)
    nlead = int(noT_lead.shape[0])
    nx = int(nx)
    NW = int(nw) - 1
    k = _choose_worker_counts(NW, noT_lead, nx, nlrz, alpha, beta, strict=strict)

    out = []
    for ia in range(nlead):
        mo = int(noT_lead[ia])
        loads = _chunk_loads(mo, nx, nlrz, int(k[ia]), alpha, beta)
        for j, pp in enumerate(_pole_chunks(nlrz, nx, int(k[ia]))):
            first = int(pp[0]) if pp.size else -1
            out.append((float(loads[j]), ia, first, pp))

    out.sort(key=lambda t: (t[0], t[1], t[2]))
    return [[ia, pp, np.arange(0, int(noT_lead[ia]), dtype=np.int64)]
            for _, ia, _, pp in out]

def partition_scheme4(i, nw, nk, nl, nx, noT_lead, nlrz=None,
                      alpha=2.0, beta=1.0, strict=True, wholecheck=True):
    """Load balanced analogue of partition_scheme3.

    Returns the same five element list, ``[name, k_idx, lead_idx, pole_idx,
    orbital_idx]``, so it is a drop in replacement. ``nlrz`` is
    ``D["num_lorentzians"]``, the number of Lorentzian poles and the index at
    which the Fermi poles start; leave it ``None`` to fall back to the
    contiguous pole split. ``strict`` (default) raises instead of idling surplus
    workers when there are more workers than poles.
    """
    # Note that both in this function the rank=0 (MASTER) returns
    # orbital indices that are not consistent with the rest. These
    # orbital indices are not used anywhere for rank=0, so it doesnt
    # affect anything. However this should be noted if this ever changes
    noT_lead = np.asarray(noT_lead, dtype=np.int64)
    _check_feasible(nw, int(noT_lead.shape[0]), nx, strict=strict, rank=int(i))
    out = _helper_partition_scheme4(nw, nk, nl, nx, noT_lead, nlrz=nlrz,
                                    alpha=alpha, beta=beta, strict=strict)
    K = np.arange(nk).astype(int)
    L = np.arange(nl).astype(int)
    X = np.arange(nx).astype(int)
    orb = np.arange(0, int(noT_lead.max()) + 1)
    if i == 0:
        return [_M[0], K, L, X, orb]
    if i < 1 or i > len(out):
        raise ValueError("rank %d has no partition among %d workers"
                         % (i, len(out)))
    ia, pp, oo = out[int(i) - 1]
    if wholecheck:
        checker = np.zeros((nl, nx),dtype=int)
        _nl = int(np.clip(int(nlrz), 0, int(nx))) if nlrz is not None else None
        for _o in out:
            _lead, _pole = _o[0], _o[1]
            PoleChecker(checker, np.array([_lead]), _pole)
            if _nl is not None:
                _fp = _pole >= _nl          # True where the pole is Fermi
                assert np.all(_fp[:-1] <= _fp[1:]), (
                    "lead %d chunk is not Lorentzians-first" % _lead)
        assert (checker == 1).all()
        if _nl is not None:
            for _ia in range(len(noT_lead)):
                _chunks = [_o[1] for _o in out if _o[0] == _ia]
                _k = len(_chunks)
                _sizes = sorted(len(_p) for _p in _chunks)
                _nlors = sorted(int((_p < _nl).sum()) for _p in _chunks)
                assert _sizes == sorted(_split_counts(nx, _k)), (
                    "lead %d chunk sizes disagree with the cost model" % _ia)
                assert _nlors == sorted(_split_counts(_nl, _k)), (
                    "lead %d Lorentzian counts disagree with the cost model" % _ia)
    return [_M[1] + str(int(i) - 1), K, np.array([ia]), pp, oo]

from numba import njit
@njit
def ZCount(z, ki, li, xi):
    for k in ki:
        for l in li:
            for x in xi:
                z[k,l,x] +=1
def PoleChecker(z, li, xi):
    for l in li:
        for x in xi:
            z[l,x] +=1

# Check that runs every time the code is called 
# and fails if the partition scheme does not work
if _Check:
    k_checks  = [1,2,3,5]
    l_checks  = [1,2,3,4]
    x_checks  = [3,10,11,32,49,52,61,215]
    nw_checks = [2,3,4,7,8,12,16,20,24,28,32,40,48,56,112]
    nw_checks2= [7,8,12,16,20,24,28,32,40,48,56,112]
    for iw in nw_checks:
        for ik in k_checks:
            for il in l_checks:
                for ix in x_checks:
                    zeros = np.zeros((ik,il,ix), dtype = int)
                    ident_check = []
                    info = [partition_scheme2 (jj, iw, ik, il, ix) for jj in range(1, iw)]
                    for v in info:
                        _kidx = v[1]
                        _lidx = v[2]
                        _xidx = v[3]
                        ZCount(zeros,_kidx, _lidx, _xidx)
                    
                    if not (zeros==1).all():
                        print('Partitioning failed with (iw, ik, il, ix)',iw,ik,il,ix)
                        assert 1 == 0
                    
                    if iw in nw_checks2:
                       # print(iw, il,ix)
                        zeros    = np.zeros((ik,il,ix), dtype = int)
                        noT_lead = np.random.randint(1,45, (il, ))
                        info     = [partition_scheme3 (jj, iw, ik, il, ix, noT_lead) for jj in range(1, iw)]
                        
                        for v in info:
                            _kidx = v[1]
                            _lidx = v[2]
                            _xidx = v[3]
                            ZCount(zeros,_kidx, _lidx, _xidx)
                        
                        if not (zeros==1).all():
                            print('Partitioning failed with (iw, ik, il, ix)',iw,ik,il,ix)
                            assert 1 == 0
                    
                    
                    
    
    print('Partitions Checked!')
    

    
    
    
    
    
    
    
    

# def partition(i, nw, nk, nl, nx):
#     M = ['MASTER','PI', 'DPSI', 'DOMG']
    
#     K = np.arange(nk).astype(int)
#     L = np.arange(nl).astype(int)
#     X = np.arange(nx).astype(int)
    
#     if nw==4:
#         if i==0: return [M[0]    , K,L,X]
#         if i==1: return [M[1]+'0', K,L,X]
#         if i==2: return [M[2]+'0', K,L,X]
#         if i==3: return [M[3]+'0', K,L,X]
#     if nw==7:
#         if i==0: return [M[0], K,L,                X          ] # MASTER/ODE
        
#         if i==1: return [M[1]+'0', K,L[0:nl//2],   X          ] # PI_1
#         if i==2: return [M[1]+'1', K,L[nl//2: ],   X          ] # PI_2
        
#         if i==3: return [M[2]+'0', K,L,            X[0:nx//2] ] # DPSI_1
#         if i==4: return [M[2]+'1', K,L,            X[nx//2: ] ] # DPSI_2
        
#         if i==5: return [M[3]+'0', K,L,            X[0:nx//2] ] # DOMG_1
#         if i==6: return [M[3]+'1', K,L,            X[nx//2: ] ] # DOMG_2
    
#     if nw==13:
        
#         if i==0: return  [M[0],     K,         L,            X          ] # MASTER/ODE
        
#         if i==1: return  [M[1]+'0', K,L[0:nl//2],   X[0 :nx//2]          ] # PI_1
#         if i==2: return  [M[1]+'1', K,L[nl//2: ],   X[0 :nx//2]          ] # PI_2
#         if i==3: return  [M[1]+'2', K,L[0:nl//2],   X[nx//2:nx]          ] # PI_3
#         if i==4: return  [M[1]+'3', K,L[nl//2: ],   X[nx//2:nx]          ] # PI_4
        
#         if i==5: return  [M[2]+'0', K,         L[0:nl//2],   X[0:nx//2] ] # DPSI_1
#         if i==6: return  [M[2]+'1', K,         L[0:nl//2],   X[nx//2: ] ] # DPSI_2
#         if i==7: return  [M[2]+'2', K,         L[nl//2: ],   X[0:nx//2] ] # DPSI_3
#         if i==8: return  [M[2]+'3', K,         L[nl//2: ],   X[nx//2: ] ] # DPSI_4
        
#         if i==9 : return [M[3]+'0', K,         L[0:nl//2],   X[0:nx//2] ] # DOMG_1
#         if i==10: return [M[3]+'1', K,         L[0:nl//2],   X[nx//2: ] ] # DOMG_2
#         if i==11: return [M[3]+'2', K,         L[nl//2: ],   X[0:nx//2] ] # DOMG_3
#         if i==12: return [M[3]+'3', K,         L[nl//2: ],   X[nx//2: ] ] # DOMG_4
    
#     # If no match is found we throw an obscure message + error to think about
#     print('No Profile for the wanted number of processes. Make your own profile in the splitter file!')
#     assert 1 == 0

    
    
