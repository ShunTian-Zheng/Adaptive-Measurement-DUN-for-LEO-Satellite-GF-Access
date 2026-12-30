from __future__ import division
from __future__ import print_function
import numpy as np
import numpy.linalg as la
import math
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# Define the TensorFlow measurement model.
class Generator(object):

    def __init__(self, A, M, N, P, **kwargs):
        self.A = A
        [M1, N1] = A.shape

        self.x_ = tf.placeholder(tf.float32, (None, 2*N*P), name='x')

        self.y_ = tf.placeholder(tf.float32, (None, 2*M*P), name='y')
        self.agc_ = tf.placeholder(tf.float32, (None), name='agc')

class TFGenerator(Generator):
    def __init__(self, **kwargs):
        Generator.__init__(self, **kwargs)

    def __call__(self, sess):
        'generates y,x pair for training'
        return sess.run((self.ygen_, self.xgen_))

def gen_cbg_MMV_prob(A0r,A0i,M=40,N=200,E=1,Tg=0,pnz=0.05,N_sat=3,SNR=0,N_block=8,N_u=100,ch_L_max=17,L_ts=170,L_all=500,N_RFchain=8,iid=False):

    # Build the real-valued matrix for the complex system.
    Ar = np.zeros([M+Tg,N*(Tg+1)],dtype=np.float32)
    Ai = np.zeros([M+Tg,N*(Tg+1)],dtype=np.float32)
    for i1 in range(N):
        for i2 in range(Tg+1):
            Ar[i2:(i2+M),i1*(Tg+1)+i2] = A0r[:,i1]
            Ai[i2:(i2+M),i1*(Tg+1)+i2] = A0i[:,i1]
    A = np.zeros([2*(M+Tg),2*N*(Tg+1)]).astype(np.float32)
    A[0:(M+Tg),0:(N*(Tg+1))] = Ar
    A[0:(M+Tg),(N*(Tg+1)):(2*N*(Tg+1))] = -Ai
    A[(M+Tg):(2*(M+Tg)),0:(N*(Tg+1))] = Ai
    A[(M+Tg):(2*(M+Tg)),(N*(Tg+1)):(2*N*(Tg+1))] = Ar
    AT = np.transpose(A)
    A0=A
    A_ = tf.constant(A, name='A')
    prob_hisps_MMV = TFGenerator(A=A,M=M,N=N,P=E)
    prob_hisps_MMV.name = 'Complex-Bernoulli-Gaussian-Hierarchical-Sparse-MMV, random A'
    prob_hisps_MMV.A = A
    prob_hisps_MMV.iid = iid
    prob_hisps_MMV.M = M
    prob_hisps_MMV.N = N
    prob_hisps_MMV.E = E
    prob_hisps_MMV.Tg = Tg
    prob_hisps_MMV.pnz = pnz
    prob_hisps_MMV.Mt = M+Tg
    prob_hisps_MMV.Nt = N*(Tg+1)
    prob_hisps_MMV.SNR = SNR
    prob_hisps_MMV.m_sat=N_sat
    prob_hisps_MMV.N_block=N_block
    prob_hisps_MMV.L_max=ch_L_max
    prob_hisps_MMV.L_all = L_all
    prob_hisps_MMV.L_ts = L_ts
    prob_hisps_MMV.N_u =N_u
    prob_hisps_MMV.N_RFchain = N_RFchain
    return prob_hisps_MMV

