from __future__ import division
from __future__ import print_function
"""
This file serves as an example of how to 
a) select a problem to be solved 
b) select a network type
c) train the network to minimize recovery MSE

"""
import numpy as np
import os
import time
import mat73
from scipy.io import savemat, loadmat
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from tools import train_test
from tools import networks_test_0513
import hierarchical_sparse_test as hierarchical_sparse

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
time_start = time.time()
config = tf.ConfigProto()
config.gpu_options.allow_growth = True
np.random.seed(1)
tf.set_random_seed(1)

# System parameters.
Rho = 0.1
N_u = 100
ch_L_max=17
eta = 0.05
N_sat=3
N_RFchain = 8
N_block = 8
FFT_size = 256

L_nIBI = int(ch_L_max*N_u*Rho)
M=L_nIBI
L_ts = L_nIBI + ch_L_max - 1;
L_all = L_ts + FFT_size;
N=ch_L_max*N_u
P=N_RFchain*N_block

Tg = 0
E = P
L = 4
pnz = eta
SNR = 16
iid = True

# Load the measurement matrix.
a1 = mat73.loadmat('../dataset/LAMP_data/2MAT_cproblem_ESS_N{N}_M{M}_P{P}_train1e5_0928_multiSNR2_par.mat'.format(N=N,M=M,P=P))

A1 = a1['S_R']
A1r = A1[0:M,:]
A1i = A1[M:2*M,:]

del a1

print('A has been loaded')

prob_MMVC = hierarchical_sparse.gen_cbg_MMV_prob(A0r=A1r,A0i=A1i,M=M,N=N,E=E,Tg=Tg,pnz=pnz,N_sat=N_sat,SNR=SNR,
                                                 N_block=N_block,N_u=N_u,ch_L_max=ch_L_max,L_ts=L_ts,L_all=L_all,N_RFchain=N_RFchain,iid=iid)
print(np.linalg.cond(prob_MMVC.A))

# Build and evaluate the unfolded network.
LT =7

layers_MMVC = networks_test_0513.build_CLAMPMMV_OAMP2_test_ch_ESP(prob_MMVC, T=LT, shrink='cstMMV_OAMP', untied=False)

training_stages = train_test.setup_training_probe(layers_MMVC,prob_MMVC,trinit=1e-3,refinements=(.1,),final_refine=True)
sess = train_test.do_testing_CMMVC_mSNR(training_stages,prob_MMVC,LT,
                                '../dataset/LAMP_data/2MAT_cproblem_ESS_N{N}_M{M}_P{P}_train1e5_0928_multiSNR2_par.mat'.format(N=N,M=M,P=P),
                               './CMMV_expriment/v2/Satellite_CLAMPMMVC1_ESS_tied_T{LT}_M{M}_N{N}_E{E}_train1e5_batch2e2_OAMP_test_ch_ESP_0901_mSNR2_par.npz'.format(LT=LT, M=M, N=N, E=E, T=Tg),

                                './CMMV_expriment/v2/H_est_all_OAMP_test_ch_ESP_0901_mSNR.mat')

time_end = time.time()
time_cost = time_end-time_start
print('finished!')
