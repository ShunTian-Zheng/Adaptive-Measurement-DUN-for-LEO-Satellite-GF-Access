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
Rho = 0.08
N_u = 100
ch_L_max=13
eta = 0.048
N_sat=3
N_r = 64

L_nIBI = int(ch_L_max*N_u*Rho)
M=L_nIBI
N=ch_L_max*N_u
P=N_r

Tg = 0
E = N_r
pnz = eta
SNR = 20
iid = True

# Load the measurement matrix.
a1 = mat73.loadmat('../dataset/LAMP_data/2MAT_cproblem_ESS_N{N}_M{M}_P{P}_train1e5_0514.mat'.format(N=N,M=M,P=P))
A1 = a1['S_R']
A1r = A1[0:M,:]
A1i = A1[M:2*M,:]

del a1

print('A has been loaded')

prob_MMVC = hierarchical_sparse.gen_cbg_MMV_prob(A0r=A1r,A0i=A1i,M=M,N=N,E=E,Tg=Tg,pnz=pnz,N_sat=N_sat,SNR=SNR,iid=iid)
print(np.linalg.cond(prob_MMVC.A))

# Build and train the unfolded network.
LT = 3
layers_MMVC = networks_test_0513.build_CLAMPMMV_TWC21_0417_unv1(prob_MMVC, T=LT, shrink='sbgMMV', untied=False)

training_stages = train_test.setup_training(layers_MMVC,prob_MMVC,trinit=1e-3,refinements=(.5,.01),final_refine=True)
sess = train_test.do_training_CMMVC(training_stages,prob_MMVC,LT,
                                '../dataset/LAMP_data/2MAT_cproblem_ESS_N{N}_M{M}_P{P}_train1e5_0514.mat'.format(N=N,M=M,P=P),

                               './CMMV_expriment/v2/Satellite_CLAMPMMVC1_ESS_tied_T{LT}_M{M}_N{N}_E{E}_train1e5_batch2e2_LAMP_bg.npz'.format(LT=LT,M=M,N=N,E=E,T=Tg),

                              './CMMV_Model/Satellite_CLAMPMMVC1_ESS_tied_T{LT}_M{M}_N{N}_E{E}_train1e5_batch2e2'.format(LT=LT,M=M,N=N,E=E,T=Tg),maxit=4000)

time_end = time.time()
time_cost = time_end-time_start
print('finished!')
