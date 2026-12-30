from __future__ import division
from __future__ import print_function
import numpy as np
import numpy.linalg as la
import math
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import tools.shrinkage as shrinkage
import tools.ESPRIT as ESPRIT

def build_CLAMPMMV_OAMP2_test_ch_ESP(prob,T,shrink,untied):

    eta, theta_init = shrinkage.get_shrinkage_function(shrink)
    layers = []
    T_list = []
    Layer_list = []
    tau2 = 1;   beta = 5e-1;    eps = 1e-8
    A = prob.A
    E = prob.E
    Tg = prob.Tg

    M = prob.M
    N = prob.N
    Nt = N * (Tg + 1)
    Mt = M + Tg
    sigma2 = 10. ** (-prob.SNR / 10.)
    B = A

    B_r = tf.constant(A[0:M, 0:N], dtype=tf.float32, name='B_r')
    B_i = tf.constant(A[M:2 * M, 0:N], dtype=tf.float32, name='B_i')

    top_row = tf.concat([B_r, -B_i], axis=1)
    bottom_row = tf.concat([B_i, B_r], axis=1)
    B_ini = tf.concat([top_row, bottom_row], axis=0)
    B_ = B_ini

    batch_size = tf.shape(prob.x_)[0]

    B_H_ = tf.transpose(B_, name='B_H_0')

    v2 = tf.ones((tf.shape(prob.x_)[0],), dtype=tf.float32)
    v2M = tf.tile(tf.expand_dims(tf.expand_dims(v2, axis=-1), axis=-1), [1, 2*M, 2*M])
    v2K = tf.tile(tf.expand_dims(tf.expand_dims(v2, axis=-1), axis=-1), [1, 2*N, 2*M])

    IM = tf.tile(tf.expand_dims(tf.eye(2*M, dtype='float32'), 0), [tf.shape(prob.x_)[0], 1, 1])

    R = tf.multiply(v2M, tf.matmul(B_, B_H_)) + sigma2*IM/2

    L = tf.linalg.cholesky(R)

    I = tf.eye(2*M, batch_shape=[tf.shape(prob.x_)[0]], dtype='float32')
    L_inv = tf.linalg.triangular_solve(L, I, lower=True)
    RR = tf.matmul(tf.linalg.adjoint(L_inv), L_inv)

    W = tf.multiply(v2K, tf.matmul(B_H_, RR))
    tr = tf.trace(tf.matmul(W, B_))
    tr = tf.tile(tf.expand_dims(tf.expand_dims(tr, axis=-1), axis=-1), [1, 2*N, 2*M])
    W = 2 * (N) / tr * W

    if getattr(prob, 'iid', True) == False:

        theta_init1 = 0.5*np.ones((1,N), dtype=np.float32)
    else:

        theta_init1 = 0.5*np.ones((1), dtype=np.float32)

    thetaex = np.zeros([3]).astype(np.float32)
    thetaex[0] = 1.0
    thetaex[1] = 0.0
    thetaex[2] = 1.0

    theta_ = tf.Variable(theta_init1, dtype=tf.float32, name='theta_0')
    thetaex_ = tf.Variable(thetaex, dtype=tf.float32, name='thetaex_0')

    gamma1_ = tf.Variable(1, dtype=tf.float32, name='gamma1_0')
    gamma2_ = tf.Variable(1, dtype=tf.float32, name='gamma2_0')

    y_ini = prob.y_
    Y_ini = tf.reshape(y_ini, (-1,E,2*Mt))
    Y_Bt = tf.matmul(tf.maximum(gamma1_,0.1)*W, tf.transpose(Y_ini, perm=[0,2,1]))
    Y_Bt = tf.reshape(tf.transpose(Y_Bt, perm=[0,2,1]), (-1, 2*Nt*E))

    T_list.append(theta_);  T_list.append(thetaex_);    T_list.append(gamma1_);     T_list.append(gamma2_);
    Layer_list.append(theta_);  Layer_list.append(thetaex_);    Layer_list.append(gamma1_);     Layer_list.append(gamma2_);

    T_tuple = tuple(T_list)

    OneOverMt = tf.constant(float(1)/(Mt), dtype=tf.float32)
    OneOverE = tf.constant(float(1)/(E), dtype=tf.float32)
    NOverM = tf.constant(float(Nt)/Mt, dtype=tf.float32)

    rvar_ = tf.reduce_sum(tf.square(y_ini), axis=1, keepdims=True) * OneOverMt * OneOverE + gamma2_ * sigma2/4/N

    (xhat_, dxdr_) = eta(Y_Bt, rvar_, theta_, thetaex_, Nt, N, E, Tg)
    xhat_ = tf.where(tf.greater(xhat_, 2.0), tf.ones_like(xhat_) * 2.0, xhat_)
    xhat_ = tf.where(tf.less(xhat_, -2.0), tf.ones_like(xhat_) * -2.0, xhat_)
    layers.append(('LAMPMMV-{0}, non-linear T=1'.format(shrink), xhat_, (Layer_list),T_tuple,(Y_Bt, rvar_)))

    Vt_ = Y_ini

    for t in range(1, T):
        Layer_list = []

        H_hat = tf.transpose(tf.reshape(xhat_, [-1, E, 2 * N]), perm=[0, 2, 1])
        H_hat = tf.complex(H_hat[:,0:N, :], H_hat[:, N:2 * N, :])
        ind_set = ESPRIT.detect_activity_twc_tf(H_hat, prob.N_u, prob.L_max, prob.E, epsilon=1e-4)

        (doppler_set, trainable_vars) = ESPRIT.esprit_tf2_unmerged_batch_verified_v2_learnable(H_hat, ind_set, prob.L_max, prob.N_block, prob.N_RFchain)
        for paras_i in trainable_vars:
            Layer_list.append(paras_i);  T_list.append(paras_i)

        theta_k = (2.0 * np.pi * doppler_set) / (float(prob.N_block) * float(prob.L_all))

        compensation_factors = tf.complex(tf.cos(theta_k), tf.sin(theta_k))

        factors_expanded = tf.expand_dims(compensation_factors, axis=2)
        factors_tiled = tf.tile(factors_expanded, [1, 1, prob.L_max])
        full_factors_vec = tf.reshape(factors_tiled, [batch_size, N])

        real_scale_vec = tf.real(full_factors_vec)
        imag_scale_vec = tf.imag(full_factors_vec)

        B_r_exp = tf.expand_dims(B_r, 0);   B_i_exp = tf.expand_dims(B_i, 0)
        real_scale_exp = tf.expand_dims(real_scale_vec, 1); imag_scale_exp = tf.expand_dims(imag_scale_vec, 1)

        new_B_r = B_r_exp * real_scale_exp - B_i_exp * imag_scale_exp

        new_B_i = B_r_exp * imag_scale_exp + B_i_exp * real_scale_exp

        top_row = tf.concat([new_B_r, -new_B_i], axis=2)

        bottom_row = tf.concat([new_B_i, new_B_r], axis=2)

        B_comp = tf.concat([top_row, bottom_row], axis=1)

        lambda_clipper = lambda var: tf.clip_by_value(var, -np.inf, 0.0)
        lambda_raw_t = tf.Variable(-2.0,
                                   dtype=tf.float32,
                                   name='lambda_raw_' + str(t),
                                   constraint=lambda_clipper)

        lambda_t = tf.sigmoid(lambda_raw_t)

        if len(dxdr_.get_shape()) == 4:
            dxdr_ = tf.reduce_mean(dxdr_, axis=1)

        theta_ = tf.Variable(theta_init1, dtype=tf.float32, name='theta_' + str(t))
        thetaex_ = tf.Variable(thetaex, dtype=tf.float32, name='thetaex_' + str(t))
        gamma1_ = tf.Variable(1, dtype=tf.float32, name='gamma1_' + str(t))
        gamma2_ = tf.Variable(1, dtype=tf.float32, name='gamma2_' + str(t))
        gamma3_ = tf.Variable(1, dtype=tf.float32, name='gamma3_' + str(t))

        lambda_t_expanded = tf.reshape(lambda_t, [1, 1, 1])
        B_eff_ = (1.0 - lambda_t_expanded) * B_ini + lambda_t_expanded * B_comp
        B_ = B_eff_

        B_H_ = tf.transpose(B_eff_,perm=[0,2,1])

        xhat1_ = tf.reshape(xhat_, (-1, E, 2 * Nt))

        Vt_ = Y_ini - tf.matmul(xhat1_, tf.maximum(gamma3_,0.1)*B_H_)
        Vt_vec_ = tf.reshape(Vt_, (-1,2*Mt*E))

        v2 = tf.maximum(tf.math.divide(tf.norm(Vt_, ord='fro', axis=[-2, -1]), N), eps)
        v2M = tf.tile(tf.expand_dims(tf.expand_dims(v2, axis=-1), axis=-1), [1, 2 * M, 2 * M])
        v2K = tf.tile(tf.expand_dims(tf.expand_dims(v2, axis=-1), axis=-1), [1, 2 * N, 2 * M])

        R = tf.multiply(v2M, tf.matmul(B_, B_H_)) + sigma2 * IM / 2

        L = tf.linalg.cholesky(R)

        I = tf.eye(2 * M, batch_shape=[tf.shape(prob.x_)[0]], dtype='float32')
        L_inv = tf.linalg.triangular_solve(L, I, lower=True)
        RR = tf.matmul(tf.linalg.adjoint(L_inv), L_inv)

        W = tf.multiply(v2K, tf.matmul(B_H_, RR))
        tr = tf.trace(tf.matmul(W, B_))
        tr = tf.tile(tf.expand_dims(tf.expand_dims(tr, axis=-1), axis=-1), [1, 2 * N, 2 * M])
        W = 2 * (N) / tr * W

        rvar_ = tf.reduce_sum(tf.square(Vt_vec_), 1, keepdims=True) * OneOverMt * OneOverE + gamma2_ * sigma2/4/N

        if untied:

            rhat2_ = xhat1_ + tf.transpose(tf.matmul(tf.maximum(gamma1_,0.1)*W, tf.transpose(Vt_, perm=[0,2,1])), perm=[0,2,1])

        else:

            rhat2_ = xhat1_ + tf.transpose(tf.matmul(tf.maximum(gamma1_,0.1)*W, tf.transpose(Vt_, perm=[0,2,1])), perm=[0,2,1])

        T_list.append(theta_);  T_list.append(thetaex_);    T_list.append(gamma1_); T_list.append(gamma2_);    T_list.append(gamma3_); T_list.append(lambda_raw_t)
        Layer_list.append(theta_);  Layer_list.append(thetaex_);    Layer_list.append(gamma1_); Layer_list.append(gamma2_); Layer_list.append(gamma3_); Layer_list.append(lambda_raw_t)

        T_tuple = tuple(T_list)

        (xhat_, dxdr_) = eta(rhat2_, rvar_, theta_, thetaex_, Nt, N, E, Tg)
        xhat_ = tf.where(tf.greater(xhat_, 2.0), tf.ones_like(xhat_) * 2.0, xhat_)
        xhat_ = tf.where(tf.less(xhat_, -2.0), tf.ones_like(xhat_) * -2.0, xhat_)

        layers.append(('LAMPMMV-{0}, non-linear T={1}'.format(shrink,t+1), xhat_, (Layer_list),T_tuple, (rhat2_, rvar_)))

    return layers

def build_CLAMPMMV_TWC21_0417_unv1(prob,T,shrink,untied):

    eta, theta_init = shrinkage.get_shrinkage_function(shrink)
    layers = []
    T_list = []
    Layer_list = []
    A = prob.A
    E = prob.E
    agc = tf.expand_dims(prob.agc_, 1)
    Tg = prob.Tg

    M = prob.M
    N = prob.N
    Nt = N*(Tg+1)
    Mt = M+Tg
    B = A
    B_ = tf.Variable(B, dtype=tf.float32, name='B_0')

    A_com = A[0:M, 0:N] + 1j * A[M:2 * M, 0:N]
    A_com_H = np.transpose(np.conj(A_com))
    B_H = np.zeros([2 * N, 2 * M], dtype=np.float)
    B_H[0:N, 0:M] = np.real(A_com_H);   B_H[0:N, M:2 * M] = -np.imag(A_com_H)
    B_H[N:2 * N, 0:M] = np.imag(A_com_H);   B_H[N:2 * N, M:2 * M] = np.real(A_com_H)

    if getattr(prob, 'iid', True) == False:

        theta_init1 = 2*np.ones((1,N), dtype=np.float32)
    else:

        theta_init1 = 2*np.ones((1), dtype=np.float32)

    thetaex = np.zeros([3]).astype(np.float32)
    thetaex[0] = 1.0
    thetaex[1] = 0.0
    thetaex[2] = 1.0

    theta_ = tf.Variable(theta_init1, dtype=tf.float32, name='theta_0')
    thetaex_ = tf.Variable(thetaex, dtype=tf.float32, name='thetaex_0')

    T_tuple = tuple(T_list)

    y_ini = prob.y_
    Y_ini = tf.reshape(y_ini, (-1,E,2*Mt))

    Y_Bt = tf.matmul(Y_ini, B_)

    Y_Bt = tf.reshape(Y_Bt, (-1, 2*Nt*E))

    T_list.append(theta_);  T_list.append(thetaex_);
    Layer_list.append(theta_);  Layer_list.append(thetaex_)

    T_tuple = tuple(T_list)

    OneOverMt = tf.constant(float(1)/np.sqrt(Mt), dtype=tf.float32)
    OneOverE = tf.constant(float(1)/np.sqrt(E), dtype=tf.float32)
    NOverM = tf.constant((float(Nt)/Mt), dtype=tf.float32)
    rvar_ = tf.reduce_sum(tf.square(y_ini),axis=1,keepdims=True) * OneOverMt*OneOverE
    (xhat_, dxdr_) = eta(Y_Bt, rvar_, theta_, thetaex_, Nt, N, E, Tg)

    layers.append(('LAMPMMV-{0}, non-linear T=1'.format(shrink), xhat_, (theta_,thetaex_,),T_tuple))

    Vt_ = Y_ini

    for t in range(1, T):
        Layer_list = []
        if len(dxdr_.get_shape()) == 4:
            dxdr_ = tf.reduce_mean(dxdr_, axis=1)
        Vt_r = Vt_[:,:,0:Mt]
        Vt_i = Vt_[:,:,Mt:(2*Mt)]

        Vt_1 = tf.concat([Vt_r,Vt_i],2)
        Vt_2 = tf.concat([-Vt_i,Vt_r],2)
        Vt_0 = tf.concat([Vt_1,Vt_2],1)
        Bt_Vt = tf.matmul(tf.transpose(dxdr_,(0,2,1)), Vt_0) * NOverM
        xhat1_ = tf.reshape(xhat_, (-1,E,2*Nt))

        Vt_ = Y_ini - tf.matmul(xhat1_, B_H) + Bt_Vt
        Vt_vec_ = tf.reshape(Vt_, (-1,2*Mt*E))
        rvar_ = tf.reduce_sum(tf.square(Vt_vec_),1,keepdims=True) * OneOverMt*OneOverE
        theta_ = tf.Variable(theta_init1, dtype=tf.float32, name='theta_' + str(t))
        thetaex_ = tf.Variable(thetaex, dtype=tf.float32, name='thetaex_' + str(t))

        T_list.append(theta_);  T_list.append(thetaex_);
        Layer_list.append(theta_);  Layer_list.append(thetaex_)
        T_tuple = tuple(T_list)
        Layer_list.append(theta_);  Layer_list.append(thetaex_)

        if untied:
            B_ = tf.Variable(B, dtype=tf.float32, name='B_' + str(t))

            rhat2_ = xhat1_ + tf.matmul(Vt_, B_)
            rhat2_ = tf.reshape(rhat2_, (-1, 2*Nt*E))

            layers.append(('LAMPMMV-{0}, linear T={1}'.format(shrink, t+1), rhat1_, (B_,)))
        else:

            rhat2_ = xhat1_ + tf.matmul(Vt_, B_)
            rhat2_ = tf.reshape(rhat2_, (-1, 2 * Nt * E))

        (xhat_, dxdr_) = eta(rhat2_, rvar_, theta_, thetaex_, Nt, N, E, Tg)

        layers.append(('LAMPMMV-{0}, non-linear T={1}'.format(shrink,t+1), xhat_, (theta_,thetaex_,),T_tuple))

    return layers

