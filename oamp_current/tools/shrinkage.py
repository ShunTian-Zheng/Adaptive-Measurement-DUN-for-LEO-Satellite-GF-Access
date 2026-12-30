import numpy as np
import numpy.linalg as la
import re
import math
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
__doc__ = """
This file contains various separable shrinkage functions for use in TensorFlow.
All functions perform shrinkage toward zero on each elements of an input vector
    r = x + w, where x is sparse and w is iid Gaussian noise of a known variance rvar

All shrink_* functions are called with signature

    xhat,dxdr = func(r,rvar,theta)

Hyperparameters are supplied via theta (which has length ranging from 1 to 5)
    shrink_soft_threshold : 1 or 2 parameters
    shrink_bgest : 2 parameters
    shrink_expo : 3 parameters
    shrink_spline : 3 parameters
    shrink_piecwise_linear : 5 parameters

A note about dxdr:
    dxdr is the per-column average derivative of xhat with respect to r.
    So if r is in Real^(NxL),
    then xhat is in Real^(NxL)
    and dxdr is in Real^L
"""

def shrink_csoft_threshold_OAMP_old(r,rvar,theta,thetaex,Nt,Nu,E,Tg):

    tex0 = thetaex[0]
    tex1 = thetaex[1]
    tex2 = thetaex[2]

    r = tf.reshape(r, (-1,2*E,Nt))
    rvar = tf.reshape(rvar, (-1,1,1))
    ts = tf.to_float(E)*rvar

    ts = theta*tf.sqrt(ts)

    ts = tf.maximum(ts,0)

    rp = tf.sqrt(tf.reduce_sum(r*r,axis=1,keepdims=True))
    rmts = rp-ts
    rmtsI = tf.maximum(rmts,0)

    xhat1 = tex0 * (r * rmtsI / rp) - tex1 * r

    xhat = tf.reshape(xhat1, (-1,2*E*Nt))

    teyec = tf.reshape(tf.concat([tf.eye(E),tf.zeros([E,E],dtype=tf.float32)],0), (1,-1,E))
    dxdr1 = tf.reduce_mean(tf.to_float(rmts>0),axis=2,keepdims=True)
    dxdr  = tf.reshape(dxdr1,(-1,1,1))*teyec

    return  (xhat,dxdr)

def shrink_sbgest_MMV(r,rvar,theta,thetaex,Nt,Nu,E,Tg):
    """Bernoulli-Gaussian MMSE estimator
    Perform MMSE estimation E[x|r]
    for x ~ BernoulliGaussian(lambda,xvar1)
        r|x ~ Normal(x,rvar)

    The parameters theta[0],theta[1] represent
        The variance of non-zero x[i]
            xvar1 = abs(theta[0])
        The probability of nonzero x[i]
            lamba = 1/(exp(theta[1])+1)
    """

    xvar1 = tf.reshape(abs(theta[0,...]), (1,1,-1))
    loglam = tf.reshape(theta[1,...], (1,1,-1))
    tex0 = thetaex[0]
    tex1 = thetaex[1]
    tex2 = thetaex[2]
    rvar = tf.reshape(rvar, (-1,1,1))
    beta = xvar1/(xvar1+rvar)
    r = tf.reshape(r,(-1,2*E,Nt))

    c11 = (1+xvar1/rvar)**E
    q1e = tf.reduce_sum(r*r,axis=1,keepdims=True)*beta/rvar
    q1e = tf.maximum(q1e,float(-40))
    q1e = tf.minimum(q1e,float(40))
    q1  = tf.exp(q1e)
    q11 = tf.reshape(q1, (-1,1,Nu,Tg+1))
    t1 = tf.ones([1,1,1,Tg+1], dtype=tf.float32)
    Q = tf.reshape((tf.reduce_sum(q11, axis=3, keepdims=True)*t1),(-1,1,Nt) ) + c11*loglam
    q1Q = q1/Q

    xhat1 = r*q1Q*beta
    xhat1 = tex0*xhat1 - tex1*r
    xhat = tf.reshape(xhat1, (-1,2*E*Nt))

    rt = tf.reshape(r, (-1,E,2,Nt))
    rt11 = tf.transpose(rt, (0,3,1,2))
    rt11_rc = tf.reshape(rt11[:,:,:,0], (-1,Nt,E,1))
    rt11_rr = tf.reshape(rt11_rc, (-1,Nt,1,E))
    rt11_ic = tf.reshape(rt11[:,:,:,1], (-1,Nt,E,1))
    rt11_ir = tf.reshape(rt11_ic, (-1,Nt,1,E))

    rhr_r = rt11_rc*rt11_rr + rt11_ic*rt11_ir
    rhr_i = rt11_rc*rt11_ir - rt11_ic*rt11_rr
    rhr = tf.concat([rhr_r,rhr_i],2)
    rhr = rhr*tf.reshape(beta/rvar,(-1,1,1,1))
    teyec = tf.reshape(tf.concat([tf.eye(E),tf.zeros([E,E],dtype=tf.float32)],0), (1,1,-1,E))
    q1Q4 = tf.reshape(q1Q,(-1,Nt,1,1))
    dxdr1 = (teyec*q1Q4 + rhr*q1Q4 - rhr*(q1Q4**2))*tf.reshape(beta,(-1,1,1,1))
    dxdr2 = tex2*(tex0*dxdr1 - tex1*teyec)

    dxdr = tf.reduce_mean(dxdr2,axis=1,keepdims=False)

    return (xhat, dxdr)

def get_shrinkage_function(name):
    """Return a shrinkage function used by the selected train and test runs."""
    functions = {
        'sbgMMV': (shrink_sbgest_MMV, np.array([[1.], [(1.0 - 0.05) / 0.0125]])),
        'cstMMV_OAMP': (shrink_csoft_threshold_OAMP_old, np.array([1.0])),
    }
    try:
        return functions[name]
    except KeyError as error:
        raise ValueError('unrecognized shrink function %s' % name) from error
