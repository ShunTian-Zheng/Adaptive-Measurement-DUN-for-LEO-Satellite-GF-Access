from __future__ import division
from __future__ import print_function
import numpy as np
import numpy.linalg as la
import sys
import mat73
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from scipy.io import savemat, loadmat
import scipy.io as scio
import os
import time
from tools import ESPRIT
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def save_trainable_vars(sess,filename,**kwargs):
    """save a .npz archive in `filename`  with
    the current value of each variable in tf.trainable_variables()
    plus any keyword numpy arrays.
    """
    save={}
    for v in tf.trainable_variables():
        save[str(v.name)] = sess.run(v)
    save.update(kwargs)
    np.savez(filename,**save)

def load_trainable_vars(sess,filename):
    """load a .npz archive and assign the value of each loaded
    ndarray to the trainable variable whose name matches the
    archive key.  Any elements in the archive that do not have
    a corresponding trainable variable will be returned in a dict.
    """
    other={}
    try:
        tv=dict([ (str(v.name),v) for v in tf.trainable_variables() ])
        for k,d in np.load(filename).items():
            if k in tv:
                print('restoring ' + k)
                sess.run(tf.assign( tv[k], d) )
            else:
                other[k] = d
    except IOError:
        pass
    return other

def setup_training(layer_info,prob, trinit=1e-3,refinements=(.5,.1,.01),final_refine=None ):
    """ Given a list of layer info (name,xhat_,newvars),
    create an output list of training operations (name,xhat_,loss_,nmse_,trainop_ ).
    Each layer_info element will be split into one or more output training operations
    based on the presence of newvars and len(refinements)
    """
    losses_=[]
    nmse_=[]
    trainers_=[]
    assert np.array(refinements).min()>0,'all refinements must be in (0,1]'
    assert np.array(refinements).max()<=1,'all refinements must be in (0,1]'

    maskX_ = getattr(prob,'maskX_',1)
    if maskX_ != 1:
        print('masking out inconsequential parts of signal x for nmse reporting')

    tr_ = tf.Variable(trinit,name='tr',trainable=False)
    training_stages=[]

    for name,xhat_,var_list,var_list2 in layer_info:

        nmse_ = tf.reduce_sum(tf.square(xhat_-prob.x_)) / tf.reduce_sum(tf.square(prob.x_))

        if var_list is not None:
            train_ = tf.train.AdamOptimizer(tr_).minimize(nmse_, var_list=var_list)

            training_stages.append((name+' trainrate=1', xhat_, nmse_, nmse_, train_, var_list))

            print(name+' trainrate=1 training stages is appended.')
        for fm in refinements:
            if fm != 1:
                train2_ = tf.train.AdamOptimizer(tr_*fm).minimize(nmse_, var_list=var_list2)
                training_stages.append( (name+' refine trainrate = '+str(fm),xhat_,nmse_,nmse_,train2_,var_list2) )
                print(name + ' refine trainrate = '+str(fm)+' training stages is appended.')
    if final_refine:

        train2_ = tf.train.AdamOptimizer(tr_ * final_refine * 0.05).minimize(nmse_)
        training_stages.append((name + ' final refine2_ ' + str(final_refine), xhat_, nmse_, nmse_, train2_, ()))
        print(name + ' final refine2_ training stages is appended.')
        train2_ = tf.train.AdamOptimizer(tr_ * final_refine * 0.01).minimize(nmse_)
        training_stages.append((name + ' final refine3_ ' + str(final_refine), xhat_, nmse_, nmse_, train2_, ()))
        print(name + ' final refine3_ training stages is appended.')

    return training_stages

def setup_training_probe(layer_info,prob, trinit=1e-3,refinements=(.5,.1,.01),final_refine=None ):
    """ Given a list of layer info (name,xhat_,newvars),
    create an output list of training operations (name,xhat_,loss_,nmse_,trainop_ ).
    Each layer_info element will be split into one or more output training operations
    based on the presence of newvars and len(refinements)
    """
    losses_=[]
    nmse_=[]
    trainers_=[]
    assert np.array(refinements).min()>0,'all refinements must be in (0,1]'
    assert np.array(refinements).max()<=1,'all refinements must be in (0,1]'

    maskX_ = getattr(prob,'maskX_',1)
    if maskX_ != 1:
        print('masking out inconsequential parts of signal x for nmse reporting')

    tr_ = tf.Variable(trinit,name='tr',trainable=False)
    training_stages=[]

    for name,xhat_,var_list,var_list2,probe in layer_info:

        nmse_ = tf.reduce_sum(tf.square(xhat_-prob.x_)) / tf.reduce_sum(tf.square(prob.x_))

        if var_list is not None:
            train_ = tf.train.AdamOptimizer(tr_).minimize(nmse_, var_list=var_list)

            training_stages.append((name+' trainrate=1', xhat_, nmse_, nmse_, train_, var_list,probe))

            print(name+' trainrate=1 training stages is appended.')
        for fm in refinements:
            if fm != 1:
                train2_ = tf.train.AdamOptimizer(tr_*fm).minimize(nmse_, var_list=var_list2)
                training_stages.append((name+' refine trainrate = '+str(fm),xhat_,nmse_,nmse_,train2_,var_list2,probe))
                print(name + ' refine trainrate = '+str(fm)+' training stages is appended.')
    if final_refine:

        train2_ = tf.train.AdamOptimizer(tr_ * final_refine * 0.05).minimize(nmse_)
        training_stages.append((name + ' final refine2_ ' + str(final_refine), xhat_, nmse_, nmse_, train2_, (),probe))
        print(name + ' final refine2_ training stages is appended.')

    return training_stages

def do_training_CMMVC(training_stages,prob,LT,loaddata,savefile,savemodel,ivl=200,maxit=6000,better_wait=6000,batch_size=50):

    """
    ivl:how often should we compute the nmse of the validation set?
    maxit: max number of training iterations
    better_wait:wait this many iterations for an nmse that is better than the prevoius best of the current training session
    """
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.Session(config=config)
    sess.run(tf.global_variables_initializer())

    state = load_trainable_vars(sess, savefile)

    done = state.get('done', [])
    log = str(state.get('log', ''))
    saver = tf.train.Saver()

    N = prob.N
    M = prob.M
    Nt = prob.Nt
    Mt = prob.Mt
    E = prob.E
    Tg = prob.Tg
    T=LT
    trainingsize = 4000
    valsize = 20

    DT = mat73.loadmat(loaddata)

    y_train = DT['y_train'][:,:,1]
    x_train = DT['x_train'][:,:,1]
    y_test = DT['y_test'][:,:,1]
    x_test = DT['x_test'][:,:,1]
    agc_train = DT['agc_train'][:,1]
    agc_test = DT['agc_test'][:, 1]

    batch_size = 20
    print('Dataset has been loaded')

    del DT

    for name,xhat_,loss_,nmse_,train_,var_list in training_stages:
        if name in done:
            print('Already did ' + name + '. Skipping.')
            continue
        if len(var_list):
            describe_var_list = 'extending ' + ','.join([v.name for v in var_list])
        else:
            describe_var_list = 'fine tuning all ' + ','.join([v.name for v in tf.trainable_variables() ])

        print(name + ' ' + describe_var_list)
        nmse_history=[]
        for i in range(maxit+1):

            rand_index = np.random.choice(trainingsize, size=batch_size)
            y_train_batch = y_train[rand_index,:]
            x_train_batch = x_train[rand_index,:]
            agc_train_batch = agc_train[rand_index]

            if i%ivl == 0:
                rand_index = np.random.choice(valsize, size=batch_size)
                nmse = sess.run(nmse_,feed_dict={prob.y_:y_test[rand_index,:],prob.x_:x_test[rand_index,:],prob.agc_:agc_test[rand_index]})
                xhat = sess.run(xhat_, feed_dict={prob.y_:y_test[rand_index,:],prob.x_:x_test[rand_index,:],prob.agc_:agc_test[rand_index]})
                if np.isnan(nmse):
                    raise RuntimeError('nmse is NaN')
                nmse_history = np.append(nmse_history,nmse)
                nmse_dB = 10*np.log10(nmse)
                nmsebest_dB = 10*np.log10(nmse_history.min())
                sys.stdout.write('\ri={i:<6d} nmse={nmse:.6f} dB (best={best:.6f})'.format(i=i,nmse=nmse_dB,best=nmsebest_dB))
                sys.stdout.flush()
                if i%(10*ivl) == 0:
                    print('')
                    age_of_best = len(nmse_history) - nmse_history.argmin() - 1
                    if age_of_best*ivl > better_wait:
                        break
            sess.run(train_,feed_dict={prob.y_:y_train_batch,prob.x_:x_train_batch,prob.agc_:agc_train_batch})

        done = np.append(done,name)

        log =  log+'\n{name} nmse={nmse:.6f} dB in {i} iterations'.format(name=name,nmse=nmse_dB,i=i)

        state['done'] = done
        state['log'] = log
        save_trainable_vars(sess,savefile,**state)

    return sess

def do_testing_CMMVC_mSNR(testing_stages, prob, LT, loaddata, savefile,savefilemat):

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.Session(config=config)
    sess.run(tf.global_variables_initializer())

    state = load_trainable_vars(sess, savefile)
    done = state.get('done', [])
    log = str(state.get('log', ''))
    saver = tf.train.Saver()

    DT = mat73.loadmat(loaddata)
    y_test = DT['y_test_multi_snr'][:,:,0,:]
    x_test = DT['x_test'][:,:,0]
    agc_test = DT['agc_test'][:,0]
    ind_test = DT['ind_test']
    doppler_test = DT['Doppler_test'][:,:,0]
    S_R = DT['S_R']
    valsize = y_test.shape[0]
    num_snr = y_test.shape[-1]
    batch_size = 20
    print('Dataset has been loaded')
    del DT

    nmse_all = np.zeros([num_snr], dtype=np.float32)
    Pe_all = np.zeros([num_snr], dtype=np.float32)

    H_est_all = np.zeros((num_snr, valsize, prob.N, prob.E), dtype=np.complex64)
    ue_est_set = np.zeros((num_snr, valsize, prob.N_u), dtype=np.complex64)

    for snr_idx in range(num_snr):
        nmse1 = np.zeros([valsize])
        Pe = 0
        y_test_snr = y_test[:,:,snr_idx]
        for i, (name, xhat_, loss_, nmse_, train_, var_list, probe) in enumerate(testing_stages):
            if i == len(testing_stages) - 1:
                for j in range(int(valsize / batch_size)):
                    start_idx = j * batch_size
                    end_idx = (j + 1) * batch_size
                    nmse0 = sess.run(nmse_, feed_dict={
                        prob.y_: y_test_snr[start_idx:end_idx, :],
                        prob.x_: x_test[start_idx:end_idx, :]
                    })
                    start_time = time.time()
                    st_x_t = sess.run(xhat_, feed_dict={
                        prob.y_: y_test_snr[start_idx:end_idx, :],
                        prob.x_: x_test[start_idx:end_idx, :]
                    })
                    end_time = time.time()
                    print('Time={times:.6f}s'.format(times=end_time - start_time))
                    nmse1[start_idx:end_idx] = np.sum((st_x_t - x_test[start_idx:end_idx,:]) ** 2, axis=1) / np.sum(x_test[start_idx:end_idx,:] ** 2, axis=1)
                    H_t = np.transpose(np.reshape(st_x_t, [-1, prob.E, 2*prob.N]), axes=[0,2,1])
                    H_t = H_t[:,0:prob.N,:] + 1j*H_t[:,prob.N:2*prob.N,:]
                    H_est_all[snr_idx, start_idx:end_idx, :, :] = H_t
                    H_t_true = np.transpose(np.reshape(x_test[start_idx:end_idx,:], [-1, prob.E, 2 * prob.N]), axes=[0, 2, 1])
                    H_t_true = H_t_true[:, 0:prob.N, :] + 1j * H_t_true[:, prob.N:2 * prob.N, :]
                    ue_est = ESPRIT.detect_activity_twc_batch(H_t, prob, epsilon=5e-3)
                    ue_est_set[snr_idx, start_idx:end_idx, :] = ue_est
                    Pe_persample = np.sum(np.abs(ind_test[start_idx:end_idx, :] - ue_est))
                    Pe = Pe + Pe_persample
        nmse = 10 * np.log10(np.mean(nmse1))
        Pe = Pe / prob.N_u / valsize
        nmse_all[snr_idx] = nmse
        Pe_all[snr_idx] = Pe
        print('SNR {}: nmse(average samples) = {:.6f}dB, Pe = {:.6f}'.format(snr_idx, nmse, Pe))

    if savefilemat is not None:
        H_est_all_np = np.array(H_est_all)
        ue_est_set = np.array(ue_est_set)
        savemat(savefilemat, {'H_est_all': H_est_all_np,'x_test': x_test,'S_R': S_R,'ind_test': ind_test,'h_test_true_real':x_test,'doppler_true':doppler_test,'ue_est':ue_est_set})

    return sess

