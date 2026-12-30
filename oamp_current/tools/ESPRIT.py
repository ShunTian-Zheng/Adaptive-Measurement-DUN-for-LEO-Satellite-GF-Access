import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import tensorflow as tf
import numpy as np

def esprit_tf2_unmerged_batch_verified_v2_learnable(Hd_est_c, est_idx_c, L_max, N_block, Ps):
    all_trainable_vars = []

    shape_Hd = tf.shape(Hd_est_c)
    batch_size = shape_Hd[0]
    shape_est_idx = tf.shape(est_idx_c)
    user_num = shape_est_idx[1]
    N = N_block - 1

    H_user_batches = tf.reshape(Hd_est_c, [batch_size, user_num, L_max, Ps * N_block])

    active_mask = tf.cast(est_idx_c, tf.bool)

    active_H_instances = tf.boolean_mask(H_user_batches, active_mask)

    total_active_users = tf.shape(active_H_instances)[0]
    if total_active_users == 0:
        return tf.zeros_like(est_idx_c, dtype=tf.float32)

    row_energies = tf.reduce_sum(tf.square(tf.abs(active_H_instances)), axis=2)
    delay_indices = tf.argmax(row_energies, axis=1, output_type=tf.int32)

    path_vectors = tf.gather(active_H_instances, delay_indices, axis=1, batch_dims=1)
    Gamma_k_hat = tf.reshape(path_vectors, [total_active_users, N_block, Ps])

    x1_k = Gamma_k_hat[:, 0:N, :]
    x2_k = Gamma_k_hat[:, 1:N + 1, :]
    x_k = tf.concat([x1_k, x2_k], axis=1)
    R_xx_k = tf.matmul(x_k, x_k, adjoint_b=True) / tf.cast(Ps, tf.complex64)

    all_eigenvalues = tf.linalg.eigh(R_xx_k)[0]
    sigma2_k_hat = tf.reduce_min(tf.math.real(all_eigenvalues), axis=1)
    noise_term = tf.cast(sigma2_k_hat, tf.complex64)[:, tf.newaxis, tf.newaxis] * tf.eye(2 * N, dtype=tf.complex64)

    noise_subtraction_factor = tf.Variable(tf.constant(0.0), name="noise_subtraction_factor_logit")
    all_trainable_vars.append(noise_subtraction_factor)
    R_xx_k_hat = R_xx_k - tf.cast(noise_subtraction_factor, noise_term.dtype) * noise_term

    D_hat_vals, Us_hat_vecs = tf.linalg.eigh(R_xx_k_hat)

    sort_indices = tf.argsort(tf.math.real(D_hat_vals), axis=1, direction='DESCENDING')
    Us_hat_vecs_sorted = tf.gather(Us_hat_vecs, sort_indices, axis=2, batch_dims=1)
    principal_eigenvectors = Us_hat_vecs_sorted[:, :, 0]

    e_k1 = principal_eigenvectors[:, 0:N]
    e_k2 = principal_eigenvectors[:, N: 2 * N]

    inner_prod = tf.einsum('ai,ai->a', tf.math.conj(e_k1), e_k2)
    phase_diff = tf.math.angle(inner_prod)

    doppler_scale = tf.Variable(1.0, name="doppler_scale")
    doppler_bias = tf.Variable(0.0, name="doppler_bias")
    all_trainable_vars.extend([doppler_scale, doppler_bias])
    uncalibrated_nu_k_hat = tf.cast(N + 1, tf.float32) / (2.0 * np.pi) * phase_diff
    active_nu_k_hat = doppler_scale * uncalibrated_nu_k_hat + doppler_bias

    active_nu_k_hat_round = tf.round(active_nu_k_hat)

    active_indices = tf.where(active_mask)

    output_shape = tf.cast([batch_size, user_num], dtype=tf.int64)

    nu_k_hat_masked = tf.scatter_nd(active_indices, active_nu_k_hat_round, output_shape)

    return nu_k_hat_masked,all_trainable_vars

def detect_activity_twc_batch(H_hat, prob, epsilon=0.008):
    batch_size = H_hat.shape[0]
    L_max = prob.L_max
    N_u = prob.N_u

    normalization_factor = prob.E

    H_energy = np.abs(H_hat) ** 2

    total_energy_per_user = np.reshape(H_energy,[batch_size, N_u, L_max, normalization_factor]).sum(axis=(2, 3))

    avg_channel_energies = total_energy_per_user / normalization_factor

    max_avg_energy = np.max(avg_channel_energies, axis=1, keepdims=True)

    threshold_xi = epsilon * max_avg_energy

    estimated_activity_idx_logical = np.where(avg_channel_energies >= threshold_xi, 1, 0)

    return estimated_activity_idx_logical

def detect_activity_twc_tf(H_hat, N_u, L_max, normalization_factor, epsilon=0.008):
    batch_size = tf.shape(H_hat)[0]

    H_energy = tf.square(tf.abs(H_hat))

    reshaped_energy = tf.reshape(H_energy, [batch_size, N_u, L_max, normalization_factor])

    total_energy_per_user = tf.reduce_sum(reshaped_energy, axis=[2, 3])

    avg_channel_energies = total_energy_per_user / tf.cast(normalization_factor, tf.float32)

    max_avg_energy = tf.reduce_max(avg_channel_energies, axis=1, keepdims=True)

    threshold_xi = epsilon * max_avg_energy

    activity_bool = tf.greater_equal(avg_channel_energies, threshold_xi)

    estimated_activity_idx = tf.cast(activity_bool, dtype=tf.int32)

    return estimated_activity_idx
