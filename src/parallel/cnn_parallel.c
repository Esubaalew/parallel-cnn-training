/**
 * cnn_parallel.c - Hybrid MPI+OpenMP Parallel CNN Implementation
 * 
 * Implements data-parallel distributed training using:
 *   - MPI for inter-process communication (gradient synchronization)
 *   - OpenMP for intra-process parallelization (computation)
 * 
 * Parallelization Strategy:
 *   1. Data Parallelism: Training data is partitioned across MPI processes
 *   2. Each process maintains a full model replica
 *   3. Gradients are synchronized via MPI_Allreduce (synchronous SGD)
 *   4. OpenMP parallelizes convolution, pooling, and FC layer computations
 */

#include <mpi.h>

#ifdef NOPENMP
    #define omp_get_num_threads() 1
    #define omp_get_max_threads() 1
#else
    #include <omp.h>
#endif

#include "../../include/common.h"
#include "../../include/cnn.h"
#include "../../include/mnist.h"

/* ============================================================================
 * OpenMP-Parallelized Operations
 * ============================================================================ */

/**
 * Initialize CNN parameters with Xavier initialization
 * Uses sequential random number generation for reproducibility across all processes
 */
void init_params_omp(CNNParams *params, unsigned int seed) {
    srand(seed);
    
    int fan_in = INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    int fan_out = CONV1_FILTERS * CONV1_KERNEL * CONV1_KERNEL;
    for (int i = 0; i < CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL; i++) {
        double limit = sqrt(6.0 / (fan_in + fan_out));
        params->conv1_weights[i] = ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        params->conv1_bias[i] = 0.0;
    }
    
    fan_in = CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    fan_out = CONV2_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    for (int i = 0; i < CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL; i++) {
        double limit = sqrt(6.0 / (fan_in + fan_out));
        params->conv2_weights[i] = ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        params->conv2_bias[i] = 0.0;
    }
    
    fan_in = FLATTEN_SIZE;
    fan_out = FC_HIDDEN;
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        double limit = sqrt(6.0 / (fan_in + fan_out));
        params->fc1_weights[i] = ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        params->fc1_bias[i] = 0.0;
    }
    
    fan_in = FC_HIDDEN;
    fan_out = NUM_CLASSES;
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        double limit = sqrt(6.0 / (fan_in + fan_out));
        params->fc2_weights[i] = ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        params->fc2_bias[i] = 0.0;
    }
}

/**
 * 2D Convolution with OpenMP parallelization
 */
void conv2d_forward_omp(const double *input, double *output,
                        const double *weights, const double *bias,
                        int in_h, int in_w, int in_c, int out_c, int kernel_size) {
    int out_h = in_h - kernel_size + 1;
    int out_w = in_w - kernel_size + 1;
    
    #pragma omp parallel for collapse(2)
    for (int oc = 0; oc < out_c; oc++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                double sum = bias[oc];
                
                for (int ic = 0; ic < in_c; ic++) {
                    for (int kh = 0; kh < kernel_size; kh++) {
                        for (int kw = 0; kw < kernel_size; kw++) {
                            int ih = oh + kh;
                            int iw = ow + kw;
                            int input_idx = ic * in_h * in_w + ih * in_w + iw;
                            int weight_idx = oc * in_c * kernel_size * kernel_size +
                                           ic * kernel_size * kernel_size +
                                           kh * kernel_size + kw;
                            sum += input[input_idx] * weights[weight_idx];
                        }
                    }
                }
                
                int output_idx = oc * out_h * out_w + oh * out_w + ow;
                output[output_idx] = sum;
            }
        }
    }
}

/**
 * Max pooling with OpenMP parallelization
 */
void maxpool_forward_omp(const double *input, double *output, int *indices,
                         int h, int w, int c, int pool_size) {
    int out_h = h / pool_size;
    int out_w = w / pool_size;
    
    #pragma omp parallel for collapse(2)
    for (int ch = 0; ch < c; ch++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                double max_val = -DBL_MAX;
                int max_idx = 0;
                
                for (int ph = 0; ph < pool_size; ph++) {
                    for (int pw = 0; pw < pool_size; pw++) {
                        int ih = oh * pool_size + ph;
                        int iw = ow * pool_size + pw;
                        int input_idx = ch * h * w + ih * w + iw;
                        
                        if (input[input_idx] > max_val) {
                            max_val = input[input_idx];
                            max_idx = input_idx;
                        }
                    }
                }
                
                int output_idx = ch * out_h * out_w + oh * out_w + ow;
                output[output_idx] = max_val;
                indices[output_idx] = max_idx;
            }
        }
    }
}

/**
 * Fully connected layer forward with OpenMP
 */
void fc_forward_omp(const double *input, double *output,
                    const double *weights, const double *bias,
                    int in_size, int out_size) {
    #pragma omp parallel for
    for (int o = 0; o < out_size; o++) {
        double sum = bias[o];
        for (int i = 0; i < in_size; i++) {
            sum += input[i] * weights[i * out_size + o];
        }
        output[o] = sum;
    }
}

/**
 * ReLU activation with OpenMP
 */
void relu_forward_omp(double *data, int size) {
    #pragma omp parallel for
    for (int i = 0; i < size; i++) {
        if (data[i] < 0) data[i] = 0;
    }
}

/**
 * Softmax activation (not parallelized - small size)
 */
void softmax_forward_local(const double *input, double *output, int size) {
    double max_val = input[0];
    for (int i = 1; i < size; i++) {
        if (input[i] > max_val) max_val = input[i];
    }
    
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        output[i] = exp(input[i] - max_val);
        sum += output[i];
    }
    
    for (int i = 0; i < size; i++) {
        output[i] /= sum;
    }
}

/**
 * Complete forward pass with OpenMP parallelization
 */
void cnn_forward_omp(const double *input, const CNNParams *params, CNNActivations *act) {
    memcpy(act->input, input, INPUT_HEIGHT * INPUT_WIDTH * sizeof(double));
    
    conv2d_forward_omp(act->input, act->conv1_out,
                       params->conv1_weights, params->conv1_bias,
                       INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS,
                       CONV1_FILTERS, CONV1_KERNEL);
    relu_forward_omp(act->conv1_out, CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W);
    
    maxpool_forward_omp(act->conv1_out, act->pool1_out, act->pool1_idx,
                        CONV1_OUT_H, CONV1_OUT_W, CONV1_FILTERS, POOL_SIZE);
    
    conv2d_forward_omp(act->pool1_out, act->conv2_out,
                       params->conv2_weights, params->conv2_bias,
                       POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS,
                       CONV2_FILTERS, CONV2_KERNEL);
    relu_forward_omp(act->conv2_out, CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W);
    
    maxpool_forward_omp(act->conv2_out, act->pool2_out, act->pool2_idx,
                        CONV2_OUT_H, CONV2_OUT_W, CONV2_FILTERS, POOL_SIZE);
    
    memcpy(act->flatten, act->pool2_out, FLATTEN_SIZE * sizeof(double));
    
    fc_forward_omp(act->flatten, act->fc1_out,
                   params->fc1_weights, params->fc1_bias,
                   FLATTEN_SIZE, FC_HIDDEN);
    relu_forward_omp(act->fc1_out, FC_HIDDEN);
    
    fc_forward_omp(act->fc1_out, act->fc2_out,
                   params->fc2_weights, params->fc2_bias,
                   FC_HIDDEN, NUM_CLASSES);
    
    softmax_forward_local(act->fc2_out, act->softmax_out, NUM_CLASSES);
}

/* ============================================================================
 * OpenMP-Parallelized Backward Pass
 * ============================================================================ */

void cross_entropy_softmax_backward_local(const double *softmax_out, int label,
                                          double *grad_out, int size) {
    for (int i = 0; i < size; i++) {
        grad_out[i] = softmax_out[i];
    }
    grad_out[label] -= 1.0;
}

void fc_backward_omp(const double *grad_output, const double *input,
                     const double *weights, double *grad_input,
                     double *grad_weights, double *grad_bias,
                     int in_size, int out_size) {
    for (int o = 0; o < out_size; o++) {
        grad_bias[o] += grad_output[o];
    }
    
    #pragma omp parallel for
    for (int i = 0; i < in_size; i++) {
        double grad_i = 0.0;
        for (int o = 0; o < out_size; o++) {
            grad_weights[i * out_size + o] += input[i] * grad_output[o];
            if (grad_input) {
                grad_i += weights[i * out_size + o] * grad_output[o];
            }
        }
        if (grad_input) {
            grad_input[i] = grad_i;
        }
    }
}

void relu_backward_omp(const double *grad_output, const double *forward_input,
                       double *grad_input, int size) {
    #pragma omp parallel for
    for (int i = 0; i < size; i++) {
        grad_input[i] = (forward_input[i] > 0) ? grad_output[i] : 0.0;
    }
}

void maxpool_backward_omp(const double *grad_output, const int *indices,
                          double *grad_input, int h, int w, int c, int pool_size) {
    int out_h = h / pool_size;
    int out_w = w / pool_size;
    
    memset(grad_input, 0, c * h * w * sizeof(double));
    
    for (int ch = 0; ch < c; ch++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int output_idx = ch * out_h * out_w + oh * out_w + ow;
                int max_idx = indices[output_idx];
                grad_input[max_idx] += grad_output[output_idx];
            }
        }
    }
}

void conv2d_backward_omp(const double *grad_output, const double *input,
                         const double *weights, double *grad_input,
                         double *grad_weights, double *grad_bias,
                         int in_h, int in_w, int in_c, int out_c, int kernel_size) {
    int out_h = in_h - kernel_size + 1;
    int out_w = in_w - kernel_size + 1;
    
    if (grad_input) {
        memset(grad_input, 0, in_c * in_h * in_w * sizeof(double));
    }
    
    for (int oc = 0; oc < out_c; oc++) {
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int output_idx = oc * out_h * out_w + oh * out_w + ow;
                grad_bias[oc] += grad_output[output_idx];
            }
        }
        
        #pragma omp parallel for collapse(2)
        for (int oh = 0; oh < out_h; oh++) {
            for (int ow = 0; ow < out_w; ow++) {
                int output_idx = oc * out_h * out_w + oh * out_w + ow;
                double grad_out_val = grad_output[output_idx];
                
                for (int ic = 0; ic < in_c; ic++) {
                    for (int kh = 0; kh < kernel_size; kh++) {
                        for (int kw = 0; kw < kernel_size; kw++) {
                            int ih = oh + kh;
                            int iw = ow + kw;
                            int input_idx = ic * in_h * in_w + ih * in_w + iw;
                            int weight_idx = oc * in_c * kernel_size * kernel_size +
                                           ic * kernel_size * kernel_size +
                                           kh * kernel_size + kw;
                            
                            #pragma omp atomic
                            grad_weights[weight_idx] += input[input_idx] * grad_out_val;
                            
                            if (grad_input) {
                                #pragma omp atomic
                                grad_input[input_idx] += weights[weight_idx] * grad_out_val;
                            }
                        }
                    }
                }
            }
        }
    }
}

/**
 * Complete backward pass with OpenMP parallelization
 */
void cnn_backward_omp(int label, const CNNParams *params,
                      const CNNActivations *act, CNNGradients *grads) {
    double *grad_fc2_out = (double*)calloc(NUM_CLASSES, sizeof(double));
    double *grad_fc1_out = (double*)calloc(FC_HIDDEN, sizeof(double));
    double *grad_fc1_pre_relu = (double*)calloc(FC_HIDDEN, sizeof(double));
    double *grad_flatten = (double*)calloc(FLATTEN_SIZE, sizeof(double));
    double *grad_pool2_out = (double*)calloc(CONV2_FILTERS * POOL2_OUT_H * POOL2_OUT_W, sizeof(double));
    double *grad_conv2_out = (double*)calloc(CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W, sizeof(double));
    double *grad_conv2_pre_relu = (double*)calloc(CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W, sizeof(double));
    double *grad_pool1_out = (double*)calloc(CONV1_FILTERS * POOL1_OUT_H * POOL1_OUT_W, sizeof(double));
    double *grad_conv1_out = (double*)calloc(CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W, sizeof(double));
    double *grad_conv1_pre_relu = (double*)calloc(CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W, sizeof(double));
    
    cross_entropy_softmax_backward_local(act->softmax_out, label, grad_fc2_out, NUM_CLASSES);
    
    fc_backward_omp(grad_fc2_out, act->fc1_out, params->fc2_weights,
                    grad_fc1_out, grads->fc2_weights, grads->fc2_bias,
                    FC_HIDDEN, NUM_CLASSES);
    
    double *fc1_pre_relu = (double*)calloc(FC_HIDDEN, sizeof(double));
    fc_forward_omp(act->flatten, fc1_pre_relu, params->fc1_weights, params->fc1_bias,
                   FLATTEN_SIZE, FC_HIDDEN);
    relu_backward_omp(grad_fc1_out, fc1_pre_relu, grad_fc1_pre_relu, FC_HIDDEN);
    free(fc1_pre_relu);
    
    fc_backward_omp(grad_fc1_pre_relu, act->flatten, params->fc1_weights,
                    grad_flatten, grads->fc1_weights, grads->fc1_bias,
                    FLATTEN_SIZE, FC_HIDDEN);
    
    memcpy(grad_pool2_out, grad_flatten, FLATTEN_SIZE * sizeof(double));
    
    maxpool_backward_omp(grad_pool2_out, act->pool2_idx, grad_conv2_out,
                         CONV2_OUT_H, CONV2_OUT_W, CONV2_FILTERS, POOL_SIZE);
    
    double *conv2_pre_relu = (double*)calloc(CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W, sizeof(double));
    conv2d_forward_omp(act->pool1_out, conv2_pre_relu, params->conv2_weights, params->conv2_bias,
                       POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS, CONV2_FILTERS, CONV2_KERNEL);
    relu_backward_omp(grad_conv2_out, conv2_pre_relu, grad_conv2_pre_relu,
                      CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W);
    free(conv2_pre_relu);
    
    conv2d_backward_omp(grad_conv2_pre_relu, act->pool1_out, params->conv2_weights,
                        grad_pool1_out, grads->conv2_weights, grads->conv2_bias,
                        POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS, CONV2_FILTERS, CONV2_KERNEL);
    
    maxpool_backward_omp(grad_pool1_out, act->pool1_idx, grad_conv1_out,
                         CONV1_OUT_H, CONV1_OUT_W, CONV1_FILTERS, POOL_SIZE);
    
    double *conv1_pre_relu = (double*)calloc(CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W, sizeof(double));
    conv2d_forward_omp(act->input, conv1_pre_relu, params->conv1_weights, params->conv1_bias,
                       INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS, CONV1_FILTERS, CONV1_KERNEL);
    relu_backward_omp(grad_conv1_out, conv1_pre_relu, grad_conv1_pre_relu,
                      CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W);
    free(conv1_pre_relu);
    
    conv2d_backward_omp(grad_conv1_pre_relu, act->input, params->conv1_weights,
                        NULL, grads->conv1_weights, grads->conv1_bias,
                        INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS, CONV1_FILTERS, CONV1_KERNEL);
    
    free(grad_fc2_out);
    free(grad_fc1_out);
    free(grad_fc1_pre_relu);
    free(grad_flatten);
    free(grad_pool2_out);
    free(grad_conv2_out);
    free(grad_conv2_pre_relu);
    free(grad_pool1_out);
    free(grad_conv1_out);
    free(grad_conv1_pre_relu);
}

/* ============================================================================
 * MPI Communication Utilities
 * ============================================================================ */

/**
 * Get total number of gradient values
 */
static int get_gradient_size(void) {
    return CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL + CONV1_FILTERS +
           CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL + CONV2_FILTERS +
           FLATTEN_SIZE * FC_HIDDEN + FC_HIDDEN +
           FC_HIDDEN * NUM_CLASSES + NUM_CLASSES;
}

/**
 * Pack gradients into a flat buffer for MPI communication
 */
static void pack_gradients(const CNNGradients *grads, double *buffer) {
    int offset = 0;
    
    int conv1_w_size = CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    memcpy(buffer + offset, grads->conv1_weights, conv1_w_size * sizeof(double));
    offset += conv1_w_size;
    
    memcpy(buffer + offset, grads->conv1_bias, CONV1_FILTERS * sizeof(double));
    offset += CONV1_FILTERS;
    
    int conv2_w_size = CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    memcpy(buffer + offset, grads->conv2_weights, conv2_w_size * sizeof(double));
    offset += conv2_w_size;
    
    memcpy(buffer + offset, grads->conv2_bias, CONV2_FILTERS * sizeof(double));
    offset += CONV2_FILTERS;
    
    memcpy(buffer + offset, grads->fc1_weights, FLATTEN_SIZE * FC_HIDDEN * sizeof(double));
    offset += FLATTEN_SIZE * FC_HIDDEN;
    
    memcpy(buffer + offset, grads->fc1_bias, FC_HIDDEN * sizeof(double));
    offset += FC_HIDDEN;
    
    memcpy(buffer + offset, grads->fc2_weights, FC_HIDDEN * NUM_CLASSES * sizeof(double));
    offset += FC_HIDDEN * NUM_CLASSES;
    
    memcpy(buffer + offset, grads->fc2_bias, NUM_CLASSES * sizeof(double));
}

/**
 * Unpack gradients from a flat buffer
 */
static void unpack_gradients(const double *buffer, CNNGradients *grads) {
    int offset = 0;
    
    int conv1_w_size = CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    memcpy(grads->conv1_weights, buffer + offset, conv1_w_size * sizeof(double));
    offset += conv1_w_size;
    
    memcpy(grads->conv1_bias, buffer + offset, CONV1_FILTERS * sizeof(double));
    offset += CONV1_FILTERS;
    
    int conv2_w_size = CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    memcpy(grads->conv2_weights, buffer + offset, conv2_w_size * sizeof(double));
    offset += conv2_w_size;
    
    memcpy(grads->conv2_bias, buffer + offset, CONV2_FILTERS * sizeof(double));
    offset += CONV2_FILTERS;
    
    memcpy(grads->fc1_weights, buffer + offset, FLATTEN_SIZE * FC_HIDDEN * sizeof(double));
    offset += FLATTEN_SIZE * FC_HIDDEN;
    
    memcpy(grads->fc1_bias, buffer + offset, FC_HIDDEN * sizeof(double));
    offset += FC_HIDDEN;
    
    memcpy(grads->fc2_weights, buffer + offset, FC_HIDDEN * NUM_CLASSES * sizeof(double));
    offset += FC_HIDDEN * NUM_CLASSES;
    
    memcpy(grads->fc2_bias, buffer + offset, NUM_CLASSES * sizeof(double));
}

/**
 * Synchronize gradients across all MPI processes using Allreduce
 */
static void sync_gradients_mpi(CNNGradients *grads, double *send_buf, double *recv_buf, int grad_size) {
    pack_gradients(grads, send_buf);
    
    MPI_Allreduce(send_buf, recv_buf, grad_size, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    
    unpack_gradients(recv_buf, grads);
}

/* ============================================================================
 * SGD Update with OpenMP
 * ============================================================================ */

void sgd_update_omp(CNNParams *params, const CNNGradients *grads,
                    double lr, int batch_size, int world_size) {
    double scale = lr / (batch_size * world_size);
    
    int conv1_size = CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    #pragma omp parallel for
    for (int i = 0; i < conv1_size; i++) {
        params->conv1_weights[i] -= scale * grads->conv1_weights[i];
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        params->conv1_bias[i] -= scale * grads->conv1_bias[i];
    }
    
    int conv2_size = CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    #pragma omp parallel for
    for (int i = 0; i < conv2_size; i++) {
        params->conv2_weights[i] -= scale * grads->conv2_weights[i];
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        params->conv2_bias[i] -= scale * grads->conv2_bias[i];
    }
    
    #pragma omp parallel for
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        params->fc1_weights[i] -= scale * grads->fc1_weights[i];
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        params->fc1_bias[i] -= scale * grads->fc1_bias[i];
    }
    
    #pragma omp parallel for
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        params->fc2_weights[i] -= scale * grads->fc2_weights[i];
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        params->fc2_bias[i] -= scale * grads->fc2_bias[i];
    }
}

/* ============================================================================
 * Loss and Metrics
 * ============================================================================ */

static double cross_entropy_loss_local(const double *softmax_out, int label) {
    double p = softmax_out[label];
    if (p < 1e-15) p = 1e-15;
    return -log(p);
}

static int get_prediction_local(const double *softmax_out) {
    int pred = 0;
    double max_prob = softmax_out[0];
    for (int i = 1; i < NUM_CLASSES; i++) {
        if (softmax_out[i] > max_prob) {
            max_prob = softmax_out[i];
            pred = i;
        }
    }
    return pred;
}

/**
 * Evaluate model on local dataset partition
 */
static void evaluate_local(CNNParams *params, Dataset *dataset,
                           double *loss_out, int *correct_out, int *total_out) {
    CNNActivations *act = alloc_activations();
    double total_loss = 0.0;
    int correct = 0;
    
    for (int i = 0; i < dataset->n_samples; i++) {
        cnn_forward_omp(&dataset->images[i * INPUT_SIZE], params, act);
        total_loss += cross_entropy_loss_local(act->softmax_out, dataset->labels[i]);
        if (get_prediction_local(act->softmax_out) == dataset->labels[i]) {
            correct++;
        }
    }
    
    *loss_out = total_loss;
    *correct_out = correct;
    *total_out = dataset->n_samples;
    
    free_activations(act);
}

/* ============================================================================
 * Gradient Accumulation with OpenMP
 * ============================================================================ */

void accumulate_gradients_omp(CNNGradients *acc, const CNNGradients *grads) {
    int conv1_size = CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    #pragma omp parallel for
    for (int i = 0; i < conv1_size; i++) {
        acc->conv1_weights[i] += grads->conv1_weights[i];
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        acc->conv1_bias[i] += grads->conv1_bias[i];
    }
    
    int conv2_size = CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    #pragma omp parallel for
    for (int i = 0; i < conv2_size; i++) {
        acc->conv2_weights[i] += grads->conv2_weights[i];
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        acc->conv2_bias[i] += grads->conv2_bias[i];
    }
    
    #pragma omp parallel for
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        acc->fc1_weights[i] += grads->fc1_weights[i];
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        acc->fc1_bias[i] += grads->fc1_bias[i];
    }
    
    #pragma omp parallel for
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        acc->fc2_weights[i] += grads->fc2_weights[i];
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        acc->fc2_bias[i] += grads->fc2_bias[i];
    }
}

/* ============================================================================
 * Main Entry Point
 * ============================================================================ */

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    
    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    
    int num_threads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        num_threads = omp_get_num_threads();
    }
    
    int total_samples = 10000;
    int epochs = DEFAULT_EPOCHS;
    int batch_size = DEFAULT_BATCH_SIZE;
    double learning_rate = DEFAULT_LR;
    unsigned int seed = 42;
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            total_samples = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            epochs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) {
            batch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            learning_rate = atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = atoi(argv[++i]);
        }
    }
    
    if (world_rank == 0) {
        printf("=======================================================\n");
        printf("   Hybrid MPI+OpenMP Parallel CNN Training\n");
        printf("=======================================================\n\n");
        printf("Parallelization Configuration:\n");
        printf("  MPI Processes:   %d\n", world_size);
        printf("  OpenMP Threads:  %d (per process)\n", num_threads);
        printf("  Total Workers:   %d\n\n", world_size * num_threads);
        printf("Training Configuration:\n");
        printf("  Total Samples:   %d\n", total_samples);
        printf("  Samples/Process: %d\n", total_samples / world_size);
        printf("  Epochs:          %d\n", epochs);
        printf("  Batch Size:      %d\n", batch_size);
        printf("  Learning Rate:   %.4f\n", learning_rate);
        printf("  Random Seed:     %u\n", seed);
        printf("  Total Params:    %d\n\n", get_total_params());
    }
    
    Dataset *full_data = NULL;
    int samples_per_proc = total_samples / world_size;
    int local_seed = seed + world_rank * 1000;
    
    if (world_rank == 0) {
        full_data = load_mnist("data/mnist/train-images-idx3-ubyte", 
                               "data/mnist/train-labels-idx1-ubyte");
    }
    
    int have_real_data = (full_data != NULL) ? 1 : 0;
    MPI_Bcast(&have_real_data, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    Dataset *local_data = NULL;
    
    if (have_real_data) {
        if (world_rank == 0) {
            shuffle_dataset(full_data, seed);
            if (total_samples < full_data->n_samples) {
                full_data->n_samples = total_samples;
            }
            samples_per_proc = full_data->n_samples / world_size;
            printf("Using real MNIST dataset.\n\n");
        }
        
        MPI_Bcast(&samples_per_proc, 1, MPI_INT, 0, MPI_COMM_WORLD);
        
        local_data = (Dataset*)malloc(sizeof(Dataset));
        local_data->n_samples = samples_per_proc;
        local_data->images = (double*)malloc(samples_per_proc * INPUT_SIZE * sizeof(double));
        local_data->labels = (int*)malloc(samples_per_proc * sizeof(int));
        
        if (world_rank == 0) {
            for (int r = 1; r < world_size; r++) {
                int start = r * samples_per_proc;
                MPI_Send(&full_data->images[start * INPUT_SIZE], 
                         samples_per_proc * INPUT_SIZE, MPI_DOUBLE, r, 0, MPI_COMM_WORLD);
                MPI_Send(&full_data->labels[start], 
                         samples_per_proc, MPI_INT, r, 1, MPI_COMM_WORLD);
            }
            memcpy(local_data->images, full_data->images, 
                   samples_per_proc * INPUT_SIZE * sizeof(double));
            memcpy(local_data->labels, full_data->labels, 
                   samples_per_proc * sizeof(int));
            free_dataset(full_data);
        } else {
            MPI_Recv(local_data->images, samples_per_proc * INPUT_SIZE, 
                     MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(local_data->labels, samples_per_proc, 
                     MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    } else {
        if (world_rank == 0) {
            printf("MNIST files not found, using synthetic data.\n");
            printf("To use real MNIST, run: ./scripts/download_mnist.sh\n\n");
        }
        local_data = generate_synthetic_mnist(samples_per_proc, local_seed);
        shuffle_dataset(local_data, local_seed);
    }
    
    Dataset *train_data, *val_data;
    split_dataset(local_data, &train_data, &val_data, 0.8);
    
    if (world_rank == 0) {
        printf("Data Distribution:\n");
        printf("  Local train samples: %d\n", train_data->n_samples);
        printf("  Local val samples:   %d\n\n", val_data->n_samples);
    }
    
    CNNParams *params = alloc_params();
    init_params_omp(params, seed);
    
    int grad_size = get_gradient_size();
    double *param_buffer = (double*)malloc(grad_size * sizeof(double));
    
    if (world_rank == 0) {
        CNNGradients temp_grads;
        temp_grads.conv1_weights = params->conv1_weights;
        temp_grads.conv1_bias = params->conv1_bias;
        temp_grads.conv2_weights = params->conv2_weights;
        temp_grads.conv2_bias = params->conv2_bias;
        temp_grads.fc1_weights = params->fc1_weights;
        temp_grads.fc1_bias = params->fc1_bias;
        temp_grads.fc2_weights = params->fc2_weights;
        temp_grads.fc2_bias = params->fc2_bias;
        pack_gradients(&temp_grads, param_buffer);
    }
    
    MPI_Bcast(param_buffer, grad_size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
    if (world_rank != 0) {
        CNNGradients temp_grads;
        temp_grads.conv1_weights = params->conv1_weights;
        temp_grads.conv1_bias = params->conv1_bias;
        temp_grads.conv2_weights = params->conv2_weights;
        temp_grads.conv2_bias = params->conv2_bias;
        temp_grads.fc1_weights = params->fc1_weights;
        temp_grads.fc1_bias = params->fc1_bias;
        temp_grads.fc2_weights = params->fc2_weights;
        temp_grads.fc2_bias = params->fc2_bias;
        unpack_gradients(param_buffer, &temp_grads);
    }
    
    free(param_buffer);
    
    CNNGradients *batch_grads = alloc_gradients();
    CNNGradients *sample_grads = alloc_gradients();
    double *send_buffer = (double*)malloc(grad_size * sizeof(double));
    double *recv_buffer = (double*)malloc(grad_size * sizeof(double));
    
    CNNActivations *act = alloc_activations();
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    if (world_rank == 0) {
        printf("Training...\n");
        printf("-------------------------------------------------------\n");
        printf("Epoch  | Train Loss | Val Loss | Val Acc  | Time (s)\n");
        printf("-------------------------------------------------------\n");
    }
    
    double total_train_time = 0.0;
    double epoch_start_time, epoch_time;
    
    for (int epoch = 1; epoch <= epochs; epoch++) {
        MPI_Barrier(MPI_COMM_WORLD);
        epoch_start_time = MPI_Wtime();
        
        double local_train_loss = 0.0;
        int n_batches = (train_data->n_samples + batch_size - 1) / batch_size;
        
        for (int batch = 0; batch < n_batches; batch++) {
            int start_idx = batch * batch_size;
            int end_idx = start_idx + batch_size;
            if (end_idx > train_data->n_samples) end_idx = train_data->n_samples;
            int actual_batch_size = end_idx - start_idx;
            
            zero_gradients(batch_grads);
            
            for (int i = start_idx; i < end_idx; i++) {
                cnn_forward_omp(&train_data->images[i * INPUT_SIZE], params, act);
                local_train_loss += cross_entropy_loss_local(act->softmax_out, train_data->labels[i]);
                
                zero_gradients(sample_grads);
                cnn_backward_omp(train_data->labels[i], params, act, sample_grads);
                
                accumulate_gradients_omp(batch_grads, sample_grads);
            }
            
            sync_gradients_mpi(batch_grads, send_buffer, recv_buffer, grad_size);
            
            sgd_update_omp(params, batch_grads, learning_rate, actual_batch_size, world_size);
        }
        
        double local_val_loss;
        int local_correct, local_total;
        evaluate_local(params, val_data, &local_val_loss, &local_correct, &local_total);
        
        double global_train_loss, global_val_loss;
        int global_correct, global_total;
        
        MPI_Reduce(&local_train_loss, &global_train_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_val_loss, &global_val_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_correct, &global_correct, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&local_total, &global_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        
        MPI_Barrier(MPI_COMM_WORLD);
        epoch_time = MPI_Wtime() - epoch_start_time;
        total_train_time += epoch_time;
        
        if (world_rank == 0) {
            global_train_loss /= (train_data->n_samples * world_size);
            global_val_loss /= global_total;
            double global_acc = (double)global_correct / global_total;
            
            printf("%5d  | %10.4f | %8.4f | %7.2f%% | %8.3f\n",
                   epoch, global_train_loss, global_val_loss, global_acc * 100.0, epoch_time);
        }
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
    
    if (world_rank == 0) {
        printf("-------------------------------------------------------\n");
        printf("Total training time: %.3f seconds\n", total_train_time);
        printf("Average time per epoch: %.3f seconds\n\n", total_train_time / epochs);
    }
    
    double local_final_loss;
    int local_final_correct, local_final_total;
    evaluate_local(params, val_data, &local_final_loss, &local_final_correct, &local_final_total);
    
    double global_final_loss;
    int global_final_correct, global_final_total;
    MPI_Reduce(&local_final_loss, &global_final_loss, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_final_correct, &global_final_correct, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_final_total, &global_final_total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    if (world_rank == 0) {
        global_final_loss /= global_final_total;
        double final_acc = (double)global_final_correct / global_final_total;
        
        printf("Final Results:\n");
        printf("  Validation Loss:     %.4f\n", global_final_loss);
        printf("  Validation Accuracy: %.2f%%\n", final_acc * 100.0);
        printf("\n=======================================================\n");
        printf("   Training Complete\n");
        printf("=======================================================\n");
    }
    
    free_params(params);
    free_gradients(batch_grads);
    free_gradients(sample_grads);
    free_activations(act);
    free(send_buffer);
    free(recv_buffer);
    free_dataset(local_data);
    free_dataset(train_data);
    free_dataset(val_data);
    
    MPI_Finalize();
    return 0;
}
