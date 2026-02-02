/**
 * cnn_serial.c - Serial CNN Implementation
 * 
 * Complete serial implementation of a Convolutional Neural Network for
 * MNIST digit classification. Includes forward pass, backward pass,
 * gradient computation, and SGD parameter updates.
 * 
 * Architecture:
 *   Input (28x28x1) -> Conv1 (32 filters, 3x3) -> ReLU -> MaxPool (2x2)
 *   -> Conv2 (64 filters, 3x3) -> ReLU -> MaxPool (2x2) -> Flatten
 *   -> FC1 (128) -> ReLU -> FC2 (10) -> Softmax
 */

#include "../../include/common.h"
#include "../../include/cnn.h"
#include "../../include/mnist.h"

/* ============================================================================
 * Initialization
 * ============================================================================ */

void init_params(CNNParams *params, unsigned int seed) {
    srand(seed);
    
    int fan_in = INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL;
    int fan_out = CONV1_FILTERS * CONV1_KERNEL * CONV1_KERNEL;
    for (int i = 0; i < CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL; i++) {
        params->conv1_weights[i] = xavier_init(fan_in, fan_out);
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        params->conv1_bias[i] = 0.0;
    }
    
    fan_in = CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    fan_out = CONV2_FILTERS * CONV2_KERNEL * CONV2_KERNEL;
    for (int i = 0; i < CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL; i++) {
        params->conv2_weights[i] = xavier_init(fan_in, fan_out);
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        params->conv2_bias[i] = 0.0;
    }
    
    fan_in = FLATTEN_SIZE;
    fan_out = FC_HIDDEN;
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        params->fc1_weights[i] = xavier_init(fan_in, fan_out);
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        params->fc1_bias[i] = 0.0;
    }
    
    fan_in = FC_HIDDEN;
    fan_out = NUM_CLASSES;
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        params->fc2_weights[i] = xavier_init(fan_in, fan_out);
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        params->fc2_bias[i] = 0.0;
    }
}

void copy_params(CNNParams *dst, const CNNParams *src) {
    memcpy(dst->conv1_weights, src->conv1_weights, 
           CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL * sizeof(double));
    memcpy(dst->conv1_bias, src->conv1_bias, CONV1_FILTERS * sizeof(double));
    memcpy(dst->conv2_weights, src->conv2_weights,
           CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL * sizeof(double));
    memcpy(dst->conv2_bias, src->conv2_bias, CONV2_FILTERS * sizeof(double));
    memcpy(dst->fc1_weights, src->fc1_weights, FLATTEN_SIZE * FC_HIDDEN * sizeof(double));
    memcpy(dst->fc1_bias, src->fc1_bias, FC_HIDDEN * sizeof(double));
    memcpy(dst->fc2_weights, src->fc2_weights, FC_HIDDEN * NUM_CLASSES * sizeof(double));
    memcpy(dst->fc2_bias, src->fc2_bias, NUM_CLASSES * sizeof(double));
}

/* ============================================================================
 * Forward Pass Operations
 * ============================================================================ */

void conv2d_forward(const double *input, double *output,
                    const double *weights, const double *bias,
                    int in_h, int in_w, int in_c, int out_c, int kernel_size) {
    int out_h = in_h - kernel_size + 1;
    int out_w = in_w - kernel_size + 1;
    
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

void maxpool_forward(const double *input, double *output, int *indices,
                     int h, int w, int c, int pool_size) {
    int out_h = h / pool_size;
    int out_w = w / pool_size;
    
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

void fc_forward(const double *input, double *output,
                const double *weights, const double *bias,
                int in_size, int out_size) {
    for (int o = 0; o < out_size; o++) {
        double sum = bias[o];
        for (int i = 0; i < in_size; i++) {
            sum += input[i] * weights[i * out_size + o];
        }
        output[o] = sum;
    }
}

void relu_forward(double *data, int size) {
    for (int i = 0; i < size; i++) {
        if (data[i] < 0) data[i] = 0;
    }
}

void softmax_forward(const double *input, double *output, int size) {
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

void cnn_forward(const double *input, const CNNParams *params, CNNActivations *act) {
    memcpy(act->input, input, INPUT_HEIGHT * INPUT_WIDTH * sizeof(double));
    
    conv2d_forward(act->input, act->conv1_out,
                   params->conv1_weights, params->conv1_bias,
                   INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS,
                   CONV1_FILTERS, CONV1_KERNEL);
    relu_forward(act->conv1_out, CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W);
    
    maxpool_forward(act->conv1_out, act->pool1_out, act->pool1_idx,
                    CONV1_OUT_H, CONV1_OUT_W, CONV1_FILTERS, POOL_SIZE);
    
    conv2d_forward(act->pool1_out, act->conv2_out,
                   params->conv2_weights, params->conv2_bias,
                   POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS,
                   CONV2_FILTERS, CONV2_KERNEL);
    relu_forward(act->conv2_out, CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W);
    
    maxpool_forward(act->conv2_out, act->pool2_out, act->pool2_idx,
                    CONV2_OUT_H, CONV2_OUT_W, CONV2_FILTERS, POOL_SIZE);
    
    memcpy(act->flatten, act->pool2_out, FLATTEN_SIZE * sizeof(double));
    
    fc_forward(act->flatten, act->fc1_out,
               params->fc1_weights, params->fc1_bias,
               FLATTEN_SIZE, FC_HIDDEN);
    relu_forward(act->fc1_out, FC_HIDDEN);
    
    fc_forward(act->fc1_out, act->fc2_out,
               params->fc2_weights, params->fc2_bias,
               FC_HIDDEN, NUM_CLASSES);
    
    softmax_forward(act->fc2_out, act->softmax_out, NUM_CLASSES);
}

/* ============================================================================
 * Backward Pass Operations
 * ============================================================================ */

void cross_entropy_softmax_backward(const double *softmax_out, int label,
                                     double *grad_out, int size) {
    for (int i = 0; i < size; i++) {
        grad_out[i] = softmax_out[i];
    }
    grad_out[label] -= 1.0;
}

void fc_backward(const double *grad_output, const double *input,
                 const double *weights, double *grad_input,
                 double *grad_weights, double *grad_bias,
                 int in_size, int out_size) {
    for (int o = 0; o < out_size; o++) {
        grad_bias[o] += grad_output[o];
    }
    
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

void relu_backward(const double *grad_output, const double *forward_input,
                   double *grad_input, int size) {
    for (int i = 0; i < size; i++) {
        grad_input[i] = (forward_input[i] > 0) ? grad_output[i] : 0.0;
    }
}

void maxpool_backward(const double *grad_output, const int *indices,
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

void conv2d_backward(const double *grad_output, const double *input,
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
                            
                            grad_weights[weight_idx] += input[input_idx] * grad_out_val;
                            
                            if (grad_input) {
                                grad_input[input_idx] += weights[weight_idx] * grad_out_val;
                            }
                        }
                    }
                }
            }
        }
    }
}

void cnn_backward(int label, const CNNParams *params,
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
    
    cross_entropy_softmax_backward(act->softmax_out, label, grad_fc2_out, NUM_CLASSES);
    
    fc_backward(grad_fc2_out, act->fc1_out, params->fc2_weights,
                grad_fc1_out, grads->fc2_weights, grads->fc2_bias,
                FC_HIDDEN, NUM_CLASSES);
    
    double *fc1_pre_relu = (double*)calloc(FC_HIDDEN, sizeof(double));
    fc_forward(act->flatten, fc1_pre_relu, params->fc1_weights, params->fc1_bias,
               FLATTEN_SIZE, FC_HIDDEN);
    relu_backward(grad_fc1_out, fc1_pre_relu, grad_fc1_pre_relu, FC_HIDDEN);
    free(fc1_pre_relu);
    
    fc_backward(grad_fc1_pre_relu, act->flatten, params->fc1_weights,
                grad_flatten, grads->fc1_weights, grads->fc1_bias,
                FLATTEN_SIZE, FC_HIDDEN);
    
    memcpy(grad_pool2_out, grad_flatten, FLATTEN_SIZE * sizeof(double));
    
    maxpool_backward(grad_pool2_out, act->pool2_idx, grad_conv2_out,
                     CONV2_OUT_H, CONV2_OUT_W, CONV2_FILTERS, POOL_SIZE);
    
    double *conv2_pre_relu = (double*)calloc(CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W, sizeof(double));
    conv2d_forward(act->pool1_out, conv2_pre_relu, params->conv2_weights, params->conv2_bias,
                   POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS, CONV2_FILTERS, CONV2_KERNEL);
    relu_backward(grad_conv2_out, conv2_pre_relu, grad_conv2_pre_relu,
                  CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W);
    free(conv2_pre_relu);
    
    conv2d_backward(grad_conv2_pre_relu, act->pool1_out, params->conv2_weights,
                    grad_pool1_out, grads->conv2_weights, grads->conv2_bias,
                    POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS, CONV2_FILTERS, CONV2_KERNEL);
    
    maxpool_backward(grad_pool1_out, act->pool1_idx, grad_conv1_out,
                     CONV1_OUT_H, CONV1_OUT_W, CONV1_FILTERS, POOL_SIZE);
    
    double *conv1_pre_relu = (double*)calloc(CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W, sizeof(double));
    conv2d_forward(act->input, conv1_pre_relu, params->conv1_weights, params->conv1_bias,
                   INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS, CONV1_FILTERS, CONV1_KERNEL);
    relu_backward(grad_conv1_out, conv1_pre_relu, grad_conv1_pre_relu,
                  CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W);
    free(conv1_pre_relu);
    
    conv2d_backward(grad_conv1_pre_relu, act->input, params->conv1_weights,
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
 * Loss and Metrics
 * ============================================================================ */

double cross_entropy_loss(const double *softmax_out, int label) {
    double p = softmax_out[label];
    if (p < 1e-15) p = 1e-15;
    return -log(p);
}

int get_prediction(const double *softmax_out) {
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

/* ============================================================================
 * Parameter Updates
 * ============================================================================ */

void sgd_update(CNNParams *params, const CNNGradients *grads,
                double lr, int batch_size) {
    double scale = lr / batch_size;
    
    for (int i = 0; i < CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL; i++) {
        params->conv1_weights[i] -= scale * grads->conv1_weights[i];
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        params->conv1_bias[i] -= scale * grads->conv1_bias[i];
    }
    
    for (int i = 0; i < CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL; i++) {
        params->conv2_weights[i] -= scale * grads->conv2_weights[i];
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        params->conv2_bias[i] -= scale * grads->conv2_bias[i];
    }
    
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        params->fc1_weights[i] -= scale * grads->fc1_weights[i];
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        params->fc1_bias[i] -= scale * grads->fc1_bias[i];
    }
    
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        params->fc2_weights[i] -= scale * grads->fc2_weights[i];
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        params->fc2_bias[i] -= scale * grads->fc2_bias[i];
    }
}

void accumulate_gradients(CNNGradients *acc, const CNNGradients *grads) {
    for (int i = 0; i < CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL; i++) {
        acc->conv1_weights[i] += grads->conv1_weights[i];
    }
    for (int i = 0; i < CONV1_FILTERS; i++) {
        acc->conv1_bias[i] += grads->conv1_bias[i];
    }
    for (int i = 0; i < CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL; i++) {
        acc->conv2_weights[i] += grads->conv2_weights[i];
    }
    for (int i = 0; i < CONV2_FILTERS; i++) {
        acc->conv2_bias[i] += grads->conv2_bias[i];
    }
    for (int i = 0; i < FLATTEN_SIZE * FC_HIDDEN; i++) {
        acc->fc1_weights[i] += grads->fc1_weights[i];
    }
    for (int i = 0; i < FC_HIDDEN; i++) {
        acc->fc1_bias[i] += grads->fc1_bias[i];
    }
    for (int i = 0; i < FC_HIDDEN * NUM_CLASSES; i++) {
        acc->fc2_weights[i] += grads->fc2_weights[i];
    }
    for (int i = 0; i < NUM_CLASSES; i++) {
        acc->fc2_bias[i] += grads->fc2_bias[i];
    }
}

/* ============================================================================
 * Training Loop
 * ============================================================================ */

/**
 * Evaluate model on dataset
 */
static void evaluate(CNNParams *params, Dataset *dataset,
                     double *loss_out, double *acc_out) {
    CNNActivations *act = alloc_activations();
    double total_loss = 0.0;
    int correct = 0;
    
    for (int i = 0; i < dataset->n_samples; i++) {
        cnn_forward(&dataset->images[i * INPUT_SIZE], params, act);
        total_loss += cross_entropy_loss(act->softmax_out, dataset->labels[i]);
        if (get_prediction(act->softmax_out) == dataset->labels[i]) {
            correct++;
        }
    }
    
    *loss_out = total_loss / dataset->n_samples;
    *acc_out = (double)correct / dataset->n_samples;
    
    free_activations(act);
}

/**
 * Train model for one epoch
 */
static void train_epoch(CNNParams *params, Dataset *train_data,
                        TrainConfig *config, double *epoch_loss) {
    CNNActivations *act = alloc_activations();
    CNNGradients *batch_grads = alloc_gradients();
    CNNGradients *sample_grads = alloc_gradients();
    
    double total_loss = 0.0;
    int n_batches = (train_data->n_samples + config->batch_size - 1) / config->batch_size;
    
    for (int batch = 0; batch < n_batches; batch++) {
        int start_idx = batch * config->batch_size;
        int end_idx = start_idx + config->batch_size;
        if (end_idx > train_data->n_samples) end_idx = train_data->n_samples;
        int actual_batch_size = end_idx - start_idx;
        
        zero_gradients(batch_grads);
        
        for (int i = start_idx; i < end_idx; i++) {
            cnn_forward(&train_data->images[i * INPUT_SIZE], params, act);
            total_loss += cross_entropy_loss(act->softmax_out, train_data->labels[i]);
            
            zero_gradients(sample_grads);
            cnn_backward(train_data->labels[i], params, act, sample_grads);
            
            accumulate_gradients(batch_grads, sample_grads);
        }
        
        sgd_update(params, batch_grads, config->learning_rate, actual_batch_size);
    }
    
    *epoch_loss = total_loss / train_data->n_samples;
    
    free_activations(act);
    free_gradients(batch_grads);
    free_gradients(sample_grads);
}

/* ============================================================================
 * Main Entry Point
 * ============================================================================ */

int main(int argc, char **argv) {
    printf("=======================================================\n");
    printf("   Serial CNN Training for MNIST Classification\n");
    printf("=======================================================\n\n");
    
    int n_samples = 10000;
    int epochs = DEFAULT_EPOCHS;
    int batch_size = DEFAULT_BATCH_SIZE;
    double learning_rate = DEFAULT_LR;
    unsigned int seed = 42;
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--samples") == 0 && i + 1 < argc) {
            n_samples = atoi(argv[++i]);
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
    
    printf("Configuration:\n");
    printf("  Samples:       %d\n", n_samples);
    printf("  Epochs:        %d\n", epochs);
    printf("  Batch Size:    %d\n", batch_size);
    printf("  Learning Rate: %.4f\n", learning_rate);
    printf("  Random Seed:   %u\n", seed);
    printf("  Total Params:  %d\n\n", get_total_params());
    
    printf("CNN Architecture:\n");
    printf("  Input:  28x28x1\n");
    printf("  Conv1:  %d filters, %dx%d -> %dx%dx%d\n", 
           CONV1_FILTERS, CONV1_KERNEL, CONV1_KERNEL, CONV1_OUT_H, CONV1_OUT_W, CONV1_FILTERS);
    printf("  Pool1:  %dx%d -> %dx%dx%d\n", 
           POOL_SIZE, POOL_SIZE, POOL1_OUT_H, POOL1_OUT_W, CONV1_FILTERS);
    printf("  Conv2:  %d filters, %dx%d -> %dx%dx%d\n",
           CONV2_FILTERS, CONV2_KERNEL, CONV2_KERNEL, CONV2_OUT_H, CONV2_OUT_W, CONV2_FILTERS);
    printf("  Pool2:  %dx%d -> %dx%dx%d\n",
           POOL_SIZE, POOL_SIZE, POOL2_OUT_H, POOL2_OUT_W, CONV2_FILTERS);
    printf("  Flatten: %d\n", FLATTEN_SIZE);
    printf("  FC1:    %d -> %d\n", FLATTEN_SIZE, FC_HIDDEN);
    printf("  FC2:    %d -> %d\n", FC_HIDDEN, NUM_CLASSES);
    printf("\n");
    
    Dataset *full_data = NULL;
    
    full_data = load_mnist("data/mnist/train-images-idx3-ubyte", 
                           "data/mnist/train-labels-idx1-ubyte");
    
    if (full_data == NULL) {
        printf("MNIST files not found, using synthetic data.\n");
        printf("To use real MNIST, run: ./scripts/download_mnist.sh\n\n");
        full_data = generate_synthetic_mnist(n_samples, seed);
    } else {
        if (n_samples < full_data->n_samples) {
            full_data->n_samples = n_samples;
        }
        n_samples = full_data->n_samples;
        printf("Using %d samples from real MNIST dataset.\n\n", n_samples);
    }
    
    shuffle_dataset(full_data, seed);
    
    Dataset *train_data, *val_data;
    split_dataset(full_data, &train_data, &val_data, 0.8);
    printf("Training samples: %d, Validation samples: %d\n\n", 
           train_data->n_samples, val_data->n_samples);
    
    CNNParams *params = alloc_params();
    init_params(params, seed);
    
    TrainConfig config = {
        .epochs = epochs,
        .batch_size = batch_size,
        .learning_rate = learning_rate,
        .verbose = 1
    };
    
    printf("Training...\n");
    printf("-------------------------------------------------------\n");
    printf("Epoch  | Train Loss | Val Loss | Val Acc  | Time (s)\n");
    printf("-------------------------------------------------------\n");
    
    double total_train_time = 0.0;
    
    for (int epoch = 1; epoch <= epochs; epoch++) {
        double epoch_start = get_time();
        
        double train_loss;
        train_epoch(params, train_data, &config, &train_loss);
        
        double val_loss, val_acc;
        evaluate(params, val_data, &val_loss, &val_acc);
        
        double epoch_time = get_time() - epoch_start;
        total_train_time += epoch_time;
        
        printf("%5d  | %10.4f | %8.4f | %7.2f%% | %8.3f\n",
               epoch, train_loss, val_loss, val_acc * 100.0, epoch_time);
    }
    
    printf("-------------------------------------------------------\n");
    printf("Total training time: %.3f seconds\n\n", total_train_time);
    
    double final_loss, final_acc;
    evaluate(params, val_data, &final_loss, &final_acc);
    printf("Final Results:\n");
    printf("  Validation Loss:     %.4f\n", final_loss);
    printf("  Validation Accuracy: %.2f%%\n", final_acc * 100.0);
    
    free_params(params);
    free_dataset(full_data);
    free_dataset(train_data);
    free_dataset(val_data);
    
    printf("\n=======================================================\n");
    printf("   Training Complete\n");
    printf("=======================================================\n");
    
    return 0;
}
