/**
 * cnn.h - CNN forward and backward pass declarations
 * 
 * Provides the core neural network operations for both serial
 * and parallel implementations.
 */

#ifndef CNN_H
#define CNN_H

#include "common.h"

/**
 * Initialize CNN parameters with Xavier initialization
 * 
 * @param params Pre-allocated parameter structure
 * @param seed Random seed for reproducibility
 */
void init_params(CNNParams *params, unsigned int seed);

/**
 * Copy parameters from source to destination
 */
void copy_params(CNNParams *dst, const CNNParams *src);

/**
 * 2D Convolution operation
 * 
 * @param input Input feature map [in_c][in_h][in_w]
 * @param output Output feature map [out_c][out_h][out_w]
 * @param weights Convolution weights [out_c][in_c][k][k]
 * @param bias Bias terms [out_c]
 * @param in_h Input height
 * @param in_w Input width
 * @param in_c Input channels
 * @param out_c Output channels (number of filters)
 * @param kernel_size Kernel size (k)
 */
void conv2d_forward(const double *input, double *output,
                    const double *weights, const double *bias,
                    int in_h, int in_w, int in_c, int out_c, int kernel_size);

/**
 * Max pooling operation with index tracking for backprop
 * 
 * @param input Input feature map [c][h][w]
 * @param output Output feature map [c][h/pool][w/pool]
 * @param indices Max indices for backprop [c][h/pool][w/pool]
 * @param h Input height
 * @param w Input width
 * @param c Number of channels
 * @param pool_size Pooling window size
 */
void maxpool_forward(const double *input, double *output, int *indices,
                     int h, int w, int c, int pool_size);

/**
 * Fully connected layer forward pass
 * 
 * @param input Input vector [in_size]
 * @param output Output vector [out_size]
 * @param weights Weight matrix [in_size][out_size]
 * @param bias Bias vector [out_size]
 * @param in_size Input dimension
 * @param out_size Output dimension
 */
void fc_forward(const double *input, double *output,
                const double *weights, const double *bias,
                int in_size, int out_size);

/**
 * ReLU activation (in-place)
 * 
 * @param data Data array
 * @param size Array size
 */
void relu_forward(double *data, int size);

/**
 * Softmax activation
 * 
 * @param input Logits [size]
 * @param output Probabilities [size]
 * @param size Number of classes
 */
void softmax_forward(const double *input, double *output, int size);

/**
 * Complete forward pass through CNN
 * 
 * @param input Input image [INPUT_SIZE]
 * @param params Model parameters
 * @param act Activation storage
 */
void cnn_forward(const double *input, const CNNParams *params, CNNActivations *act);

/**
 * Cross-entropy loss gradient w.r.t. softmax input (logits)
 * Combined softmax + cross-entropy gradient for numerical stability
 * 
 * @param softmax_out Softmax probabilities [size]
 * @param label True class label
 * @param grad_out Output gradient [size]
 * @param size Number of classes
 */
void cross_entropy_softmax_backward(const double *softmax_out, int label,
                                     double *grad_out, int size);

/**
 * Fully connected layer backward pass
 * 
 * @param grad_output Gradient from next layer [out_size]
 * @param input Forward pass input [in_size]
 * @param weights Layer weights [in_size][out_size]
 * @param grad_input Gradient w.r.t input [in_size] (can be NULL)
 * @param grad_weights Gradient w.r.t weights [in_size][out_size]
 * @param grad_bias Gradient w.r.t bias [out_size]
 * @param in_size Input dimension
 * @param out_size Output dimension
 */
void fc_backward(const double *grad_output, const double *input,
                 const double *weights, double *grad_input,
                 double *grad_weights, double *grad_bias,
                 int in_size, int out_size);

/**
 * ReLU backward pass
 * 
 * @param grad_output Gradient from next layer
 * @param forward_input Input from forward pass (pre-ReLU)
 * @param grad_input Output gradient
 * @param size Array size
 */
void relu_backward(const double *grad_output, const double *forward_input,
                   double *grad_input, int size);

/**
 * Max pooling backward pass
 * 
 * @param grad_output Gradient from next layer [c][h/pool][w/pool]
 * @param indices Max indices from forward pass
 * @param grad_input Gradient w.r.t input [c][h][w]
 * @param h Original input height
 * @param w Original input width
 * @param c Number of channels
 * @param pool_size Pooling window size
 */
void maxpool_backward(const double *grad_output, const int *indices,
                      double *grad_input, int h, int w, int c, int pool_size);

/**
 * 2D Convolution backward pass
 * 
 * @param grad_output Gradient from next layer [out_c][out_h][out_w]
 * @param input Forward pass input [in_c][in_h][in_w]
 * @param weights Layer weights [out_c][in_c][k][k]
 * @param grad_input Gradient w.r.t input (can be NULL)
 * @param grad_weights Gradient w.r.t weights
 * @param grad_bias Gradient w.r.t bias
 * @param in_h Input height
 * @param in_w Input width
 * @param in_c Input channels
 * @param out_c Output channels
 * @param kernel_size Kernel size
 */
void conv2d_backward(const double *grad_output, const double *input,
                     const double *weights, double *grad_input,
                     double *grad_weights, double *grad_bias,
                     int in_h, int in_w, int in_c, int out_c, int kernel_size);

/**
 * Complete backward pass through CNN
 * 
 * @param label True class label
 * @param params Model parameters
 * @param act Forward pass activations
 * @param grads Output gradients
 */
void cnn_backward(int label, const CNNParams *params, 
                  const CNNActivations *act, CNNGradients *grads);

/**
 * Cross-entropy loss
 * 
 * @param softmax_out Predicted probabilities
 * @param label True class label
 * @return Loss value
 */
double cross_entropy_loss(const double *softmax_out, int label);

/**
 * Get predicted class
 * 
 * @param softmax_out Probabilities [NUM_CLASSES]
 * @return Predicted class index
 */
int get_prediction(const double *softmax_out);

/**
 * SGD parameter update
 * 
 * @param params Model parameters
 * @param grads Gradients
 * @param lr Learning rate
 * @param batch_size Batch size for gradient averaging
 */
void sgd_update(CNNParams *params, const CNNGradients *grads, 
                double lr, int batch_size);

/**
 * Accumulate gradients (for mini-batch)
 * 
 * @param acc Accumulated gradients
 * @param grads Single sample gradients
 */
void accumulate_gradients(CNNGradients *acc, const CNNGradients *grads);

#endif /* CNN_H */
