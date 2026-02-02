/**
 * common.h - Common definitions and utility functions for CNN implementation
 * 
 * This header provides shared data structures, mathematical utilities, and
 * configuration parameters used by both serial and parallel implementations.
 */

#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <float.h>

/** Input dimensions for MNIST. */
#define INPUT_SIZE      784
#define INPUT_HEIGHT    28
#define INPUT_WIDTH     28
#define INPUT_CHANNELS  1
#define NUM_CLASSES     10

/** CNN architecture parameters. */
#define CONV1_FILTERS   32
#define CONV1_KERNEL    3
#define CONV2_FILTERS   64
#define CONV2_KERNEL    3
#define POOL_SIZE       2
#define FC_HIDDEN       128

/** Derived dimensions. */
#define CONV1_OUT_H     (INPUT_HEIGHT - CONV1_KERNEL + 1)
#define CONV1_OUT_W     (INPUT_WIDTH - CONV1_KERNEL + 1)
#define POOL1_OUT_H     (CONV1_OUT_H / POOL_SIZE)
#define POOL1_OUT_W     (CONV1_OUT_W / POOL_SIZE)
#define CONV2_OUT_H     (POOL1_OUT_H - CONV2_KERNEL + 1)
#define CONV2_OUT_W     (POOL1_OUT_W - CONV2_KERNEL + 1)
#define POOL2_OUT_H     (CONV2_OUT_H / POOL_SIZE)
#define POOL2_OUT_W     (CONV2_OUT_W / POOL_SIZE)
#define FLATTEN_SIZE    (CONV2_FILTERS * POOL2_OUT_H * POOL2_OUT_W)

/** Training defaults. */
#define DEFAULT_EPOCHS      10
#define DEFAULT_BATCH_SIZE  32
#define DEFAULT_LR          0.01

/** MNIST dataset container. */
typedef struct {
    double *images;
    int *labels;
    int n_samples;
} Dataset;

/** CNN model parameters. */
typedef struct {
    double *conv1_weights;
    double *conv1_bias;
    double *conv2_weights;
    double *conv2_bias;
    double *fc1_weights;
    double *fc1_bias;
    double *fc2_weights;
    double *fc2_bias;
} CNNParams;

/** CNN gradients (same structure as params). */
typedef struct {
    double *conv1_weights;
    double *conv1_bias;
    double *conv2_weights;
    double *conv2_bias;
    double *fc1_weights;
    double *fc1_bias;
    double *fc2_weights;
    double *fc2_bias;
} CNNGradients;

/** Intermediate activations for backpropagation. */
typedef struct {
    double *input;
    double *conv1_out;
    double *pool1_out;
    int *pool1_idx;
    double *conv2_out;
    double *pool2_out;
    int *pool2_idx;
    double *flatten;
    double *fc1_out;
    double *fc2_out;
    double *softmax_out;
} CNNActivations;

/** Training configuration. */
typedef struct {
    int epochs;
    int batch_size;
    double learning_rate;
    int verbose;
} TrainConfig;

/** Get current wall-clock time in seconds. */
static inline double get_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/** Xavier/Glorot initialization for weights. */
static inline double xavier_init(int fan_in, int fan_out) {
    double limit = sqrt(6.0 / (fan_in + fan_out));
    return ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
}

/** ReLU activation. */
static inline double relu(double x) {
    return x > 0 ? x : 0;
}

/** ReLU derivative. */
static inline double relu_derivative(double x) {
    return x > 0 ? 1.0 : 0.0;
}

/** Allocate CNN parameters. */
static inline CNNParams* alloc_params(void) {
    CNNParams *p = (CNNParams*)malloc(sizeof(CNNParams));
    if (!p) return NULL;
    
    p->conv1_weights = (double*)calloc(CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL, sizeof(double));
    p->conv1_bias = (double*)calloc(CONV1_FILTERS, sizeof(double));
    p->conv2_weights = (double*)calloc(CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL, sizeof(double));
    p->conv2_bias = (double*)calloc(CONV2_FILTERS, sizeof(double));
    p->fc1_weights = (double*)calloc(FLATTEN_SIZE * FC_HIDDEN, sizeof(double));
    p->fc1_bias = (double*)calloc(FC_HIDDEN, sizeof(double));
    p->fc2_weights = (double*)calloc(FC_HIDDEN * NUM_CLASSES, sizeof(double));
    p->fc2_bias = (double*)calloc(NUM_CLASSES, sizeof(double));
    
    return p;
}

/** Free CNN parameters. */
static inline void free_params(CNNParams *p) {
    if (!p) return;
    free(p->conv1_weights);
    free(p->conv1_bias);
    free(p->conv2_weights);
    free(p->conv2_bias);
    free(p->fc1_weights);
    free(p->fc1_bias);
    free(p->fc2_weights);
    free(p->fc2_bias);
    free(p);
}

/** Allocate CNN gradients. */
static inline CNNGradients* alloc_gradients(void) {
    CNNGradients *g = (CNNGradients*)malloc(sizeof(CNNGradients));
    if (!g) return NULL;
    
    g->conv1_weights = (double*)calloc(CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL, sizeof(double));
    g->conv1_bias = (double*)calloc(CONV1_FILTERS, sizeof(double));
    g->conv2_weights = (double*)calloc(CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL, sizeof(double));
    g->conv2_bias = (double*)calloc(CONV2_FILTERS, sizeof(double));
    g->fc1_weights = (double*)calloc(FLATTEN_SIZE * FC_HIDDEN, sizeof(double));
    g->fc1_bias = (double*)calloc(FC_HIDDEN, sizeof(double));
    g->fc2_weights = (double*)calloc(FC_HIDDEN * NUM_CLASSES, sizeof(double));
    g->fc2_bias = (double*)calloc(NUM_CLASSES, sizeof(double));
    
    return g;
}

/** Free CNN gradients. */
static inline void free_gradients(CNNGradients *g) {
    if (!g) return;
    free(g->conv1_weights);
    free(g->conv1_bias);
    free(g->conv2_weights);
    free(g->conv2_bias);
    free(g->fc1_weights);
    free(g->fc1_bias);
    free(g->fc2_weights);
    free(g->fc2_bias);
    free(g);
}

/** Zero out gradients. */
static inline void zero_gradients(CNNGradients *g) {
    memset(g->conv1_weights, 0, CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL * sizeof(double));
    memset(g->conv1_bias, 0, CONV1_FILTERS * sizeof(double));
    memset(g->conv2_weights, 0, CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL * sizeof(double));
    memset(g->conv2_bias, 0, CONV2_FILTERS * sizeof(double));
    memset(g->fc1_weights, 0, FLATTEN_SIZE * FC_HIDDEN * sizeof(double));
    memset(g->fc1_bias, 0, FC_HIDDEN * sizeof(double));
    memset(g->fc2_weights, 0, FC_HIDDEN * NUM_CLASSES * sizeof(double));
    memset(g->fc2_bias, 0, NUM_CLASSES * sizeof(double));
}

/** Allocate activations. */
static inline CNNActivations* alloc_activations(void) {
    CNNActivations *a = (CNNActivations*)malloc(sizeof(CNNActivations));
    if (!a) return NULL;
    
    a->input = (double*)calloc(INPUT_HEIGHT * INPUT_WIDTH, sizeof(double));
    a->conv1_out = (double*)calloc(CONV1_FILTERS * CONV1_OUT_H * CONV1_OUT_W, sizeof(double));
    a->pool1_out = (double*)calloc(CONV1_FILTERS * POOL1_OUT_H * POOL1_OUT_W, sizeof(double));
    a->pool1_idx = (int*)calloc(CONV1_FILTERS * POOL1_OUT_H * POOL1_OUT_W, sizeof(int));
    a->conv2_out = (double*)calloc(CONV2_FILTERS * CONV2_OUT_H * CONV2_OUT_W, sizeof(double));
    a->pool2_out = (double*)calloc(CONV2_FILTERS * POOL2_OUT_H * POOL2_OUT_W, sizeof(double));
    a->pool2_idx = (int*)calloc(CONV2_FILTERS * POOL2_OUT_H * POOL2_OUT_W, sizeof(int));
    a->flatten = (double*)calloc(FLATTEN_SIZE, sizeof(double));
    a->fc1_out = (double*)calloc(FC_HIDDEN, sizeof(double));
    a->fc2_out = (double*)calloc(NUM_CLASSES, sizeof(double));
    a->softmax_out = (double*)calloc(NUM_CLASSES, sizeof(double));
    
    return a;
}

/** Free activations. */
static inline void free_activations(CNNActivations *a) {
    if (!a) return;
    free(a->input);
    free(a->conv1_out);
    free(a->pool1_out);
    free(a->pool1_idx);
    free(a->conv2_out);
    free(a->pool2_out);
    free(a->pool2_idx);
    free(a->flatten);
    free(a->fc1_out);
    free(a->fc2_out);
    free(a->softmax_out);
    free(a);
}

/** Get total number of parameters. */
static inline int get_total_params(void) {
    return CONV1_FILTERS * INPUT_CHANNELS * CONV1_KERNEL * CONV1_KERNEL + CONV1_FILTERS +
           CONV2_FILTERS * CONV1_FILTERS * CONV2_KERNEL * CONV2_KERNEL + CONV2_FILTERS +
           FLATTEN_SIZE * FC_HIDDEN + FC_HIDDEN +
           FC_HIDDEN * NUM_CLASSES + NUM_CLASSES;
}

/** Free dataset. */
static inline void free_dataset(Dataset *d) {
    if (!d) return;
    free(d->images);
    free(d->labels);
    free(d);
}

#endif /* COMMON_H */
