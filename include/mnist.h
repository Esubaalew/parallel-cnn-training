/**
 * mnist.h - MNIST dataset loading and handling
 * 
 * Provides functions for loading MNIST data from IDX format files
 * and generating synthetic data for testing purposes.
 */

#ifndef MNIST_H
#define MNIST_H

#include "common.h"

#define MNIST_IMAGE_MAGIC   0x00000803
#define MNIST_LABEL_MAGIC   0x00000801

/**
 * Load MNIST dataset from IDX files
 * 
 * @param images_path Path to images file (e.g., train-images-idx3-ubyte)
 * @param labels_path Path to labels file (e.g., train-labels-idx1-ubyte)
 * @return Pointer to Dataset structure, or NULL on failure
 */
Dataset* load_mnist(const char *images_path, const char *labels_path);

/**
 * Generate synthetic MNIST-like dataset for testing
 * 
 * Creates random images with structured patterns based on class labels.
 * Useful when actual MNIST files are unavailable.
 * 
 * @param n_samples Number of samples to generate
 * @param seed Random seed for reproducibility
 * @return Pointer to Dataset structure
 */
Dataset* generate_synthetic_mnist(int n_samples, unsigned int seed);

/**
 * Shuffle dataset in place
 * 
 * @param dataset Dataset to shuffle
 * @param seed Random seed
 */
void shuffle_dataset(Dataset *dataset, unsigned int seed);

/**
 * Split dataset into training and validation sets
 * 
 * @param full Full dataset
 * @param train Output training set
 * @param val Output validation set  
 * @param train_ratio Fraction of data for training (e.g., 0.8)
 */
void split_dataset(Dataset *full, Dataset **train, Dataset **val, double train_ratio);

/**
 * Get a mini-batch from dataset
 * 
 * @param dataset Source dataset
 * @param batch_images Output image batch [batch_size * INPUT_SIZE]
 * @param batch_labels Output label batch [batch_size]
 * @param start_idx Starting index in dataset
 * @param batch_size Number of samples in batch
 * @return Actual batch size (may be less at end of dataset)
 */
int get_batch(Dataset *dataset, double *batch_images, int *batch_labels,
              int start_idx, int batch_size);

#endif /* MNIST_H */
