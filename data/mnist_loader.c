/**
 * mnist_loader.c - MNIST dataset loading and handling implementation
 * 
 * Implements data loading from IDX format files and provides synthetic
 * data generation for environments where MNIST files are unavailable.
 */

#include "../include/mnist.h"

/* ============================================================================
 * Helper Functions
 * ============================================================================ */

/**
 * Reverse byte order (big-endian to little-endian)
 */
static int reverse_int(int i) {
    unsigned char c1, c2, c3, c4;
    c1 = i & 255;
    c2 = (i >> 8) & 255;
    c3 = (i >> 16) & 255;
    c4 = (i >> 24) & 255;
    return ((int)c1 << 24) + ((int)c2 << 16) + ((int)c3 << 8) + c4;
}

/* ============================================================================
 * Public Functions
 * ============================================================================ */

Dataset* load_mnist(const char *images_path, const char *labels_path) {
    FILE *img_file = fopen(images_path, "rb");
    FILE *lbl_file = fopen(labels_path, "rb");
    
    if (!img_file || !lbl_file) {
        if (img_file) fclose(img_file);
        if (lbl_file) fclose(lbl_file);
        fprintf(stderr, "Warning: Could not open MNIST files. Using synthetic data.\n");
        return NULL;
    }
    
    int magic, n_images, rows, cols;
    fread(&magic, sizeof(int), 1, img_file);
    magic = reverse_int(magic);
    
    if (magic != MNIST_IMAGE_MAGIC) {
        fprintf(stderr, "Error: Invalid image file magic number\n");
        fclose(img_file);
        fclose(lbl_file);
        return NULL;
    }
    
    fread(&n_images, sizeof(int), 1, img_file);
    fread(&rows, sizeof(int), 1, img_file);
    fread(&cols, sizeof(int), 1, img_file);
    n_images = reverse_int(n_images);
    rows = reverse_int(rows);
    cols = reverse_int(cols);
    
    int lbl_magic, n_labels;
    fread(&lbl_magic, sizeof(int), 1, lbl_file);
    fread(&n_labels, sizeof(int), 1, lbl_file);
    lbl_magic = reverse_int(lbl_magic);
    n_labels = reverse_int(n_labels);
    
    if (lbl_magic != MNIST_LABEL_MAGIC || n_labels != n_images) {
        fprintf(stderr, "Error: Invalid label file or size mismatch\n");
        fclose(img_file);
        fclose(lbl_file);
        return NULL;
    }
    
    Dataset *dataset = (Dataset*)malloc(sizeof(Dataset));
    dataset->n_samples = n_images;
    dataset->images = (double*)malloc(n_images * INPUT_SIZE * sizeof(double));
    dataset->labels = (int*)malloc(n_images * sizeof(int));
    
    unsigned char *buffer = (unsigned char*)malloc(INPUT_SIZE);
    
    for (int i = 0; i < n_images; i++) {
        fread(buffer, 1, INPUT_SIZE, img_file);
        for (int j = 0; j < INPUT_SIZE; j++) {
            dataset->images[i * INPUT_SIZE + j] = buffer[j] / 255.0;
        }
        
        unsigned char label;
        fread(&label, 1, 1, lbl_file);
        dataset->labels[i] = (int)label;
    }
    
    free(buffer);
    fclose(img_file);
    fclose(lbl_file);
    
    printf("Loaded %d MNIST images (%dx%d)\n", n_images, rows, cols);
    return dataset;
}

Dataset* generate_synthetic_mnist(int n_samples, unsigned int seed) {
    srand(seed);
    
    Dataset *dataset = (Dataset*)malloc(sizeof(Dataset));
    dataset->n_samples = n_samples;
    dataset->images = (double*)malloc(n_samples * INPUT_SIZE * sizeof(double));
    dataset->labels = (int*)malloc(n_samples * sizeof(int));
    
    for (int i = 0; i < n_samples; i++) {
        int label = rand() % NUM_CLASSES;
        dataset->labels[i] = label;
        
        double *img = &dataset->images[i * INPUT_SIZE];
        
        for (int j = 0; j < INPUT_SIZE; j++) {
            img[j] = 0.05 * ((double)rand() / RAND_MAX);
        }
        
        int cx = INPUT_WIDTH / 2;
        int cy = INPUT_HEIGHT / 2;
        
        switch (label) {
            case 0:
                for (int y = 0; y < INPUT_HEIGHT; y++) {
                    for (int x = 0; x < INPUT_WIDTH; x++) {
                        double dx = x - cx;
                        double dy = y - cy;
                        double r = sqrt(dx*dx + dy*dy);
                        if (r > 8 && r < 12) {
                            img[y * INPUT_WIDTH + x] = 0.8 + 0.2 * ((double)rand() / RAND_MAX);
                        }
                    }
                }
                break;
                
            case 1:
                for (int y = 4; y < INPUT_HEIGHT - 4; y++) {
                    img[y * INPUT_WIDTH + cx] = 0.9;
                    img[y * INPUT_WIDTH + cx + 1] = 0.7;
                }
                break;
                
            case 2:
                for (int x = 6; x < 22; x++) {
                    img[6 * INPUT_WIDTH + x] = 0.8;
                    img[21 * INPUT_WIDTH + x] = 0.8;
                }
                for (int i = 0; i < 15; i++) {
                    int y = 6 + i;
                    int x = 21 - i;
                    if (x >= 0 && x < INPUT_WIDTH) {
                        img[y * INPUT_WIDTH + x] = 0.8;
                    }
                }
                break;
                
            case 3:
                for (int x = 8; x < 20; x++) {
                    img[6 * INPUT_WIDTH + x] = 0.8;
                    img[13 * INPUT_WIDTH + x] = 0.8;
                    img[21 * INPUT_WIDTH + x] = 0.8;
                }
                for (int y = 6; y < 22; y++) {
                    img[y * INPUT_WIDTH + 19] = 0.6;
                }
                break;
                
            case 4:
                for (int y = 4; y < 16; y++) {
                    img[y * INPUT_WIDTH + 8] = 0.8;
                }
                for (int x = 8; x < 20; x++) {
                    img[15 * INPUT_WIDTH + x] = 0.8;
                }
                for (int y = 4; y < 24; y++) {
                    img[y * INPUT_WIDTH + 19] = 0.8;
                }
                break;
                
            case 5:
                for (int x = 6; x < 22; x++) {
                    img[5 * INPUT_WIDTH + x] = 0.8;
                    img[13 * INPUT_WIDTH + x] = 0.8;
                    img[22 * INPUT_WIDTH + x] = 0.8;
                }
                for (int y = 5; y < 13; y++) {
                    img[y * INPUT_WIDTH + 6] = 0.7;
                }
                for (int y = 13; y < 23; y++) {
                    img[y * INPUT_WIDTH + 21] = 0.7;
                }
                break;
                
            case 6:
                for (int y = 4; y < 24; y++) {
                    img[y * INPUT_WIDTH + 8] = 0.8;
                }
                for (int x = 8; x < 20; x++) {
                    img[4 * INPUT_WIDTH + x] = 0.7;
                    img[16 * INPUT_WIDTH + x] = 0.8;
                    img[23 * INPUT_WIDTH + x] = 0.8;
                }
                for (int y = 16; y < 24; y++) {
                    img[y * INPUT_WIDTH + 19] = 0.8;
                }
                break;
                
            case 7:
                for (int x = 6; x < 22; x++) {
                    img[5 * INPUT_WIDTH + x] = 0.9;
                }
                for (int i = 0; i < 18; i++) {
                    int y = 5 + i;
                    int x = 20 - i/2;
                    if (y < INPUT_HEIGHT && x >= 0) {
                        img[y * INPUT_WIDTH + x] = 0.8;
                    }
                }
                break;
                
            case 8:
                for (int y = 0; y < INPUT_HEIGHT; y++) {
                    for (int x = 0; x < INPUT_WIDTH; x++) {
                        double dx = x - cx;
                        double dy1 = y - 8;
                        double dy2 = y - 20;
                        double r1 = sqrt(dx*dx + dy1*dy1);
                        double r2 = sqrt(dx*dx + dy2*dy2);
                        if ((r1 > 4 && r1 < 7) || (r2 > 4 && r2 < 7)) {
                            img[y * INPUT_WIDTH + x] = 0.8;
                        }
                    }
                }
                break;
                
            case 9:
                for (int y = 4; y < 24; y++) {
                    img[y * INPUT_WIDTH + 19] = 0.8;
                }
                for (int x = 8; x < 20; x++) {
                    img[4 * INPUT_WIDTH + x] = 0.8;
                    img[12 * INPUT_WIDTH + x] = 0.8;
                }
                for (int y = 4; y < 13; y++) {
                    img[y * INPUT_WIDTH + 8] = 0.8;
                }
                break;
        }
        
        for (int j = 0; j < INPUT_SIZE; j++) {
            img[j] += 0.1 * ((double)rand() / RAND_MAX - 0.5);
            if (img[j] < 0) img[j] = 0;
            if (img[j] > 1) img[j] = 1;
        }
    }
    
    printf("Generated %d synthetic MNIST-like images\n", n_samples);
    return dataset;
}

void shuffle_dataset(Dataset *dataset, unsigned int seed) {
    srand(seed);
    int n = dataset->n_samples;
    
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        
        for (int k = 0; k < INPUT_SIZE; k++) {
            double tmp = dataset->images[i * INPUT_SIZE + k];
            dataset->images[i * INPUT_SIZE + k] = dataset->images[j * INPUT_SIZE + k];
            dataset->images[j * INPUT_SIZE + k] = tmp;
        }
        
        int tmp_label = dataset->labels[i];
        dataset->labels[i] = dataset->labels[j];
        dataset->labels[j] = tmp_label;
    }
}

void split_dataset(Dataset *full, Dataset **train, Dataset **val, double train_ratio) {
    int n_train = (int)(full->n_samples * train_ratio);
    int n_val = full->n_samples - n_train;
    
    *train = (Dataset*)malloc(sizeof(Dataset));
    (*train)->n_samples = n_train;
    (*train)->images = (double*)malloc(n_train * INPUT_SIZE * sizeof(double));
    (*train)->labels = (int*)malloc(n_train * sizeof(int));
    
    *val = (Dataset*)malloc(sizeof(Dataset));
    (*val)->n_samples = n_val;
    (*val)->images = (double*)malloc(n_val * INPUT_SIZE * sizeof(double));
    (*val)->labels = (int*)malloc(n_val * sizeof(int));
    
    memcpy((*train)->images, full->images, n_train * INPUT_SIZE * sizeof(double));
    memcpy((*train)->labels, full->labels, n_train * sizeof(int));
    
    memcpy((*val)->images, full->images + n_train * INPUT_SIZE, n_val * INPUT_SIZE * sizeof(double));
    memcpy((*val)->labels, full->labels + n_train, n_val * sizeof(int));
}

int get_batch(Dataset *dataset, double *batch_images, int *batch_labels,
              int start_idx, int batch_size) {
    int actual_size = batch_size;
    if (start_idx + batch_size > dataset->n_samples) {
        actual_size = dataset->n_samples - start_idx;
    }
    
    memcpy(batch_images, dataset->images + start_idx * INPUT_SIZE, 
           actual_size * INPUT_SIZE * sizeof(double));
    memcpy(batch_labels, dataset->labels + start_idx, actual_size * sizeof(int));
    
    return actual_size;
}
