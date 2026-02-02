#!/bin/bash

MNIST_DIR="data/mnist"
mkdir -p $MNIST_DIR

BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"

FILES=(
    "train-images-idx3-ubyte.gz"
    "train-labels-idx1-ubyte.gz"
    "t10k-images-idx3-ubyte.gz"
    "t10k-labels-idx1-ubyte.gz"
)

echo "Downloading MNIST dataset..."

for file in "${FILES[@]}"; do
    if [ ! -f "$MNIST_DIR/${file%.gz}" ]; then
        echo "Downloading $file..."
        rm -f "$MNIST_DIR/$file"
        curl -fL -o "$MNIST_DIR/$file" "$BASE_URL/$file" || exit 1
        gunzip -f "$MNIST_DIR/$file"
    fi
done

echo "MNIST dataset ready."
