#!/bin/bash

# Download Oxford-IIIT Pet Dataset
set -e

DATA_DIR="./data/oxford_pets"
mkdir -p "$DATA_DIR"

echo "Downloading Oxford-IIIT Pet Dataset..."

# Download images
if [ ! -f "$DATA_DIR/images.tar.gz" ]; then
    wget -P "$DATA_DIR" https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
fi

# Download annotations
if [ ! -f "$DATA_DIR/annotations.tar.gz" ]; then
    wget -P "$DATA_DIR" https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
fi

echo "Extracting files..."
tar -xzf "$DATA_DIR/images.tar.gz" -C "$DATA_DIR"
tar -xzf "$DATA_DIR/annotations.tar.gz" -C "$DATA_DIR"

echo "Dataset downloaded and extracted to $DATA_DIR"
echo "Structure:"
echo "  - $DATA_DIR/images/"
echo "  - $DATA_DIR/annotations/"
