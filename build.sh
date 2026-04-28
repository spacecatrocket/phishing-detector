#!/bin/bash
set -e

echo "================================================"
echo "  Phishing Detector — Railway Build Script"
echo "================================================"

echo ""
echo "[1/3] Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "[2/3] Creating model directory..."
mkdir -p model

echo ""
echo "[3/3] Training model from dataset..."
python train_advanced.py

echo ""
echo "✅ Build complete! Ready to serve."
