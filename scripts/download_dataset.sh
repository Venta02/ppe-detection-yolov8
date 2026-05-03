#!/bin/bash
# Download Construction Site Safety dataset dari Kaggle
#
# Prerequisite:
#   pip install kaggle
#   kaggle.json di ~/.kaggle/ (download dari kaggle.com/settings)
#
# Usage: ./scripts/download_dataset.sh

set -e

DATA_DIR="${1:-./data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "📥 Downloading Construction Site Safety dataset to $DATA_DIR ..."

if ! command -v kaggle &> /dev/null; then
    echo "❌ Kaggle CLI tidak terinstall. Install dulu: pip install kaggle"
    exit 1
fi

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "❌ Kaggle API token tidak ditemukan di ~/.kaggle/kaggle.json"
    echo ""
    echo "Cara setup:"
    echo "  1. Login ke https://www.kaggle.com/settings"
    echo "  2. Klik 'Create New Token' di bagian API"
    echo "  3. Save kaggle.json ke ~/.kaggle/kaggle.json"
    echo "  4. chmod 600 ~/.kaggle/kaggle.json"
    exit 1
fi

# Download
kaggle datasets download -d snehilsanyal/construction-site-safety-image-dataset-roboflow

# Extract
echo "📦 Extracting..."
unzip -q -o construction-site-safety-image-dataset-roboflow.zip
rm construction-site-safety-image-dataset-roboflow.zip

echo "✅ Done!"
echo ""
echo "Struktur dataset:"
ls -la
