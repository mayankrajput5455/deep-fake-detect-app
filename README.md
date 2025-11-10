# Deepfake Detection (Image)

## 1. Dataset Structure
Place your dataset inside `data/`:

data/
  train/real/*.jpg
  train/fake/*.jpg
  validation/real/*.jpg
  validation/fake/*.jpg
  test/real/*.jpg (optional)
  test/fake/*.jpg (optional)

## 2. Install dependencies
pip install -r requirements.txt

## 3. Train
python -m src.train --data_root "data"

## 4. Output
Model checkpoints will appear in `checkpoints/`
