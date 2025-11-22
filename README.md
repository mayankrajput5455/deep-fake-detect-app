# Deepfake Detection (Image)

## 📁 Project Structure

```deepfake-detect/
├─ data/
│  ├─ train/
│  │  ├─ real/        # real training images
│  │  └─ fake/        # fake training images
│  ├─ validation/     # or "val" (code supports both)
│  │  ├─ real/
│  │  └─ fake/
│  └─ test/
│     ├─ real/        # (optional, can be empty if allow_empty=True)
│     └─ fake/
│
├─ src/
│  ├─ __init__.py
│  ├─ dataset.py      # dataloaders & transforms
│  ├─ models.py       # model (EfficientNet)
│  └─ train.py        # training & evaluation script
│
├─ demo/
│  └─ app.py          # Streamlit web app (upload image → REAL/FAKE)
│
├─ checkpoints/       # saved model weights (created after training)
│  └─ best_auc_XXXX.pt
│
├─ scripts/           # (optional helper scripts)
│  └─ fix_dataset.py  # if you used it for splitting data
│
├─ requirements.txt
└─ README.md

## 2. Install dependencies
pip install -r requirements.txt

## 3. Environment Setup
python -m venv .venv

## 4. Train
python -m src.train --data_root data --epochs 10 --batch_size 8 --workers 0

## 5. Output
Model checkpoints will appear in `checkpoints/`

## 6. Running the code
streamlit run demo/app.py

