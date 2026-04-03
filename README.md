# 🧠 Deepfake Detection (Image-Based)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Accuracy](https://img.shields.io/badge/Model%20Accuracy-Coming%20Soon-yellow.svg)
![Contributions](https://img.shields.io/badge/Contributions-Welcome-orange.svg)

---

## 🚀 Overview

A deep learning-based system to detect **AI-generated (fake) faces from images**.  
The model classifies images as **REAL** or **FAKE**, helping tackle challenges in synthetic media detection.

---

## 📁 Project Structure
```
deepfake-detect/
├── data/
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── validation/
│   │   ├── real/
│   │   └── fake/
│   └── test/
│       ├── real/
│       └── fake/
├── src/
│   ├── dataset.py
│   ├── models.py
│   └── train.py
├── demo/
│   └── app.py
├── checkpoints/
├── scripts/
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/deepfake-detect.git
cd deepfake-detect
```

### 2. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🏋️ Training
```bash
python -m src.train --data_root data --epochs 10 --batch_size 8 --workers 0
```

---

## 🧪 Run the App
```bash
streamlit run demo/app.py
```

---

## 🧠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| Streamlit | Demo web app |

---

## 📌 Future Improvements

- [ ] Grad-CAM visualization
- [ ] Higher accuracy with larger datasets
- [ ] Deployment (AWS / Docker)

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
