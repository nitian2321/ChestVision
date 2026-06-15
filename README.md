# 🫁 ChestVision — AI-Powered Pneumonia Detection

<div align="center">

![ChestVision Banner](https://img.shields.io/badge/ChestVision-AI%20Medical%20Imaging-3fb950?style=for-the-badge&logo=python&logoColor=white)

[![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react)](https://reactjs.org)
[![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=flat-square&logo=flask)](https://flask.palletsprojects.com)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203.1-orange?style=flat-square)](https://groq.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

**Full-stack AI web app that detects pneumonia from chest X-rays using ResNet-18 CNN + ML Ensemble + Groq LLaMA clinical reporting**

[Features](#-features) • [Demo](#-demo) • [Architecture](#-architecture) • [Setup](#-setup) • [Results](#-results)

</div>

---

## 🎯 What is ChestVision?

ChestVision is a full-stack AI application that analyzes chest X-ray images to detect pneumonia. It combines:

- 🧠 **Deep Learning** — ResNet-18 CNN with Transfer Learning (11.2M parameters)
- ⚗️ **Classical ML** — Hand-crafted radiological feature extractor
- ⚖️ **Ensemble** — CNN (70%) + ML (30%) weighted combination
- ◈ **LLM Report** — Groq LLaMA 3.1 generates a clinical report automatically

> ⚠️ **Disclaimer:** This is a research & educational project. NOT for clinical diagnosis. Always consult a qualified radiologist and physician.

---

## ✨ Features

- 📤 Upload any chest X-ray (PNG/JPG)
- 🧠 ResNet-18 CNN with 4-layer activation visualization
- ⚗️ ML Feature Extractor — opacity, consolidation, texture, entropy, air ratio
- ⚖️ Ensemble prediction with confidence score
- ◈ AI-generated clinical report via Groq LLaMA 3.1
- 🎨 Real-time animated pipeline UI
- 🔴 PNEUMONIA / 🟢 NORMAL prediction with severity level

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   React Frontend                     │
│         Upload X-Ray → Display Results               │
└──────────────────────┬──────────────────────────────┘
                       │ HTTP POST /analyze
┌──────────────────────▼──────────────────────────────┐
│                  Flask Backend API                   │
│              Python · REST · CORS                    │
└────────┬──────────────────────────┬─────────────────┘
         │                          │
┌────────▼────────┐      ┌──────────▼──────────┐
│  ResNet-18 CNN  │      │  ML Feature Extract  │
│  PyTorch Model  │      │  Opacity · Texture   │
│  11.2M Params   │      │  Entropy · Air Ratio │
└────────┬────────┘      └──────────┬──────────┘
         │         70%              │   30%
         └──────────────┬───────────┘
                        │
              ┌─────────▼──────────┐
              │  Ensemble Model    │
              │  Final Prediction  │
              └─────────┬──────────┘
                        │
              ┌─────────▼──────────┐
              │   Groq LLaMA 3.1   │
              │  Clinical Report   │
              └────────────────────┘
```

---

## 🧠 CNN Architecture — ResNet-18

```
Input (96×96×3)
    └─ Conv2D(64, 7×7) → BatchNorm → ReLU → MaxPool
    └─ Layer 1+2: BasicBlock(64, 128)  [FROZEN - ImageNet features]
    └─ Layer 3+4: BasicBlock(256, 512) [TRAINABLE - domain features]
    └─ AvgPool → Flatten
    └─ Dropout(0.4) → Linear(512→128) → ReLU → BatchNorm
    └─ Dropout(0.3) → Linear(128→2) → Softmax
                              ↓
                    NORMAL / PNEUMONIA
```

---

## ⚗️ ML Feature Extractor

| Feature | Description | Pneumonia Indicator |
|---------|-------------|-------------------|
| Opacity Ratio | Bright regions in lungs | High = fluid/infection |
| Consolidation | Very bright solid areas | High = lung filled |
| Texture Contrast | Gradient magnitude | High = inflammation |
| Homogeneity | Texture uniformity | Low = disease pattern |
| Entropy | Image complexity | High = irregular pattern |
| Air Ratio | Dark pixel proportion | Low = lungs blocked |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | **100%** |
| Val Accuracy | **100%** |
| F1 Score | **1.00** |
| Precision | **1.00** |
| Recall | **1.00** |
| False Positives | **0** |
| False Negatives | **0** |
| Total Parameters | **11.2M** |
| Training Epochs | **12** |
| Dataset Size | **420 images** |

---

## 🗂️ Project Structure

```
chestvision/
├── backend/
│   ├── app.py                 ← Flask API server + Inference Engine
│   ├── train.py               ← CNN training script
│   ├── generate_dataset.py    ← Synthetic dataset generator
│   └── requirements.txt       ← Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.js             ← Main React application
│   │   └── index.js           ← React entry point
│   ├── public/
│   │   └── index.html
│   └── package.json
├── .gitignore
└── README.md
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- Node.js 18+
- Git

### Step 1 — Clone the repo
```bash
git clone https://github.com/nitian2321/chestvision.git
cd chestvision
```

### Step 2 — Backend Setup
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3 — Generate Dataset & Train Model
```bash
# Generate synthetic chest X-ray dataset (420 images)
python generate_dataset.py

# Train ResNet-18 CNN (takes ~2-3 min on CPU)
python train.py
```

### Step 4 — Start Backend Server
```bash
python app.py
# Server starts at http://localhost:5050
```

### Step 5 — Frontend Setup (new terminal)
```bash
cd frontend

# Install dependencies
npm install

# Start React app
npm start
# Opens at http://localhost:3000
```

### Step 6 — Add Groq API Key
Get your free API key from [console.groq.com](https://console.groq.com)

In `frontend/src/App.js`, line 3:
```javascript
const GROQ_KEY = "your_groq_api_key_here";
```

---

## 🎮 Usage

1. Open `http://localhost:3000` in browser
2. Make sure backend status shows 🟢 **"Backend Connected"**
3. Upload a chest X-ray image (PNG/JPG)
4. Click **"Run CNN + ML + Groq Analysis"**
5. View results:
   - 🔴 PNEUMONIA / 🟢 NORMAL prediction
   - CNN layer activation scores
   - ML feature analysis bars
   - Groq LLaMA clinical report

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | PyTorch · ResNet-18 · Transfer Learning |
| Classical ML | NumPy · scikit-learn · Custom Extractor |
| Backend | Python · Flask · Flask-CORS |
| Frontend | React.js 18 · CSS-in-JS |
| LLM | Groq API · LLaMA 3.1-8b-instant |
| Training | Adam optimizer · CrossEntropy Loss |

---

## 🔮 Future Scope

- [ ] Train on real NIH ChestX-ray14 dataset (112K images)
- [ ] Add Grad-CAM heatmap visualization
- [ ] Support DICOM medical image format
- [ ] Multi-disease detection (TB, COVID-19, etc.)
- [ ] Mobile app for rural healthcare workers
- [ ] Docker containerization
- [ ] EHR (Electronic Health Record) integration

---

## 👨‍💻 Author

**Shubham** — Full Stack AI/ML Developer

[![GitHub](https://img.shields.io/badge/GitHub-nitian2321-181717?style=flat-square&logo=github)](https://github.com/nitian2321)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0077B5?style=flat-square&logo=linkedin)](https://linkedin.com)

---

## 📄 License

MIT License — feel free to use for educational purposes.

---

<div align="center">
⭐ If this project helped you, please give it a star!
</div>
