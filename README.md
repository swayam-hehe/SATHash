# 🛰️ SATHash — Self-Supervised Satellite Image Retrieval

AI-powered deep hashing system for fast, scalable similarity search on multispectral satellite imagery.

![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red?style=flat-square&logo=pytorch)
![FAISS](https://img.shields.io/badge/FAISS-SimilaritySearch-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-orange?style=flat-square&logo=streamlit)
![Self-Supervised](https://img.shields.io/badge/AI-Self--Supervised-green?style=flat-square)
![Deep Hashing](https://img.shields.io/badge/Technique-DeepHashing-purple?style=flat-square)
![Satellite](https://img.shields.io/badge/Domain-Satellite%20Imagery-darkgreen?style=flat-square)
## 🎯 The Problem
Satellite imagery is massive and difficult to search efficiently. Traditional methods are slow, require labeled data, and don’t scale.

## 💡 Our Solution
SATHash uses self-supervised deep learning and binary hashing to retrieve similar satellite images in milliseconds — without any labeled data.

## ⚙️ How It Works
1. Input satellite image (10-band Sentinel-2)
2. Feature extraction via SpectralHashNetV3
3. Convert to 64-bit binary hash
4. FAISS search using Hamming distance
5. Retrieve top-K similar images

## 📊 Results
- 99.4% unique hash codes  
- Balanced 64-bit representations  
- Precision@5: 72.6%  
- Millisecond-level retrieval  

## 🧰 Tech Stack
- PyTorch  
- FAISS  
- Streamlit  
- NumPy  
- Rasterio  

## 🚀 Applications
- Urban planning  
- Environmental monitoring  
- Agriculture analysis  
- Disaster response  
