# 🔬 XAI-DR EarlyDetect

**Explainable AI for Early Detection of Diabetic Retinopathy**

## 📋 Overview

This project implements an explainable AI system for detecting Diabetic Retinopathy (DR) from retinal fundus images. The system uses Grad-CAM to provide visual explanations for its predictions, helping clinicians understand the AI's decision-making process.

## ✨ Features

- **Automated DR Detection**: Classifies DR severity into 5 categories (No DR to Proliferative DR)
- **Explainable AI**: Visual heatmaps showing which regions influenced the prediction
- **Fast API**: RESTful API for integration with clinical systems
- **Web Interface**: User-friendly Gradio interface for easy testing
- **Real-time Processing**: Analyzes images in seconds

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/xai-dr-earlydetect.git
cd xai-dr-earlydetect

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt