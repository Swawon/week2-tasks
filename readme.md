# 📊 Week 2 Tasks – Data Analysis, Processing & Machine Learning

This repository contains the implementation of **four practical data science and analytics tasks** for Week 2 of the course/project.  
Each task builds on different aspects of **data processing, analysis, visualization, and modeling** using Python.

---

## 📂 Repository Structure

The `week2-tasks` repository is organized into multiple task folders, a mathematics presentation folder, and supporting files.  
**Task1** contains an NLTK-based Text Analytics application built with Streamlit, along with a `sample_data` directory and a README.  
**Task2** focuses on data cleaning, schema inference, and feature engineering, including its main Python script, a `sample_data` directory, and a README.  
**Task3** covers high-performance time series analysis, featuring the main script, example datasets, and a README.  
**Task4** provides a complete regression and classification analysis on the Diamonds dataset. It includes `diamonds_analysis.py`, a supporting `utils.py` file, a `results` directory with all output metrics and plots (such as regression summaries, RMSE values, feature importance charts, classification accuracy, confusion matrix, correlation matrix, PCA accuracy, and diagnostics), and a presentation. 

**Presentation** folder contains mathematics-related presentations, including `Linear_Algebra` and `Calculus` in PDF

---

## 📝 Task Overview

### **Task 1 – NLTK Text Analytics App**
- **Goal:** Build an interactive **Streamlit app** for NLP-based text analytics.
- **Features:**
  - Tokenization, stopword removal, lemmatization
  - POS tagging
  - Frequency analysis, n-gram visualization
  - Sentiment analysis trend chart
- **Libraries:** `nltk`, `streamlit`, `matplotlib`, `pandas`

---

### **Task 2 – Data Cleaning, Schema Inference, Feature Engineering**
- **Goal:** Clean messy real-world datasets, normalize schema, and prepare for ML.
- **Steps:**
  - Handle missing values & outliers
  - Convert categorical variables
  - Perform schema normalization
  - Generate polynomial & interaction features

---

### **Task 3 – High-Performance Time Series Analysis**
- **Goal:** Efficiently compute rolling statistics, EWMA, FFT using Pandas & NumPy.
- **Highlights:**
  - Benchmark Pandas vs. NumPy striding
  - Band-pass filtering with FFT
  - Performance plots for rolling computations

---

### **Task 4 – Diamonds Dataset Analysis (Regression & Classification)**
- **Goal:** Analyze `diamonds` dataset for price prediction and premium classification.
- **Workflow:**
  1. Data loading & inspection
  2. Cleaning (missing values, outliers)
  3. Feature engineering (volume, codes)
  4. Scaling numerical features
  5. Regression (OLS) with polynomial features
  6. Classification (Logistic Regression)
  7. PCA-based classification
  8. Diagnostics (correlation, condition number, class distribution)
- **Outputs:**
  - Regression summary & RMSE
  - Feature importance plots
  - Confusion matrix
  - PCA classification accuracy
  - LaTeX Beamer presentation summarizing challenges, solutions, and results

---


