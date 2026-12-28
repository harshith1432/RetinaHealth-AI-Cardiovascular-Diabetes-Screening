# Retinal AI: Cardiovascular & Diabetes Risk Screening Platform (v4.0.0)

[![CI](https://github.com/harshith1432/RetinaHealth-AI-Cardiovascular-Diabetes-Screening/actions/workflows/ci.yml/badge.svg)](https://github.com/harshith1432/RetinaHealth-AI-Cardiovascular-Diabetes-Screening/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/python-3.12-blue.svg)

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Flask Version](https://img.shields.io/badge/Flask-3.0%2B-green.svg)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Inception--v3-orange.svg)](https://www.tensorflow.org/)
[![Database](https://img.shields.io/badge/Database-PostgreSQL%20%7C%20SQLite3-blue.svg)](https://www.postgresql.org/)
[![License](https://img.shields.io/badge/License-Academic%20%2F%20Research-lightgrey.svg)]()

> **A production-grade, multi-modal clinical AI screening platform combining Digital Retinal Fundus Photography with patient biomarkers to predict Diabetic Retinopathy (5 stages), Systemic Diabetes Risk, ACC/AHA Hypertension Stage, and 10-Year Cardiovascular Disease (CVD) Risk non-invasively in real time.**

---

## Table of Contents
1. [About the Software](#1-about-the-software)
2. [Key Features & Capabilities](#2-key-features--capabilities)
3. [System Architecture & Technology Stack](#3-system-architecture--technology-stack)
4. [Prerequisites & System Requirements](#4-prerequisites--system-requirements)
5. [Step-by-Step Installation Guide](#5-step-by-step-installation-guide)
6. [Configuration & Environment Variables](#6-configuration--environment-variables)
7. [Running the Software](#7-running-the-software)
8. [Default User & Admin Credentials](#8-default-user--admin-credentials)
9. [Complete Software Workflow Guide](#9-complete-software-workflow-guide)
10. [Generating the Official PDF Project Report](#10-generating-the-official-pdf-project-report)
11. [Project Directory Structure](#11-project-directory-structure)
12. [Medical & Academic Disclaimer](#12-medical--academic-disclaimer)

---

## 1. About the Software

The human retina is the only anatomical site in the human body where the microvascular circulation (arterioles and venules) can be directly visualized non-invasively. Pathological microvascular changes—such as arteriolar narrowing, venular dilatation, microaneurysms, hemorrhages, and vascular tortuosity—mirror systemic endothelial damage occurring in the heart, kidneys, and brain.

**RetinaHealth AI (v4.0.0)** allows clinicians and patients to obtain comprehensive, non-invasive risk assessments from digital color retinal fundus photographs. The platform uses a **Retina-First Architecture**: while biochemical vitals (blood pressure, fasting glucose, lipid profiles) can be optionally supplied, the deep neural network can perform systemic disease risk estimation directly from the retinal image alone.

```
                      +---------------------------------------+
                      |   Retinal Fundus Photograph Upload    |
                      |   (Standard Digital Color Fundus CFP) |
                      +-------------------+-------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Automated Photometric Quality Check   |
                      | (Luminance, Contrast, Variance, Color)|
                      +-------------------+-------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Expectation-Maximization (EM) GMM     |
                      | Unsupervised Lesion Color Clustering  |
                      +-------------------+-------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Inception-v3 Deep Latent Extraction   |
                      | (2048-Dimensional Latent Bottleneck)  |
                      +-------------------+-------------------+
                                          |
          +-------------------------------+-------------------------------+
          |                               |                               |
          v                               v                               v
+-------------------+           +-------------------+           +-------------------+
| 5-Stage Diabetic  |           | Systemic Diabetes |           | 10-Year CVD Risk  |
| Retinopathy (DR)  |           | & Glycemic State  |           | & Vascular Hazard |
| (Softmax Classes) |           | (MLP Neural Head) |           | (MLP Neural Head) |
+-------------------+           +-------------------+           +-------------------+
          |                               |                               |
          +-------------------------------+-------------------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Class Activation Mapping (CAM Heatmap)|
                      | Explainable AI Visual Heatmap Overlay |
                      +-------------------+-------------------+
                                          |
                                          v
                      +---------------------------------------+
                      | Dynamic Results UI & Printable Report |
                      | (Plain-Language Summary & PDF Export) |
                      +---------------------------------------+
```

---

## 2. Key Features & Capabilities

- 👁️ **5-Stage Diabetic Retinopathy Classification**: International clinical grading from Grade 0 (Normal) to Grade 4 (Proliferative DR).
- 🩺 **Systemic Diabetes Risk Estimation**: Neural network prediction of systemic diabetes and glycemic progression based on 2048-d retinal features.
- ❤️ **10-Year Cardiovascular Event Risk**: Computes CVD probability and vascular hazard ratios based on retinal remodeling and patient age.
- 🩸 **ACC/AHA Hypertension Staging**: Classifies blood pressure status into Normal, Elevated, Stage 1, and Stage 2 Hypertension.
- 🔍 **Explainable AI (CAM Heatmaps)**: Live visual Class Activation Maps highlighting the exact retinal regions driving AI decisions.
- 🎨 **EM Gaussian Mixture Segmentation**: Unsupervised color clustering to isolate optic disc morphology, blood vessels, and exudates.
- 👤 **Role-Based Access Control (RBAC)**: Dedicated Super Admin Command Center and user-isolated Patient Portals.
- 📄 **Printable Official Clinical Reports**: Publication-quality, EHR-ready printable reports (`/report/<prediction_id>`) with side-by-side imaging grids.
- 💬 **Plain-Language Patient Summaries**: Translates clinical machine learning outputs into clear, empathetic, non-jargon explanations with action steps.
- 💾 **Dual Database Architecture**: Primary PostgreSQL relational storage (with JSONB support) + automatic SQLite3 offline fallback.

---

## 3. System Architecture & Technology Stack

| Layer | Technology | Description |
|---|---|---|
| **Backend & Web Framework** | Python 3.10+ & Flask 3.x | Lightweight, decoupled Service-Oriented Architecture (SOA). |
| **Deep Learning Engine** | TensorFlow (Inception-v3) | Frozen graph `retrained_graph.pb` with 2048-d bottleneck extraction. |
| **Machine Learning & Math** | NumPy, SciPy & Scikit-Learn | Matrix operations, GMM clustering, ROC/AUC calculation. |
| **Image Processing** | Pillow (PIL) & Matplotlib | Decodes, validates, resizes images and generates JET colormap overlays. |
| **Primary Database** | PostgreSQL 15/16 | Relational user profiles and multi-modal screening records (`JSONB`). |
| **Fallback Database** | SQLite3 | Embedded zero-configuration local database for offline fallback. |
| **Frontend & UI/UX** | Bootstrap 5.3.2 & Custom CSS | Responsive healthcare design system with light/dark contrast and print CSS. |
| **PDF Generation Engine** | ReportLab 4.x | Generates comprehensive academic and clinical project report PDFs. |
| **Production WSGI** | Waitress (Windows) / Gunicorn (Linux) | High-performance multi-threaded production HTTP servers. |

---

## 4. Prerequisites & System Requirements

Before running the application, make sure your system has:
- **Operating System**: Windows 10/11, Ubuntu/Debian Linux, or macOS.
- **Python**: Version **3.10, 3.11, 3.12, or 3.13**.
- **RAM**: Minimum 4 GB (8 GB recommended for deep learning inference).
- **Disk Space**: At least 500 MB of free storage.
- **Web Browser**: Google Chrome, Mozilla Firefox, Microsoft Edge, or Safari.

---

## 5. Step-by-Step Installation Guide

Follow these commands to install and set up the software from scratch:

### Step 1: Open Terminal and Navigate to Project Directory
```bash
# Example for Windows:
cd "d:\projects softwares\Heart Disease Retinal COde"

# Example for Linux / macOS:
cd "/path/to/Heart Disease Retinal COde"
```

### Step 2: Create a Python Virtual Environment
Creating a virtual environment ensures dependencies are isolated cleanly:
```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

- **Windows (PowerShell)**:
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
  *(If PowerShell gives a script execution policy error, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first)*

- **Windows (Command Prompt / CMD)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```

- **Linux / macOS (Bash / Zsh)**:
  ```bash
  source .venv/bin/activate
  ```

### Step 4: Upgrade pip and Install Dependencies
Run this single command to automatically install all required packages:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Configuration & Environment Variables

The application runs with sensible defaults out of the box. You can optionally customize settings by editing or creating a `.env` file in the project root:

```ini
# Flask Environment Settings
FLASK_ENV=development
FLASK_DEBUG=1
SECRET_KEY=retina_health_secure_session_key_2026

# Database Connection (Optional - defaults to SQLite fallback if PostgreSQL is not running)
DATABASE_URL=postgresql://postgres:Harshith%401432@127.0.0.1:5432/Heartdisease

# Super Admin Credentials
SUPER_ADMIN_USERNAME=admin@retinahealth.org
SUPER_ADMIN_PASSWORD=Admin@Retina2026!
SUPER_ADMIN_NAME=Super Admin

# Upload File Limit (32 MB)
MAX_CONTENT_LENGTH=33554432
SESSION_COOKIE_SECURE=0
```

---

## 7. Running the Software

### Method A: Development Mode (with Live Hot-Reload)
```bash
python app1.py
```
After starting, open your web browser and navigate to:
👉 **`http://127.0.0.1:5000`** (or `http://localhost:5000`)

---

### Method B: Production Deployment

#### On Windows (via Waitress WSGI Server):
```bash
waitress-serve --port=5000 app1:app
```

#### On Linux / macOS (via Gunicorn WSGI Server):
```bash
gunicorn --workers=4 --bind 0.0.0.0:5000 app1:app
```

---

## 8. Default User & Admin Credentials

The platform comes pre-configured with the following default administrator account:

| Account Type | Email Address | Password | Access Rights |
|---|---|---|---|
| **Super Admin** | `admin@retinahealth.org` | `Admin@Retina2026!` | Global command center, system analytics, all patient screening records. |
| **New Patient** | *(Self-register via `/register`)* | *(User-defined $\ge 8$ chars)* | Personal patient portal, private screening history, report downloads. |

---

## 9. Complete Software Workflow Guide

```
+----------------+      +----------------+      +--------------------+
| 1. Landing     | ---> | 2. Sign In     | ---> | 3. Role Portal     |
|    Page        |      |    / Register  |      |    (Admin/Patient) |
+----------------+      +----------------+      +---------+----------+
                                                          |
                                                          v
+----------------+      +----------------+      +--------------------+
| 6. Printable   | <--- | 5. Interactive | <--- | 4. Screening Hub   |
|    Report      |      |    Results UI  |      |    (Image Dropzone)|
+----------------+      +----------------+      +--------------------+
```

### 1. Landing Page (`/first` & `/`)
- Visual overview of the platform, 4-step workflow guide, and held-out validation statistics.
- Click **"Start Screening"** or **"Sign In"** to begin.

### 2. Authentication (`/login` & `/register`)
- Sign in with Super Admin credentials or register a new patient/clinician profile.

### 3. Role-Based Dashboards (`/dashboard`)
- **Admin Command Center (`/admin`)**: Telemetry metrics, total volume, risk distribution charts, and global record lookup.
- **Patient Portal (`/patient-portal`)**: View personal screening history, risk badges, and direct report download links.

### 4. Main Screening Studio (`/index`)
- **Step 1: Patient Information**: Enter Patient Name, ID/MRN, and optional Age & Sex.
- **Step 2: Upload Retinal Image**: Drag and drop a Color Fundus Photograph (JPG, JPEG, PNG) into the upload dropzone. Sample images are available in the `Test Images/` folder.
- **Step 3: Select Clustering**: Choose segmentation granularity ($k=2$ to $8$, default $k=3$).
- Click **"Run Retinal AI Screening"**.

### 5. Interactive Results Dashboard
- View the **Patient-Friendly Plain-Language Summary** (Eye & Sugar Health, Blood Pressure, Heart & Circulation).
- Inspect the **Tri-Modal Risk Gauges** (Diabetic Retinopathy Stage, Diabetes Risk %, Hypertension Stage, CVD Risk %).
- Explore the **Explainability Visualizer**:
  - Original Fundus Photo
  - Standardized Inception-v3 Preprocessed Image
  - EM Gaussian Color Clustered Image
  - Live Class Activation Map (CAM) with adjustable opacity overlay.

### 6. Official Clinical Screening Report (`/report/<prediction_id>`)
- Formatted medical document ready for clinical printing (`Ctrl + P` / `Cmd + P` or click **"Print Official Report"**).
- Includes patient profile, multi-image side-by-side comparison, risk metrics table, and physician attestation block.

### 7. Historical Archive & Model Evaluation (`/history` & `/chart`)
- **`/history`**: Searchable, paginated archive of past screenings isolated by user account.
- **`/chart`**: Live held-out test evaluation benchmarks, $5 \times 5$ confusion matrix, ROC-AUC, and Precision-Recall curves.

---

## 10. Generating the Official PDF Project Report

The repository includes a dedicated Python script that generates a publication-quality, multi-chapter academic project report PDF:

```bash
python generate_project_pdf.py
```

This compiles a document named **`document.pdf`** (and **`RetinaHealth_AI_Complete_Project_Report.pdf`**) containing:
- Executive Abstract & Project Metadata Cover Sheet.
- Chapter 1: Introduction, Problem Statement & Clinical Motivation.
- Chapter 2: Literature Review, ETDRS Standards & Oculomics Foundation.
- Chapter 3: System Architecture & Multi-Tier Topology.
- Chapter 4: Inception-v3 Neural Architecture, MLP Risk Heads & CAM Derivations.
- Chapter 5: Dataset Provenance, 70/15/15 Patient-Level Split & Quality Pre-Screening.
- Chapter 6: Step-by-Step Software Flow & Plain-Language Summary Engine.
- Chapter 7: Verification, QA Report & Defensive Error Handling.
- Chapter 8: Experimental Benchmarks, Sensitivity, Specificity & Confusion Matrix.
- Chapter 9: Security, HIPAA Alignment & Patient Data Isolation.
- Chapter 10: Conclusion, Project Strengths & Future Research Scope.
- Appendices & Academic Literature Citations.

---

## 11. Project Directory Structure

```
d:/projects softwares/Heart Disease Retinal COde/
├── app.py & app1.py             # Primary Application WSGI Controllers & Routes
├── config.py                    # Central Configuration & Environment Variable Loader
├── document.md                  # Comprehensive Technical Project Documentation
├── document.pdf                 # Academic & Engineering Project Report PDF
├── generate_project_pdf.py      # Automated PDF Report Generation Engine
├── requirements.txt             # Python Package Dependencies
├── README.md                    # Project Guide & Running Instructions
├── retrained_graph.pb           # Inception-v3 Deep Convolutional Frozen Graph
├── retrained_labels.txt         # 5-Stage Retinopathy Diagnostic Labels
├── dataset/                     # Audited Clinical Fundus Image Dataset
├── models/                      # Trained Diabetes, Hypertension & CVD Neural Heads
│   ├── cardiovascular/          # Weights & metadata for CVD risk model
│   ├── diabetes/                # Weights & metadata for diabetes risk model
│   ├── hypertension/            # Weights & metadata for hypertension risk model
│   └── retinal_classifier/      # Retinal feature classifier definitions
├── model_evaluation/            # Validation Curves, ROC/PR Data & Confusion Matrices
├── services/                    # Decoupled Business Logic & AI Services
│   ├── clinical_service.py      # Patient vitals parser & validation rules
│   ├── clustering_service.py    # EM Gaussian Mixture color segmentation
│   ├── dataset_audit_service.py # SHA-256 deduplication & patient split verifier
│   ├── db_service.py            # PostgreSQL & SQLite3 relational storage layer
│   ├── evaluation_service.py    # ROC/AUC, PR-AUC & confusion matrix generator
│   ├── fusion_service.py        # 25-dimensional multi-modal feature fusion
│   ├── history_service.py       # Isolated historical query & image archiver
│   ├── prediction_service.py    # Central 10-stage screening pipeline orchestrator
│   ├── quality_service.py       # Photometric luminance & contrast quality gate
│   ├── retinal_service.py       # Inception-v3 inference & live CAM heatmap engine
│   └── risk_models.py           # Dedicated neural risk models for CVD/HTN/Diabetes
├── static/                      # Static Assets (Healthcare Theme CSS, JS, Images)
│   ├── css/healthcare-theme.css # Custom healthcare design system
│   └── images/                  # Uploads, CAM overlays & EM cluster plots
├── templates/                   # Jinja2 HTML Templates
│   ├── base.html                # Navigation shell & theme provider
│   ├── first.html               # Modern landing / welcome page
│   ├── login.html               # Secure authentication portal
│   ├── register.html            # User & patient registration
│   ├── index.html               # Main screening dropzone & results dashboard
│   ├── report.html              # Printable clinical screening report
│   ├── admin_dashboard.html     # Super admin command center
│   ├── patient_portal.html      # Isolated patient profile & scans
│   ├── chart.html               # Model evaluation & performance metrics
│   └── history.html             # Historical records archive
└── Test Images/                 # Sample Retinal Fundus Images for Testing
```

---

## 12. Medical & Academic Disclaimer

> **IMPORTANT CLINICAL & LEGAL NOTICE**:
> This software is an **AI-powered clinical screening and research decision-support platform**. It is designed for academic, exploratory, and pre-screening decision support. **It does not issue a definitive medical diagnosis** and must not replace professional clinical evaluation by qualified ophthalmologists, optometrists, cardiologists, or endocrinologists. All risk estimates, severity classifications, and hemodynamic indices should be interpreted in conjunction with standard laboratory diagnostic evaluations and patient history.
