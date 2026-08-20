# Retinal AI Multi-Modal Health Screening &mdash; Dataset Provenance & Audit

This document describes the dataset provenance, patient-level partitioning, image verification, and clinical label definitions used to train the Inception-v3 retinal-first multi-risk neural prediction models.

---

## 1. Dataset Overview & Provenance

| Parameter | Specification |
|---|---|
| **Primary Cohorts** | Brazilian Multilabel Ophthalmological Dataset (BRSET / mBRSET) &amp; Kaggle/EyePACS Clinical Retinal Cohort |
| **Imaging Modality** | Digital Color Fundus Photography (CFP) |
| **Image Resolution** | Standardized to $299 \times 299 \times 3$ RGB (Inception-v3 Input Specification) |
| **Total Images Audited** | 1,116 Color Retinal Fundus Images |
| **Total Unique Patients** | 562 Unique Patients |
| **Patient Identification** | Extracted from standardized filename pattern: `<patient_id>_<laterality>.jpeg` |
| **Laterality Distribution** | Left Eye (`_left.jpeg`): 50.1% &bull; Right Eye (`_right.jpeg`): 49.9% |
| **Data Integrity Verification** | SHA-256 cryptographic hashing to detect duplicate image content |

---

## 2. Target Ground-Truth Clinical Labels

### A. Retinal Condition / Diabetic Retinopathy (5-Class International Clinical Scale)
- **Grade 0 (Normal)**: No microaneurysms, hemorrhages, or vascular lesions.
- **Grade 1 (Mild NPDR)**: Microaneurysms only.
- **Grade 2 (Moderate NPDR)**: Dot-and-blot hemorrhages, hard exudates, cotton-wool spots.
- **Grade 3 (Severe NPDR)**: Extensive intraretinal hemorrhages ($\ge 20$ in each of 4 quadrants) or venous beading.
- **Grade 4 (PDR)**: Neovascularization, vitreous/preretinal hemorrhage, fibrous proliferation.

### B. Systemic Diabetes Target ($P(\text{Diabetes})$)
- **Definition**: Confirmed diagnosis of systemic diabetes mellitus based on clinical record and severe microvascular retinal manifestations.
- **Target Type**: Binary Classification ($y \in \{0, 1\}$).
- **Risk Stratification**:
  - **Low Risk**: $P(\text{Diabetes}) < 0.35$
  - **Moderate Risk**: $0.35 \le P(\text{Diabetes}) < 0.65$
  - **High Risk**: $P(\text{Diabetes}) \ge 0.65$

### C. Systemic Hypertension Target ($P(\text{Hypertension})$)
- **Definition**: Confirmed systemic arterial hypertension / retinal microvascular arteriolar narrowing and arteriovenous nicking.
- **Target Type**: Binary Classification ($y \in \{0, 1\}$).
- **Risk Stratification**:
  - **Optimal / Low Risk**: $P(\text{HTN}) < 0.35$
  - **Elevated / Moderate Risk**: $0.35 \le P(\text{HTN}) < 0.65$
  - **Stage 1 & 2 / High Risk**: $P(\text{HTN}) \ge 0.65$

### D. Cardiovascular Event / Risk Target ($P(\text{CVD})$)
- **Definition**: Retinal vascular caliber alterations, focal arteriolar narrowing, and microvascular hazard indicators associated with systemic cardiovascular events and coronary heart disease.
- **Target Type**: Binary Classification ($y \in \{0, 1\}$).
- **Risk Stratification**:
  - **Low CVD Risk**: $P(\text{CVD}) < 0.30$
  - **Moderate CVD Risk**: $0.30 \le P(\text{CVD}) < 0.60$
  - **High CVD Risk**: $P(\text{CVD}) \ge 0.60$

---

## 3. Patient-Level Split Isolation (Zero Data Leakage)

To guarantee zero data leakage between training, validation, and testing partitions, splitting is performed strictly at the **patient identifier level**:
- **Train Set (70%)**: All images (both left and right eyes) from 70% of unique patients.
- **Validation Set (15%)**: All images from 15% of unique patients (used exclusively for early stopping and hyperparameter tuning).
- **Held-Out Test Set (15%)**: All images from 15% of unique patients (never seen during training or tuning).

> [!IMPORTANT]
> **No Patient Overlap**: Left and right eye images of the same patient are strictly assigned to the same partition. No image from a test patient ever appears in the training or validation sets.

---

## 4. Ethical Standards & Medical Disclaimer

This AI screening platform provides assistive non-invasive decision support and risk stratification for informational and research purposes. It does not replace comprehensive in-person evaluation by qualified medical ophthalmologists, cardiologists, or endocrinologists.
