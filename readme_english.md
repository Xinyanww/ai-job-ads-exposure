# AI Job Exposure Analysis

## 1. Research Overview

This project investigates how artificial intelligence (AI) affects occupational exposure across job postings and firm-level labor demand signals.

The core goal is to construct a measurable and robust estimate of "AI exposure" in labor market text data using large language models (LLMs), and to analyze its distribution across firms and time.

This project focuses on:
- Measuring AI-related exposure in job advertisements
- Constructing scalable LLM-based classification pipelines
- Evaluating robustness of deduplication and aggregation strategies
- Generating firm-level and time-varying AI exposure indicators

---

## 2. Methodological Framework

The pipeline consists of three main components:

### (1) Text-to-Label Mapping via LLM
Job advertisements are processed using a large language model to classify AI-related exposure signals.

Each job description is mapped into structured labels representing:
- AI relevance
- task-level exposure signals
- firm-level aggregation inputs

---

### (2) Deduplication and Robust Aggregation
Because job postings often contain repeated or near-duplicate entries, we implement a deduplication pipeline to ensure:

- Robust firm-level aggregation
- Reduction of repeated postings bias
- Stability across different filtering thresholds

We evaluate robustness across multiple deduplication strategies.

---

### (3) Temporal and Firm-Level Aggregation
We construct:
- Annual AI exposure shares
- Firm-level exposure indices
- Distributional statistics of AI-related job postings

---

## 3. Pipeline Overview

The full pipeline is structured as:

Raw Job Ads
    ↓
LLM-based Classification (LLM_API.py)
    ↓
Deduplication & Robustness Checks (DEDUP_ROBUSTNESS.py)
    ↓
Aggregation & Analysis (ra_task_solution.py)
    ↓
Final Outputs (firm-level & annual AI exposure measures)

---

## 4. Key Contributions

This project contributes in three ways:

### (1) Scalable LLM-based measurement framework
We demonstrate how LLMs can be used to transform unstructured job advertisement text into structured economic indicators.

### (2) Robust exposure construction
We explicitly test sensitivity of AI exposure measures to:
- deduplication rules
- aggregation choices
- sample construction thresholds

### (3) Firm-level labor market measurement
We construct interpretable firm-level AI exposure indices that can be used for downstream economic analysis.

---

## 5. Reproducibility

To reproduce the results:

pip install -r requirements.txt

Then run:

python ra_task_solution.py

---

## 6. File Structure

- LLM_API.py : LLM-based classification pipeline
- DEDUP_ROBUSTNESS.py : robustness analysis for deduplication strategies
- ra_task_solution.py : main analysis pipeline
- requirements.txt : dependencies

---

## 7. Notes

This repository is designed for research and replication purposes.
Intermediate outputs are not required for reproduction and are excluded from version control.
