# Submission Abstract

## Paper Details

**Title**: Ordinal and Multiclass Health State Classification for Turbofan Engine Prognostics

**Author**: Kyle T. Jones (Databricks)

**Contact**: k.jones@databricks.com

---

## Abstract (Plain Text)

Health state classification discretizes continuous Remaining Useful Life (RUL) into interpretable categories (Healthy, Warning, Distress) for condition-based maintenance decisions. We compare ordinal regression ensembles against multiclass Random Forest on NASA's CMAPSS turbofan benchmark across three robustness dimensions: in-domain accuracy, cross-dataset transfer, and censoring stress. Using 690 experiments on four CMAPSS subsets, we show that multiclass Random Forest matches or exceeds ordinal performance (95.3% vs 94.7% in-domain), maintains better cross-domain robustness (73% vs 63% accuracy on friendly transfers), and degrades more gracefully under hostile transfers (50% vs 49% on FD003→FD002/FD004). Censoring experiments reveal that early-life cycles (RUL > 50) provide critical degradation context, while late-life cycles (RUL < 20) add minimal predictive value. These results show that operating condition diversity and monitoring completeness dominate model performance, while ordinal constraints provide no robustness advantage under domain shift.

---

## Metrics

- **Word count**: 150 words
- **Character count**: 1,028 characters (with spaces)
- **Sentence count**: 4 sentences

---

## Keywords (suggested)

- Predictive maintenance
- Health state classification
- Ordinal regression
- Transfer learning
- Domain adaptation
- Turbofan engines
- CMAPSS benchmark
- Random Forest
- Condition-based maintenance
- Remaining useful life

---

## Submission Categories (IEEE)

**Primary**: Industrial Informatics

**Secondary**: 
- Prognostics and Health Management
- Machine Learning Applications
- Reliability Engineering

---

## One-Sentence Summary

We demonstrate through 690 experiments on NASA turbofan data that operating condition diversity and monitoring completeness dominate health state classification performance, while ordinal structure provides no robustness advantage over standard multiclass methods.

---

## For Copy/Paste (No formatting)

Health state classification discretizes continuous Remaining Useful Life (RUL) into interpretable categories (Healthy, Warning, Distress) for condition-based maintenance decisions. We compare ordinal regression ensembles against multiclass Random Forest on NASA's CMAPSS turbofan benchmark across three robustness dimensions: in-domain accuracy, cross-dataset transfer, and censoring stress. Using 690 experiments on four CMAPSS subsets, we show that multiclass Random Forest matches or exceeds ordinal performance (95.3% vs 94.7% in-domain), maintains better cross-domain robustness (73% vs 63% accuracy on friendly transfers), and degrades more gracefully under hostile transfers (50% vs 49% on FD003→FD002/FD004). Censoring experiments reveal that early-life cycles (RUL > 50) provide critical degradation context, while late-life cycles (RUL < 20) add minimal predictive value. These results show that operating condition diversity and monitoring completeness dominate model performance, while ordinal constraints provide no robustness advantage under domain shift.

