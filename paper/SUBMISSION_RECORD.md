# Paper Submission Record

## Submission Details

**Date Submitted**: December 15, 2024  
**Submitted To**: IEEE ICPHM 2026 Conference (IEEE International Conference on Prognostics and Health Management 2026)  
**Submission System**: EDAS  
**Paper Title**: Ordinal and Multiclass Health State Classification for Turbofan Engine Prognostics  
**Author**: Kyle Jones (Databricks, k.jones@databricks.com)

---

## File Information

**Submitted File**: `ordinal_health_states.pdf`  
**File Size**: 253 KB  
**SHA256 Checksum**: `e43c5a8bd0f02f4ce98a680601d7c5e75fd33e315f877db11c3c2964d9aca1fb`

**Git Commit**: `f8e3f2f3b3d30f18514050db1a91d9d79ccf94eb`  
**Commit Date**: 2025-12-15 11:35:43 -0600

---

## Submission Status

✅ **Uploaded successfully to EDAS**  
✅ **Accepted by submission system**  
✅ **Entered review queue**

### Technical Validation Results

| Check | Status | Notes |
|-------|--------|-------|
| Author listed | ✅ PASS | Kyle Jones on first page |
| Font types | ✅ PASS | All Type 1/CID TrueType fonts |
| Top margin | ✅ PASS | 0.75 in (IEEE compliant) |
| Bottom margin | ✅ PASS | 1.15 in (exceeds IEEE 1.00 in min) |
| Left margin | ✅ PASS | 0.625 in (IEEE compliant) |
| Right margin | ✅ PASS | 0.625 in (IEEE compliant) |
| PDF eXpress cert | ⏳ PENDING | Required only for camera-ready if accepted |

---

## Paper Content Summary

**Research Question**: Does ordinal structure provide robustness advantages for health state classification under domain shift and censoring stress?

**Key Finding**: Operating condition diversity and monitoring completeness dominate model performance; ordinal constraints provide no robustness advantage under domain shift.

**Datasets Used**: NASA CMAPSS FD001, FD002, FD003, FD004

**Total Experiments**: 690+ experiments across:
- In-domain accuracy tests
- Cross-dataset transfer learning (4 transfers)
- Censoring stress tests (early/late life cycles)
- Multiclass Random Forest vs. Ordinal Ensemble comparison

**Primary Results**:
- In-domain: Multiclass RF 95.3% vs Ordinal 94.7%
- Friendly transfer: Multiclass RF 73% vs Ordinal 63%
- Hostile transfer: Both collapse to ~50% (domain shift dominates)
- Censoring: Early cycles (RUL > 50) provide critical context

---

## Reproducibility Information

All experimental results are fully reproducible:

**Data Location**: `/Users/kylejonespatricia/Desktop/predictive_maintenance/CMAPSS/`

**Results Location**: `/Users/kylejonespatricia/Desktop/predictive_maintenance/ordinal_experiments/`

**Key Files**:
- Experimental configs: `configs/*.yaml`
- Results data: `ordinal_experiments/*.parquet`
- Data manifest: `ordinal_experiments/ordinal_manifest.json`
- Transfer manifest: `ordinal_experiments/transfer_censor_manifest.json`
- Analysis: `ordinal_experiments/transfer_censor_analysis.md`

**Code**:
- Sweep runner: `scripts/run_ordinal_sweep.py`
- Model training: `code/model_training.py`, `code/ordinal_models.py`
- Evaluation: `code/evaluation.py`
- Feature engineering: `code/feature_engineering.py`

**Figures**:
- Figure 1: Transfer learning heatmap (`figure1_transfer_heatmap.pdf`)
- Figure 2: Censoring asymmetry curves (`figure2_censoring_curves.pdf`)
- Generation script: `generate_figures.py`

---

## Version History

### v1.0 - December 15, 2024 (SUBMITTED)
- Initial submission to IEEE conference via EDAS
- All technical requirements met
- Awaiting PDF eXpress certification for camera-ready version (if accepted)

---

## Next Steps

1. **Wait for reviewer feedback** (typically 4-8 weeks)
2. **If accepted**: Receive PDF eXpress credentials
3. **Camera-ready preparation**:
   - Upload `ordinal_health_states.pdf` to PDF eXpress
   - Download certified version
   - Submit certified PDF as final version
4. **Address any reviewer comments** in camera-ready version

---

## Notes

- This submission represents real experimental work with zero fabrication
- All results traced to source parquet files via `paper/DATA_MAPPING.md`
- Paper positioned as systems/deployment paper (domain shift + monitoring completeness)
- Strategic framing emphasizes operational implications over model comparison

---

**Record Created**: December 15, 2024  
**Last Updated**: December 15, 2024

