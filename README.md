# Ensemble Methods with [¹⁸F]FDG-PET/CT Radiomics in Breast Cancer Response Prediction

Code for the paper **"Ensemble Methods with [¹⁸F]FDG-PET/CT Radiomics in Breast Cancer Response
Prediction"**, published at the *10th International Conference on Pattern Recognition and Machine
Intelligence* (PReMI 2023), Kolkata, India. Lecture Notes in Computer Science, vol. 14301, Springer,
pp. 369–379.

**Authors:** Moumita Dholey, Ritesh J. M. Santosham, Soumendranath Ray, Jayanta Das,
Sanjoy Chatterjee, Rosina Ahmed, Jayanta Mukherjee

**Paper:** [https://doi.org/10.1007/978-3-031-45170-6_38](https://doi.org/10.1007/978-3-031-45170-6_38)

---

## Overview

The study predicts pathological complete response (pCR vs npCR) to neoadjuvant chemotherapy in
breast cancer from pre-treatment [¹⁸F]FDG-PET/CT radiomic features of the public QIN-Breast dataset.
This repository contains the radiomics and feature-selection pipeline:

| Step | Script | Paper section |
|---|---|---|
| 1 | `Step1ResampleSeriesGen.py` | Resampling of PET, CT and tumour masks to a common grid |
| 2 | `Step2FeatureExtraction.py` | Radiomic feature extraction (PyRadiomics, 9 filtered image types) |
| 3 | `Step3ClassImbalance.py` | Class balancing with ADASYN |
| 4 | `Step4FeatureSelection.py` | Hybrid ensemble feature selection (Algorithm 1) |

The weighted ensemble classifier (Section 2.5 of the paper) is not included in this repository.

### Hybrid feature selection

For every subset size k = 1…100:

1. **Independent selection.** Each of these methods picks k features:
   - filter: Pearson correlation and chi-squared
   - wrapper: recursive feature elimination with logistic regression
   - embedded: logistic regression, random forest and LightGBM
2. **Ranking.** Features are ranked by how many methods selected them, and the top k form the subset.
3. **Evaluation.** The subset is scored by 10-fold cross-validation with Gaussian naive Bayes,
   random forest and an MLP, and their mean accuracy is recorded.

The smallest k with the highest accuracy gives the final subset: **8 PET features and 76 CT features**
in the paper.

## Repository structure

```
PETCT-Radiomics-Ensemble/
├── Step1ResampleSeriesGen.py
├── Step2FeatureExtraction.py
├── Step3ClassImbalance.py
├── Step4FeatureSelection.py
└── README.md
```

## Requirements

```bash
pip install SimpleITK numpy pandas matplotlib seaborn six scikit-learn lightgbm pyradiomics imbalanced-learn
```

`Step4FeatureSelection.py` also needs `feature_selector.py` from
[WillKoehrsen/feature-selector](https://github.com/WillKoehrsen/feature-selector). Download it into
this folder.

## Data

The images come from the **QIN-Breast** collection of [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/)
(pre-treatment PET/CT). The PET tumour masks were delineated with 40% SUVmax thresholding followed by
a 3D snake and checked by radiologists. They are not included in this repository.

Default folder layout (paths are set at the top of each script):

```
data/
├── QIN-BREAST/<patient>/<visit>/<...CTAC...>/   CT DICOM series
├── QIN-BREAST/<patient>/<visit>/<...PET...>/    PET series with a .nrrd volume
└── QIN-GT_PET/<patient>/<visit>/<...PET...>/    tumour mask (.nii.gz)
output/
├── image/          resampled PET and CT (Step 1)
├── mask/           resampled masks (Step 1)
└── result.csv      radiomic features (Step 2)
featdataset/        feature subsets and rankings for each k (Step 4)
```

## Running

Run the steps in order:

```bash
mkdir -p output/image output/mask featdataset
python Step1ResampleSeriesGen.py      # resample PET, CT and masks
python Step2FeatureExtraction.py      # extract radiomic features -> output/result.csv
python Step3ClassImbalance.py         # ADASYN class balancing
python Step4FeatureSelection.py       # hybrid feature selection for k = 1..100
```

Step 4 writes:
- `featdataset/sig_<k>.csv`: the dataset restricted to the selected features
- `featdataset/rank_<k>.csv`: the feature ranking
- `itracc.csv`: the cross-validated accuracy for each k

### Notes before running

The scripts are the research versions used for the paper; a few lines need attention. Each one is
marked with a `NOTE` or explanatory comment in the code.

- **Step 1:**
  - **Debug stop:** a `break` stops processing after the first patient.
  - **Saving:** the save calls are commented out. Enable the variant that matches the resampling
    you want. The paper resamples CT onto the PET grid; the active code resamples PET onto the CT grid.
- **Step 2:**
  - **Stray call:** `read_nrrd_file` contains a `sitk.WriteImage()` call without arguments, which must
    be removed.
  - **Modality:** set `image = pet_image` or `ct_image` for the modality to extract.
  - **Labels:** replace the placeholder class label (`'pcr'`) with each patient's pCR/npCR label.
  - **Cleaning:** remove non-numeric columns (PyRadiomics `diagnostics_*` and `filename`) before Step 3.
- **Step 3:**
  - **Version:** `fit_sample` requires imbalanced-learn < 0.8. In newer versions the method is
    called `fit_resample`.
  - **Saving:** un-comment the `to_csv` line to save the balanced dataset.
- **Step 4:**
  - **Input:** set `csvpath` to the balanced feature CSV.
  - **Output folder:** create the `featdataset` folder first.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{dholey2023ensemble,
  author    = {Dholey, Moumita and Santosham, Ritesh J. M. and Ray, Soumendranath and Das, Jayanta and
               Chatterjee, Sanjoy and Ahmed, Rosina and Mukherjee, Jayanta},
  editor    = {Maji, Pradipta and Huang, Tingwen and Pal, Nikhil R. and Chaudhury, Santanu and De, Rajat K.},
  title     = {Ensemble Methods with [$^{18}$F]FDG-PET/CT Radiomics in Breast Cancer Response Prediction},
  booktitle = {Pattern Recognition and Machine Intelligence (PReMI 2023)},
  series    = {Lecture Notes in Computer Science},
  volume    = {14301},
  pages     = {369--379},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  year      = {2023},
  doi       = {10.1007/978-3-031-45170-6_38}
}
```

## Acknowledgements

- **Data:** QIN-Breast collection, The Cancer Imaging Archive. X. Li, R. G. Abramson and
  L. R. Arlinghaus, "Data from QIN-Breast", TCIA, 2016.
- **Feature extraction:** [PyRadiomics](https://github.com/AIM-Harvard/pyradiomics).
  J. J. M. van Griethuysen et al., "Computational radiomics system to decode the radiographic
  phenotype", *Cancer Research* 77(21), e104–e107, 2017.
- **Resampling** (Step 1) uses [SimpleITK](https://simpleitk.org/) and is adapted from the
  [ITK discourse discussion](https://discourse.itk.org/t/resampling-pet-ct-and-binary-mask-images-to-resolution-1-1-1/2907)
  and [this SimpleITK gist](https://gist.github.com/zivy/79d7ee0490faee1156c1277a78e4a4c4).
- **Class balancing** uses ADASYN from [imbalanced-learn](https://imbalanced-learn.org/).
- **Feature selection** uses [scikit-learn](https://scikit-learn.org/), [LightGBM](https://github.com/microsoft/LightGBM)
  and [feature-selector](https://github.com/WillKoehrsen/feature-selector) by Will Koehrsen.
