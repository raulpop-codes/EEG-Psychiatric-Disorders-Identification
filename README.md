<p align="center">
  <img src="assets/banner.svg" alt="Identificarea tulburărilor psihice din EEG — EEG de repaus și date demografice, cu fiecare factor de confuzie controlat" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0E2A1F?style=for-the-badge&logo=python&logoColor=3FB27F">
  <img src="https://img.shields.io/badge/Jupyter-0E2A1F?style=for-the-badge&logo=jupyter&logoColor=3FB27F">
  <img src="https://img.shields.io/badge/scikit--learn-0E2A1F?style=for-the-badge&logo=scikitlearn&logoColor=3FB27F">
  <img src="https://img.shields.io/badge/PyTorch-0E2A1F?style=for-the-badge&logo=pytorch&logoColor=3FB27F">
  <img src="https://img.shields.io/badge/MNE--Python-0E2A1F?style=for-the-badge">
</p>

Can resting-state EEG and basic demographics (age, sex, education, IQ) tell whether someone has a psychiatric disorder, and which one? Built on the BRMH dataset (Park et al., 2021) — 945 patients, 19-electrode resting EEG reduced to band power and inter-electrode coherence, 7 classes (6 disorder families + healthy control). The project is less about the headline number and more about what survives once the usual ways this kind of result gets inflated are controlled for.

---

**Contents** · [Why this exists](#why-this-exists) · [Results](#results) · [What the project got right about itself](#what-the-project-got-right-about-itself) · [Limitations](#limitations) · [Notebooks](#notebooks) · [Tech stack](#tech-stack) · [Repository layout](#repository-layout) · [Getting started](#getting-started)

---

## Why this exists

Built for the *Sisteme bazate pe cunoștințe* (Knowledge-Based Systems) course. The starting question — can a machine-learning model flag a psychiatric disorder from EEG alone — is easy to get a flattering answer to, by accident: unmatched control groups, demographic shortcuts disguised as EEG signal, single-split evaluation, and leaderboard-style model selection all push numbers up without adding anything real. Most of the 10 notebooks exist to close one of those loopholes and check what is left afterward.

## Results

**One-paragraph summary.** Elastic Net on the full feature set reaches **ROC-AUC 0.931** (binary: disorder vs. healthy) on a held-out test set, correctly flagging 91% of patients and 74% of healthy controls. Demographics alone get surprisingly far (AUC 0.855) — but that collapses to 0.420 once the comparison is restricted to a cohort matched on IQ, age and education, while the EEG-only model holds at 0.793 on the same matched cohort. The signal sits in **inter-region coherence** (AUC 0.784), not local band power (0.512). Telling disorders apart from each other is much weaker: 0.332 balanced accuracy on 7 classes (chance: 0.143), and the model loses ground on patients recorded in a later period (AUC 0.785 vs. 0.931).

| Question | Answer |
|---|---|
| Can the system tell a disorder is present? | **Yes.** ROC-AUC 0.931 on the test set. |
| Does the signal come from the brain or the questionnaire? | **Both — but demographics are misleading.** Age + education + IQ + sex alone score 0.855 on the raw split; on an IQ/age/education-matched cohort that falls to 0.420, while EEG holds at 0.793. |
| Where in the EEG is the signal? | **Coherence between regions** (0.784), not power at individual electrodes (0.512). |
| Can it name the specific disorder? | **Only partly:** 0.332 balanced accuracy on 7 classes (chance 0.143). |
| Why not better? | Some disorders look alike in EEG — *Anxiety* vs. *Mood* reaches only 0.495. A "disorder vs. healthy" detector also fires on 66% of patients with a *different* disorder. |
| Does it hold up on a later batch of patients? | **Weaker:** AUC 0.785 on 2018–2019 patients, trained only on earlier years. |
| Does it reproduce the source paper? | **Only with their optimism.** Their reported AUC (0.897 average) comes from picking the best of 21 feature combinations on the same data. Done with a proper nested split, the same protocol gives 0.857 — about what a single fixed configuration already gives (0.864). |
| Does it transfer to other hospitals? | **No.** On external patients (schizophrenia — Warsaw, depression — Malaysia), the best detector reaches AUC 0.607 [0.38–0.82], and adding external patients to training doesn't help. |

### What each data source contributes (ablation)

| Block | Binary, raw split | Binary, matched cohort | 7 classes |
|---|---|---|---|
| Demographics only | 0.855 | 0.420 | 0.281 |
| Absolute power (AB) | 0.657 | 0.512 | 0.173 |
| Coherence (COH) | 0.778 | 0.784 | 0.215 |
| AB + COH | 0.787 | 0.793 | 0.227 |
| Demographics + AB + COH | 0.807 | 0.791 | 0.230 |

The healthy control group has ~16 more IQ points, is ~5 years younger and has ~1.6 more years of education than the patient group in the raw data — which is exactly why the demographics-only model looks so strong until that's matched out.

## What the project got right about itself

Points worth keeping from the methodology, because each one changed a number that would otherwise have been reported wrong:

1. **Accuracy is the wrong metric on imbalanced data.** A `DummyClassifier` that learns nothing gets 0.899 accuracy (binary) and 0.280 (7-class) just from class frequencies.
2. **A baseline without the predictor being studied is mandatory.** Without the demographics-only model, the project would have reported 0.855 as an "EEG biomarker."
3. **Confound control belongs in the design, not the discussion.** Splitting by recording year drops the score from 0.285 to 0.232; a stricter control that also preserves year composition gives 0.301 ± 0.024 — confirming the drop comes from batch effects, not just small-sample noise.
4. **No conclusion from a single split.** Coherence's feature importance was 0.124 on one split and ~0 on three others; the same Random Forest scores between 0.252 and 0.292 depending on which split it gets.
5. **A stopping rule doesn't raise the score, it makes it reproducible** — run-to-run variance dropped from ±0.016 to ±0.009.
6. **The best of many models lies about its own performance.** Picking the best of 21 feature-set combinations on the same data used to score it is optimistic by 0.042 AUC on average (up to 0.114), measured against nested cross-validation.
7. **A convincing brain map isn't a measurement.** Rebuilt on a different set of patients with the same disorder, the project's feature-importance brain maps correlate with themselves at only ~0.3.
8. **A model has to be tested on the question the user actually asks.** "Disorder vs. healthy" detectors built per-disorder, as in the source paper, fire on 66% of patients with a different disorder — they don't identify the disorder, only "not healthy."
9. **A good AUC from one hospital is not a general detector.** On patients from other hospitals, the best transferable detector reaches AUC 0.607 [0.38–0.82].

Four confounders in particular would have inflated the headline number if left unchecked: **IQ**, **sex ratio**, an **unmatched control group**, and **recording batch** (no healthy controls at all in 2011, 2012 or 2019).

## Limitations

- Test sets are small (189 patients random split, 193 in the 2018–2019 temporal split), with confidence intervals around ±0.08.
- The temporal test isn't fully held-out: some of its patients were touched during tuning, even though the final configuration was frozen before evaluation.
- The IQ/age/education-matched cohort has only 148 people, and is itself a subgroup (younger, more educated, higher IQ) rather than a general clinical population.
- Medication, comorbidities and severity are unknown — a limitation the dataset's own authors acknowledge.
- BRMH features were extracted by the dataset's authors; for the two external hospitals they were recomputed here from the published recipe (`extrage.py`), but electrode reference conventions differ across sites.

## Notebooks

| Notebook | Question | Needs |
|---|---|---|
| `01_Date` | What's in the data, and what's wrong with it? | — |
| `02_Design` | How do we split the data so it doesn't lie to us? | 01 |
| `03_Modele_clasice` | What does each data source add? Which model, tuned how? | — |
| `04_Retele_neuronale` | Do neural networks help? (needs `torch`) | 03 |
| `05_Sabloane_si_importanta` | Per-disorder patterns; which features matter | 03 |
| `06_Evaluare_finala` | Held-out test evaluation; the specific diagnosis | 03 |
| `07_Boala_contra_sanatos` | Each disorder vs. healthy; reproducing the paper; brain maps; why disorders don't separate | 03, 06 |
| `08_Test_temporal` | How much does the model lose on a later recording batch? | 02, 06 |
| `09_Model_si_pacienti_noi` | The saved model and a `prezice(csv)` scoring function | 06, 08 |
| `10_Date_externe` | Does the model work in other hospitals? | — |
| `00_Rezumat` | Everything above, assembled — **start here** | all |

Interpretive text in the notebooks is generated from the computed variables (`scrie(f"...")`), not typed by hand — `verifica_text.py` checks for stray hand-written numbers in the markdown cells.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python, Jupyter notebooks |
| Data / numerics | pandas, NumPy, SciPy |
| Classical models | scikit-learn (Elastic Net, Random Forest, pipelines, cross-validation) |
| Deep learning comparison | PyTorch (MLP, CNN, GNN, autoencoder) |
| Raw EEG → features | MNE-Python (EDF reading, filtering, resampling) |
| Visualization | Matplotlib, Seaborn |
| Model persistence | joblib |

## Repository layout

```
eeg-psychiatric-disorders/
├── 00_Rezumat.ipynb              # start here — synthesis, final figure and tables
├── 01_Date.ipynb … 10_Date_externe.ipynb   # one notebook per stage (see Notebooks above)
├── comun.py                      # shared code: data loading, fixed splits, pipelines, result cache
├── extrage.py                    # raw EDF → BRMH feature columns, following the paper's recipe
├── verifica_text.py              # author-side check: no hand-typed numbers in the markdown cells
├── model_eeg_tulburari.joblib    # final saved model (binary + 7-class), built by notebook 09
├── pacienti_noi_demo.csv         # tiny demo file for notebook 09's prezice() walkthrough
├── rezultate/                    # cached results (json/pickle); lets a notebook reuse another's output
├── date_externe/                 # external-hospital data, pre-converted to BRMH format
└── assets/                       # banner
```

`EEG.machinelearing_data_BRMH.csv` (the ~10 MB Kaggle/BRMH dataset) isn't committed — download it separately and place it in the repository root before running the notebooks.

## Getting started

### Prerequisites

```
pip install -r requirements.txt
```

`mne` is only needed to rebuild features from raw EDF files (`extrage.py`, used by notebook 10); `torch` is only needed for notebook 04.

### Run

Run the notebooks in order, 01 through 10, then 00 for the assembled summary. Long computations save their results to `rezultate/` as they go, so an interrupted run resumes where it left off, and a notebook that only needs another's output (like `00_Rezumat`) doesn't re-run anything.

## Credits

Main dataset: BRMH, Park et al. (2021). Analysis, code and write-up are by Raul Pop, for the *Sisteme bazate pe cunoștințe* course.

External data in `date_externe/` is **modified** from the original recordings: the raw EEG was converted into band-power and coherence features with `extrage.py`.

- Schizophrenia: Olejarczyk & Jernajczyk (2017), RepOD, CC0.
- Major depression: W. Mumtaz, A. S. Malik, M. A. Mohd Yasin, S. S. Azhar Ali, L. Xia, [*EEG-based Diagnosis and Treatment Outcome Prediction for Major Depressive Disorder*](https://figshare.com/articles/EEG-based_Diagnosis_and_Treatment_Outcome_Prediction_for_Major_Depressive_Disorder/3385168), Figshare, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Status

A university course project, methodologically-focused rather than accuracy-focused. Feedback and suggestions are welcome.

---

<p align="center">
  <a href="https://github.com/raulpop-codes"><img src="https://img.shields.io/badge/More%20of%20my%20work-0E2A1F?style=for-the-badge&logo=github&logoColor=3FB27F"></a>
</p>
