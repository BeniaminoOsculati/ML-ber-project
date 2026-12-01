# Irish Building Energy Ratings: Classification vs Clustering

Predicting and grouping the **Building Energy Rating (BER)** of Irish homes from SEAI certificate data. The project
covers the full workflow: data exploration, a supervised model that predicts the 15-band rating (A1 to G), two
unsupervised clustering algorithms (**K-Means** and **agglomerative Ward clustering**) that group homes without the
label, and a comparison of what each approach can and cannot do.

The best classifier treats the rating as what it really is, a band on an energy scale: it **regresses energy use and
applies the official SEAI band limits**. It gets the exact band right for **82% of unseen test homes**, and **499 of 500
are at most one band away**. Clustering finds three interpretable segments (new heat-pump homes, a modern middle group,
and old poorly insulated homes), which line up with efficiency without ever seeing the label.

📄 **Full report:** [report/report.pdf](report/report.pdf), 5 pages + references.

Author: Beniamino Osculati. Originally developed for the Principles of Machine Learning module (CT5228) at the
University of Galway.

---

## Key findings

**Classification** (model selected on the validation set, then evaluated once on the 501 test homes):

| Model | CV accuracy | Validation accuracy | Within one band | Avg. cost (bands) |
|---|---|---|---|---|
| Decision Tree | 0.754 | 0.754 | 0.967 | 0.30 |
| Random Forest | 0.764 | 0.769 | 0.979 | 0.26 |
| Gradient Boosting classifier | 0.765 | 0.769 | 0.980 | 0.26 |
| **Gradient Boosting regression + SEAI thresholds** | **0.835** | **0.822** | **0.988** | **0.20** |

Gaussian Naive Bayes (0.31), k-NN (0.37) and Logistic Regression (0.60) were also compared; see Table 2 of the report.

- **Test result:** accuracy **82.0%** (95% bootstrap interval 78.4–85.2%), macro-F1 0.826, **99.8% within one band**,
  average error 0.18 bands. In line with CV (83.5%) and validation (82.2%), so there is no sign of overfitting.
- **Regression + thresholds beats every direct classifier by 5–7 points**, because a near miss (D1 vs D2) is no longer
  treated like a far miss (D1 vs A1).
- **`CO2Rating` is almost a second label.** It is an output of the same SEAI calculation. Without it, the model still
  gets 59% of bands exactly and 94% within one band: the realistic case for homes without a certificate.

**Clustering** (K-Means, k = 3, on 11 physical descriptors; `EnergyRating`, `CO2Rating` and `MPCDERValue` excluded):

| Segment | Homes | Median year | Wall U-value | Main fuel | A-rated | E–G rated |
|---|---|---|---|---|---|---|
| **C0: new, heat pump** | 10% | 2018 | 0.26 | Electricity (83% heat pumps) | **83%** | 0% |
| C1: modern average | 61% | 2003 | 0.33 | Mains gas | 15% | 11% |
| **C2: old, poorly insulated** | 29% | 1955 | 1.59 | Heating oil | 0.1% | **76%** |

- k = 3 is supported by the silhouette (peak 0.318 for K-Means, 0.285 for Ward), the elbow and the Ward dendrogram.
  DBSCAN was tested and rejected: the homes form one dense continuum, and it put 82–98% of them in a single cluster.
- Applied unchanged to the test set, the segments keep the same shares and quality (silhouette 0.33).

**Classification vs clustering**, on three efficiency groups (A / B–C / D–G, test set):

| Approach | Accuracy |
|---|---|
| Clusters labelled with their majority group | 71% |
| Supervised model on the same 11 physical features | 91% |
| Full classifier | 98% |

Most of the gap comes from the missing label, not from the features. The C2 segment (about 30% of homes) is the
clearest target for retrofit grants, insulation and heat-pump upgrades.

---

## Approach

1. **Exploration.** 4,500 training and 501 test homes, 70 features. The classes are close to balanced (ratio 1.38).
   Missing values come in blocks of columns that are empty together (39% of rows lack the water-storage fields). Data
   issues: glazing above 100%, negative CO₂, and efficiencies above 100% that identify heat pumps.
2. **Pre-processing.**
   - Text values are stripped, glazing is capped, and duplicates are removed from the training split only.
   - Building-physics features are added: fabric heat loss Σ U·A, heat loss per m², a heat-pump flag and a region.
   - Median imputation with missing-indicator columns, one-hot encoding, and z-normalisation for the distance-based
     models. Everything sits inside scikit-learn `Pipeline`s, so it is fitted on training folds only.
3. **Protocol.** A stratified 80/20 train/validation split of BER_Train. Hyper-parameters are tuned by 5-fold stratified
   CV on the training part, the model is selected on validation, refitted on train+validation, and evaluated on
   BER_Test **exactly once**.
4. **Classification.** Seven models: Decision Tree, Gaussian Naive Bayes, k-NN, Logistic Regression, Random Forest,
   Gradient Boosting classifier, and the proposed Gradient Boosting regression with the official SEAI band limits.
   Metrics: accuracy, macro-F1, within-one-band accuracy and average misclassification cost. Ablations and permutation
   importance explain what drives the predictions.
5. **Clustering.** 11 physical descriptors, log-transformed and standardised. K-Means (20 restarts) and Ward for
   k = 2 to 10, plus a DBSCAN check. Internal metrics (silhouette, SSE, Dunn) and external ones (ARI against the BER
   labels), cluster profiles, and PCA plots.
6. **Optional sub-task and comparison.** The fitted clustering is applied unchanged to the test set (cross-tab and
   PCA). Clusters, a supervised model on the same features and the full classifier are compared on a common scale.

---

## Repository structure

```
.
├── README.md                 <- this file
├── ber_analysis.py           <- full pipeline: exploration, classification, clustering, comparison, figures
├── ber_analysis.ipynb        <- the same pipeline as a notebook, with all outputs and figures saved
├── requirements.txt          <- pinned Python dependencies
├── data/
│   ├── BER_Train.csv         <- training set (4,500 homes, 71 columns)
│   └── BER_Test.csv          <- test set (501 homes), used once for the final evaluation
├── results/
│   ├── results.json          <- every number used in the report (generated by the script)
│   └── *.csv                 <- model comparison, clustering metrics, cluster profiles, cross-tabs
├── figures/
│   ├── exploration.pdf       <- Fig. 1: class distribution, CO2 and year by band, missing-value blocks
│   ├── classification.pdf    <- Fig. 2: test confusion matrix, permutation importance
│   ├── clustering.pdf        <- Fig. 3: choice of k, Ward dendrogram, PCA by cluster and by BER band
│   └── clustering_test.pdf   <- Fig. 4: optional sub-task, test-set cross-tab and PCA
└── report/
    ├── report.tex            <- LaTeX source of the report
    └── report.pdf            <- compiled report (the submitted document)
```

### What the script does

`ber_analysis.py` (and the notebook) is organised in numbered sections that follow the report:

| Section | Content | Report section |
|---|---|---|
| 0 | Loading, cleaning and building-physics features | 2.1 |
| 1 | Data exploration: class distribution, missing-value blocks, data issues, medians by BER group, correlations | 1, Table 1, Fig. 1 |
| 2 | Classification: split, 5-fold CV tuning of 7 models, selection on validation, ablations, single test evaluation with bootstrap interval, permutation importance | 2, Table 2, Fig. 2 |
| 3 | Clustering: choice of k (elbow, silhouette, dendrogram), DBSCAN check, K-Means and Ward, metrics, cluster profiles | 3.1–3.4, Tables 3–4, Fig. 3 |
| 3.2 | Optional sub-task: fitted clustering applied to the test set | 3.5, Fig. 4 |
| 3.3 | Classification vs clustering on three efficiency groups | 4 |

---

## How to run

Requires Python 3.12 or later. The steps below install everything in a local virtual environment, so nothing is
installed globally.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Run the pipeline (about 7-13 minutes; most of it is the model tuning)
python ber_analysis.py

# 4. When finished
deactivate
```

The script reads the two CSV files from `data/`, prints the results, and writes `results/` and the four figures in
`figures/`. A fixed random seed (42) makes the results fully reproducible.

Alternatively, open `ber_analysis.ipynb` in Jupyter and run all cells. Its outputs are already saved, so it can also be
read without running it.

### Building the report

The report needs a LaTeX distribution, for example TeX Live, MacTeX, TinyTeX or MiKTeX. From the `report/` folder:

```bash
cd report
latexmk -pdf report.tex            # or: pdflatex report.tex (run it twice)
```

With a minimal distribution such as TinyTeX, install the required packages first:

```bash
tlmgr install microtype float booktabs enumitem caption titlesec courier rsfs
```

The report can also be compiled on [Overleaf](https://www.overleaf.com) by uploading `report.tex` and the `figures/`
folder.

---

## The assignment

<details open>
<summary><b>Assignment text (CT5228, Assignment 3)</b></summary>

#### Objective
The objective of this assignment is to use a real Irish Building Energy Rating (BER) dataset to practise data
exploration, supervised classification, unsupervised clustering, and good machine learning practices. You also have to
prepare a short video to better present and explain your work to your boss/line manager.

#### Dataset
You are given a BER training set BER_Train-1.csv (~4500–5000 homes, ~70 features) and a BER BER_Test-1.csv.
- Target variable for classification: EnergyRating (multi-class, ~15 categories).
- Features include e.g. county, dwelling type, year of construction, floor areas, U-values, fuel types.
- Following the best practice, you must create your own validation set from the training set. The test set is for
  final evaluation only.

#### Tasks and grading

**Data Exploration (6 marks)**
- Load the dataset and analyse class distribution, missing values and other key characteristics.
- Summarize your findings in a brief data exploration report, include at least one table and one simple plot (e.g. bar
  chart of BER classes or histogram of a key numeric feature).

**Classification Task (12 marks).** Goal: predict EnergyRating for the test set.
- *Preprocessing:* handle missing values and encode categorical features if needed. Apply scaling/normalisation to
  numerical features if needed. Clearly state which preprocessing steps you used.
- *Train / Validation / Test:* use the best practice of preparing the dataset for training and then evaluate the test
  set once at the end to report final performance.
- *Models:* use at least two classification algorithms (e.g. Random Forest, Gradient Boosting, SVM, k-NN, MLP, NN,
  etc.). Explain briefly why you chose them.
- *Evaluation:* report your evaluation on at least accuracy and any other performance metric that might be best for
  this scenario.
- *(Challenge, 2 extra marks)* Students whose reported test accuracy falls in the top 10% of the class will receive
  2 extra marks, as long as their total for this assignment is not already 40/40.

**Clustering Task (12 marks).** Goal: discover groups in data and see how they relate to BER labels.
- *Preparing the data:* remove EnergyRating from the input features before clustering. You may also remove other
  features that act as "labels" or are too close to the target (e.g. CO2Rating) if you think they leak information.
  Explain your choice briefly.
- *Algorithms:* use at least two clustering algorithms, for example K-Means, Agglomerative (hierarchical) clustering
  or DBSCAN, that you consider best for this situation. Explain how you chose the number of clusters (e.g. elbow
  method, silhouette score).
- *Evaluation (internal + external):* evaluate clusters using metrics like silhouette score or adjusted Rand index,
  and visualize the results. Compare clustering output with true labels and discuss alignment. Furthermore, plot it
  nicely using any off-the-shelf libraries to highlight the clusters.
- *(Optional sub-task)* After fitting your clustering model, apply it to the test set (without using EnergyRating
  during clustering). Then compare the clusters with the true BER labels on the test set using a simple cross-tab
  and/or a 2D scatter plot (e.g. PCA) where you colour points by BER label and/or cluster label to visually see how
  well the groups align. Briefly comment on what you observe.

**Comparative Analysis (10 marks).** Write a short section (1 page max) comparing classification vs. clustering:
- How well does the classifier predict EnergyRating vs clustering?
- Do cluster groups match meaningful BER patterns (e.g. high-efficiency vs low-efficiency homes, older vs newer
  buildings)?
- Key points to cover: strengths and weaknesses of classification; strengths and weaknesses of clustering; any
  practical insights about energy efficiency or computational efficiency you can infer from your models.
- Keep this section very concise and focused on insights, not on repeating method details.

**Video Presentation (10 marks).** Consider you are working in Electric Ireland, and you have to give some insights to
your manager who is travelling and will watch your videos during a flight. Record a 5-minute video (screen recording
with voice and camera) where you:
- Briefly introduce the dataset and problem.
- Show your main classification and clustering steps (preprocessing, models, key plots).
- Explain your main results and conclusions in simple words and the potential impact of your work on the company.

#### Submission notes
- Upload the video on the Assignment 3 Video Upload Link.
- Upload your code on the Assignment 3 Code Upload link.
- Maximum page limit of 6 (last page for any references).

</details>

### Where each requirement is addressed

| Requirement | Report | Code (`ber_analysis.py` / notebook) |
|---|---|---|
| Class distribution, missing values, key characteristics; table and plot | §1, Table 1, Fig. 1 | section 1 |
| Pre-processing (missing values, encoding, scaling) | §2.1 | sections 0, 2 (`make_onehot_pre`) |
| Own validation set, test set evaluated once | §2.2 | section 2 (`classify`) |
| At least two classifiers and why they were chosen | §2.3, Table 2 | section 2 |
| Accuracy and other suitable metrics | §2.4–2.5, Fig. 2 | section 2 (`metrics`) |
| Label-like features removed before clustering, with reasons | §3.1 | section 3 (`CLUSTER_FEATURES`) |
| At least two clustering algorithms; choice of k | §3.2, Fig. 3 | section 3 (`cluster`) |
| Internal and external evaluation; comparison with true labels; plots | §3.3–3.4, Tables 3–4, Fig. 3 | section 3 |
| Optional sub-task: clustering applied to the test set | §3.5, Fig. 4 | section 3.2 |
| Comparative analysis (1 page max) | §4 | section 3.3 |
| Video presentation | recorded separately (not in this repository) | — |

---

## Tech stack

Python · pandas · NumPy · scikit-learn (gradient boosting, random forest, k-NN, logistic regression, Naive Bayes,
K-Means, agglomerative clustering, DBSCAN, PCA, pipelines, cross-validation) · SciPy (dendrogram, distances) ·
Matplotlib · seaborn · Jupyter · LaTeX

---

## Limitations

- The model relies heavily on `CO2Rating`, an output of the BER assessment itself. It is best suited to checking
  certificates or completing partial assessments. Without it, accuracy drops to 59%.
- The classes were sampled to be balanced, so they do not reflect the real Irish housing stock. Accuracy on the real
  distribution would differ.
- The housing stock is a continuum rather than a set of natural groups, so the clusters separate homes only moderately
  (silhouette about 0.3). They are useful as segments, not as ratings.
- Only about 300 homes per band are available, while SEAI publishes over a million certificates.

---

## Data source

The datasets were provided as part of the course. They are samples of the public Building Energy Rating certificates
published by the Sustainable Energy Authority of Ireland (SEAI): <https://www.seai.ie/ber/>.

Main columns:
- Target: `EnergyRating` (15 ordered bands, A1 to G, defined on primary energy in kWh/m²/yr).
- Building: `CountyName`, `DwellingTypeDescr`, `Year_of_Construction`, floor areas, number of storeys, volume.
- Envelope: U-values and areas of walls, roof, floor, windows and doors; `GlazingPercent`.
- Heating and hot water: main and supplementary fuels, system efficiencies, controls, storage and losses.
- Ventilation: chimneys, flues, fans, draught stripping, permeability test.
- Assessment outputs: `CO2Rating` (kg CO₂/m²/yr) and `MPCDERValue` (maximum permitted CO₂ emission rate).
