## Research and Experimental Findings

### Overview

The project began by training a PyTorch multilayer perceptron to classify network connections. Later experiments tested how it generalizes within NSL-KDD. The target is one of five families: denial of service (DoS), Probe, remote to local (R2L), user to root (U2R), or normal. A correct five-class prediction names the true family. Binary intrusion detection asks whether the connection is an attack.

Git records exploratory data analysis in `5cba8b0`, the Initial notebook in `047d152`, and the introduction of BatchNorm, dropout, L2 weight decay, and early stopping in `55f32c2`. The published Initial notebook runs the fixed-length preset. The Enhanced notebook defaults to Lower-LR and retains the original Enhanced configuration as an option. The original outputs, subsequent validation studies, and approved benchmark document distinct protocols. [Repository guide](README.md)

### Experimental Methodology

#### Data and partitions

NSL-KDD contains 125,973 rows in KDDTrain+ and 22,544 in KDDTest+. Each connection has 38 numeric inputs and three categorical inputs (`protocol_type`, `service`, and `flag`). The raw label identifies an attack subtype or normal traffic. The label and difficulty fields are excluded from the inputs. The family mapping uses the index order DoS, Probe, R2L, U2R, and normal.

The corrected default split uses scikit-learn `train_test_split` with `test_size=0.2` and `random_state=42`, stratified by family. Standardization fits the numeric means and scales on the fitting partition. The fit-only `OneHotEncoder(sparse_output=False, handle_unknown='ignore')` supplies 3 protocol, 70 service, and 11 flag indicators. Unknown categories yield zeros in their group. The model receives the 38 scaled numeric values followed by the 84 indicators as float32. The label encoder also fits on the fitting partition. Resampling follows all preprocessing fits and applies only to fitting rows.

| Class | KDDTrain+ rows | Training rows | Training rows with existing repetition | Validation rows |
|---|---:|---:|---:|---:|
| DoS | 45,927 | 36,741 | 36,741 | 9,186 |
| Probe | 11,656 | 9,325 | 9,325 | 2,331 |
| R2L | 995 | 796 | 796 | 199 |
| U2R | 52 | 42 | 882 | 10 |
| normal | 67,343 | 53,874 | 53,874 | 13,469 |
| **Total** | **125,973** | **100,778** | **101,618** | **25,195** |

| Protocol | Fitting and evaluation |
| --- | --- |
| Historical test | Full KDDTrain+ fit and KDDTest+ evaluation. The Enhanced loop used test loss for checkpoint selection. |
| Corrected random validation | A seed-42 80:20 split within KDDTrain+. Enhanced and Lower-LR both select and report on its validation partition. |
| Nested random | Retain the same 25,195 outer rows and split the original 80% again by family with seed 42. Fit on 80,622 rows and select on 20,156 inner rows. |
| Subtype holdouts | Entire attack subtypes are withheld from fit and inner validation. The outer set includes withheld subtypes and seen controls from KDDTrain+. |
| Approved official evaluation | Freeze all decisions using KDDTrain+ before scoring a previously exposed KDDTest+ partition. |

The fit and validation row indices are disjoint. Six validation rows share all 41 raw feature values with a fit row carrying a different raw label. Row separation alone does not remove this overlap.

Accuracy counts correct rows. Precision and recall for a class are TP/(TP + FP) and TP/(TP + FN). F1 is their harmonic mean. Macro F1 gives each family equal weight, while weighted F1 uses family support. Pooled unseen recall counts all correct rows over unseen support. Macro subtype recall averages the individual raw subtype recalls. For binary detection, positive means any attack, normal false-positive rate is FP/(FP + TN), and AUPRC is average precision.

#### Reproduction record

The recorded CPU runtime used Windows AMD64, Python 3.12.16, PyTorch 2.11.0+cpu (build commit `70d99e998b4955e0049d13a98d77ae1b14db1f45`), NumPy 2.0.2, pandas 2.2.2, scikit-learn 1.6.1, joblib 1.6.0, XGBoost 3.1.3, imbalanced-learn 0.14.0, SciPy 1.18.1, and threadpoolctl 3.8.0. Python, NumPy, and PyTorch use seed 42. The trainer reseeds PyTorch before initialization. The corrected CLI uses deterministic operations with two CPU threads. Exact tensor parity refers to the recorded runtime.

```text
KDDTrain+.txt  1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95
KDDTest+.txt   fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84
```

Run the published training command from the repository root. It uses only the four Python modules and the dependencies in `requirements.txt`. Use a new output directory for each preset (`initial`, `enhanced`, `lower-lr`).

```powershell
python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python train.py KDDTrain+.txt --model lower-lr --artifact-dir runs/lower-lr
```

#### Local research archive

The commands for the individual studies below refer to their original module names in the local research checkout. The benchmark approval records, runners, extra checkpoints, and regression tests are preserved locally. Those files are absent from the published tree. The original research workspace is preserved at `research_archive/pre-cleanup/` with a SHA-256 inventory. From that directory, the development-only checks use the additional research requirements, the canonical local training file, and the frozen manifest.

```powershell
python -m pip install -r requirements-baselines.txt -r requirements-oversampling.txt
$env:KDDTRAIN_PLUS = (Resolve-Path KDDTrain+.txt).Path
python -m unittest discover -s tests -v
python evaluate_final.py verify --train-file KDDTrain+.txt --manifest docs/final_benchmark_manifest.json
```

### Baselines

The original notebook used a majority-class predictor to check the evaluation pipeline and Logistic Regression to compare against a linear decision rule. Both used the original full fitting partition. Their archived test accuracies were 43.0758% for the all-normal predictor and 76.1444% for `LogisticRegression(max_iter=1000)` with the then-current defaults and preprocessed inputs. The Initial notebook's first unrepeated MLP scored 76.1222% with test cross-entropy 3.1279. The linear and neural classifiers had similar headline accuracy. The minority-class reports motivated the next experiments.

### Initial MLP

The Initial network maps 122 inputs through ReLU layers of width 128 and 64 to five logits. It minimizes unweighted cross-entropy with Adam at 0.001, zero weight decay, betas (0.9, 0.999), epsilon 1e-8, and shuffled batches of 64. The corrected Initial preset includes U2R repetition and evaluates the weights at epoch 10. It has no validation-based checkpoint selection. The original unrepeated Colab run's mean training loss fell from 0.0636 to 0.0105 over ten epochs, with a much higher test loss. The gap describes that historical setup, where distribution shift and fitting differences also matter.

### Handling Class Imbalance

KDDTrain+ contains 995 R2L and 52 U2R rows. The original experiments changed the loss weights or the number of training rows presented to the optimizer. The weighted runs kept the unrepeated loader and used balanced weights w_c = N/(5 n_c) or their square roots, where n_c is the training count for class c. Repetition totals include the originals.

| Historical Initial variant | Accuracy | Macro F1 | R2L recall | U2R precision | U2R recall | U2R F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted, unrepeated | 0.76 | 0.55 | 0.07 | 0.91 | 0.15 | 0.26 |
| Balanced inverse frequency | 0.76 | 0.55 | 0.17 | 0.07 | 0.43 | 0.12 |
| Square-root balanced | 0.76 | 0.54 | 0.11 | 0.08 | 0.34 | 0.13 |
| U2R repetition only | 0.76 | 0.59 | 0.09 | 0.64 | 0.31 | 0.42 |
| U2R and R2L repetition | 0.73 | 0.52 | 0.11 | 0.11 | 0.37 | 0.17 |

Balanced weighting gave U2R weight 484.5115. The square-root transform lowered it to 22.0116, and U2R precision stayed low. U2R-only repetition raised 52 training rows to 1,092 and gave the best historical macro F1. The joint trial also raised 995 R2L rows to 4,975. It gained two points of R2L recall and reduced Probe recall from 0.69 to 0.57. The retained recipe repeats each fitting U2R row 20 additional times. On the corrected split, this changes 42 U2R rows to 882 training examples without adding distinct profiles.

### Enhanced MLP

Enhanced keeps the 122 → 128 → 64 → 5 widths, inserts BatchNorm before each hidden ReLU, and applies dropout at probability 0.30 after each hidden activation. It uses the Initial optimizer and batch settings with weight decay 0.0001. Training can run 30 epochs. A strict loss improvement resets patience, and three consecutive epochs without improvement stop the run. The original implementation monitored test loss. The corrected implementation monitors unweighted validation cross-entropy and restores an independent snapshot.

The current notebooks re-executed the frozen split, matched the saved tensors and all 25,195 validation predictions, and produced the metrics below. Lower-LR keeps the Enhanced architecture and changes Adam's fixed learning rate to 0.0005.

| Corrected preset | Evaluated / run epochs | Validation loss | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 10 / 10 | 0.015139513 | 99.5634% | 0.8575 | 0.9959 |
| Enhanced | 11 / 14 | 0.017166751 | 99.4642% | 0.8675 | 0.9948 |
| Lower-LR | 13 / 16 | 0.013990358 | 99.5674% | 0.8932 | 0.9957 |

| Class | Validation support | Initial precision / recall / F1 | Enhanced precision / recall / F1 |
|---|---:|---|---|
| DoS | 9,186 | .9989 / .9998 / .9993 | .9977 / .9999 / .9988 |
| Probe | 2,331 | .9897 / .9914 / .9906 | .9957 / .9841 / .9899 |
| R2L | 199 | .8657 / .9397 / .9012 | .8756 / .8844 / .8800 |
| U2R | 10 | .2667 / .8000 / .4000 | .3214 / .9000 / .4737 |
| normal | 13,469 | .9981 / .9945 / .9963 | .9955 / .9946 / .9951 |

Enhanced had lower accuracy and higher macro F1 on this split. It detected 9/10 U2R rows with 19 false positives. Initial detected 8/10 with 22 false positives. One row changes U2R recall by ten percentage points.

### Rejected Techniques

The historical Enhanced notebook tested `ReduceLROnPlateau` with factor 0.5 and patience 1 against test loss. It logged learning rate 0.0005 in epoch 4. Both runs had their lowest measured test loss at epoch 1 (1.3657). The baseline and scheduled epoch-4 losses were 1.5903 and 1.6695 respectively. The scheduler changed the later trajectory without improving the best monitored loss.

The L1 run kept Adam weight decay and added 1e-5 times the sum of absolute parameter values to training loss. Its best measured test loss was 1.3146. The archived final report had accuracy 0.77 and macro F1 0.55, compared with 0.78 and 0.63 for Enhanced. U2R precision fell from 0.72 to 0.08 even as recall rose from 0.43 to 0.46. Both trials inherited test selection and checkpoint aliasing. The study retained neither technique. The historical weighting and joint repetition variants were also discarded.

### Checkpoint Correctness and Data Leakage

PyTorch's `state_dict()` returns a mapping whose tensor values reference live model storage. Holding that mapping or making a shallow copy leaves the tensors subject to later updates. In the archived Colab trace, test losses for epochs 1 to 4 were 1.3657, 1.4200, 1.7564, and 1.5903. The loop recorded epoch 1 as the best and stopped at epoch 4. By then the stored tensors had changed, so the rounded 78% classification report came from the later weights. In the historical Windows comparison, restoring epoch 1 in place of epoch 4 changed accuracy from 76.23% to 77.64%.

The corrected trainer copies the entire state, including BatchNorm buffers, when validation loss improves.

```python
if val_loss < best_loss:
    best_loss, best_epoch = val_loss, epoch
    best_state = copy.deepcopy(model.state_dict())
elif epoch - best_epoch >= patience:
    break

# After the training loop
model.load_state_dict(best_state)
```

The full-data Windows replay with the copied checkpoint still chose epoch 1 by test loss. Its Enhanced result remains test-selected. Initial used fixed epoch-10 weights, but earlier model comparisons also used the test partition. In the corrected protocol, all fitting and selection takes place on KDDTrain+ before a separate approved evaluation.

| Model | Evaluated epoch | Accuracy | Test cross-entropy |
|---|---:|---:|---:|
| Initial | 10 | 76.12% | 3.1877 |
| Enhanced | 1 | 77.64% | 1.3432 |

The archived Colab environment reported Python 3.12.13 and PyTorch 2.11.0+cpu. Windows used Python 3.12.16 and the same displayed PyTorch version. Both archives list NumPy 2.0.2, pandas 2.2.2, and scikit-learn 1.6.1. The Colab record lacks the PyTorch build commit, and the inspected files do not contain a full comparable Windows per-epoch trace. The source of the numerical differences between historical environments remains unresolved.

### Classical ML Comparison

Random Forest and XGBoost used the same 122 features and 101,618 fitting rows, including U2R repetition, on the corrected random split. Random Forest used 100 bootstrap trees, unrestricted depth, Gini splits, and square-root feature selection. XGBoost used 100 CPU histogram rounds, depth 6, learning rate 0.3, multiclass soft probabilities, and multiclass log loss. Both used seed 42 and two workers. Fit times are sequential wall seconds from one Windows run and exclude preprocessing and scoring. The reference MLP runs matched the saved tensors.

| Model | Validation accuracy | Macro F1 | Training time (s) |
|---|---:|---:|---:|
| Initial MLP | 99.5634% | 0.8575 | 27.77 |
| Enhanced MLP | 99.4642% | 0.8675 | 38.50 |
| Threshold-adjusted enhanced MLP | 99.4920% | 0.8928 | 38.50 (shared) |
| Random Forest | 99.8928% | 0.9579 | 8.21 |
| XGBoost | 99.9047% | 0.9635 | 7.17 |

XGBoost correctly classified 196/199 R2L and 10/10 U2R validation rows, with two and four corresponding false positives. Random Forest classified 192/199 and 9/10, with three false positives for each. Both models improved both minority F1 scores over the three MLP rules. The holdout and official results qualified that ranking.

The approved suite also included multinomial Logistic Regression with L2 penalty, LBFGS, C = 1, tolerance 0.0001, an intercept, no class weighting, and a 2,000-iteration limit on the same repeated fit data. It converged in 259 iterations and emitted a SciPy warning about the unused `iprint` option. Reproduce the random-split comparison with `python -m experiments.tree_baselines KDDTrain+.txt`.

### Decision Threshold Tuning

The decision study reused the frozen Enhanced epoch-11 checkpoint. It added constants to the R2L and U2R logits and used argmax over all five classes. Ties favor the lower encoded index. The sweep covered [-6, 6] in increments of 0.25 and refined [-0.50, 0.50] in increments of 0.01, yielding 12,577 unique pairs. All 25,195 validation rows were used. The guardrails allowed at most 0.10 percentage points of accuracy loss and 0.50 points of loss in any precision, recall, or F1 for DoS, Probe, or normal. Of 10,310 compliant pairs, 85 also preserved recall and F1 for both minority classes. Rank by macro F1, then accuracy, smaller total absolute offset, and ascending offset order.

| Configuration | R2L / U2R offsets | Correct / 25,195 | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| Default argmax | 0 / 0 | 25,060 | 99.4642% | 0.8675 |
| Recommended | 0 / -0.30 | 25,067 | 99.4920% | 0.8928 |
| R2L recall first | +0.48 / +0.09 | 25,048 | 99.4166% | 0.8611 |
| U2R full recall | -0.04 / +0.04 | 25,063 | 99.4761% | 0.8761 |
| Coarse U2R reduction | 0 / -0.25 | 25,066 | 99.4880% | 0.8889 |
| Larger U2R reduction | 0 / -1.00 | 25,071 | 99.5078% | 0.8997 |
| Larger R2L increase | +1.00 / 0 | 25,027 | 99.3332% | 0.8469 |

The retained pair, R2L = 0 and U2R = -0.30, kept all nine U2R true positives and reduced U2R false positives from 19 to 11. U2R F1 rose from 0.4737 to 0.6000. The R2L recall-priority pair increased true positives from 176 to 185 and false positives from 25 to 46. The full-U2R-recall pair caught all ten with 19 false positives and lost one R2L detection. A U2R offset of -1.00 scored higher macro F1 and lost two U2R detections. The same partition informed the checkpoint and the offset. This study supplied a fixed candidate to the holdout and official evaluations.

### Class Weighting Revisited

The corrected study changed the training cross-entropy after U2R repetition. It kept unweighted validation loss and the Enhanced checkpoint rule. Relative to normal, weights were `(normal_count / class_count) ** 0.25`, the square root of the same ratio, or targeted weights of 2.0 for R2L, 1.5 for U2R, and 1.0 elsewhere. After repetition, the U2R square-root weight relative to normal was 7.8155, compared with roughly 36 times normal in the historical square-root trial. Run `python -m experiments.class_weighting KDDTrain+.txt` with the saved Enhanced control.

| Configuration | Epochs run | Evaluated epoch | Validation loss | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Frozen unweighted | 14 | 11 | .017167 | 99.4642% | .8675 |
| Quarter-power | 12 | 9 | .019301 | 99.2459% | .8082 |
| Square-root | 12 | 9 | .025707 | 98.9561% | .7880 |
| Targeted | 9 | 6 | .018640 | 99.3094% | .8286 |

Validation minority counts are true positives / false positives.

| Configuration | R2L | U2R |
| --- | --- | --- |
| Frozen unweighted | 176 / 25 | 9 / 19 |
| Quarter-power | 170 / 48 | 9 / 55 |
| Square-root | 177 / 102 | 10 / 70 |
| Targeted | 176 / 60 | 10 / 37 |

The best weighted macro F1 was 0.8286, compared with 0.8675 for the unweighted model. The square-root trial caught one extra row from each minority family and reduced Probe precision by 1.14 percentage points. Targeted weighting preserved R2L true positives and caught the remaining U2R row. Extra false positives lowered F1 for both minority classes. All three trials exceeded the 0.10-point accuracy guardrail, so the unweighted configuration remained the reference.

### Oversampling

The matched trials started with the original 100,778 fit rows. The lower target was 1,194 R2L and 420 U2R rows (1.5 and 10 times the original counts). The higher target was 1,592 and 882 (2 and 21 times), for 101,554 and 102,414 total training rows. The control retained 796 R2L and 882 U2R rows. Seed 42, the Enhanced architecture, unweighted cross-entropy, and validation-only checkpoint selection applied throughout.

Repetition copies whole rows and draws any remainder without replacement. Constrained SMOTE interpolates numeric fields using up to five neighbors in the same family and observed categorical profile. A profile combines the three categorical fields with `land`, `logged_in`, `root_shell`, `su_attempted`, `is_host_login`, and `is_guest_login`. Singletons cannot act as interpolation parents. Joint-profile SMOTENC treats the whole profile as one categorical feature, uses five neighbors, then restores the encoded columns. It preserves observed category combinations. The plausibility of interpolated numeric relationships was not checked. Run `python -m experiments.minority_oversampling KDDTrain+.txt`, optionally selecting one `--method` (repetition, smote, smotenc) and one `--ratio` (lower, higher).

| Experiment | Epochs run | Evaluated epoch | Validation loss | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Frozen enhanced | 14 | 11 | .017167 | 99.4642% | .8675 |
| Repetition, lower | 9 | 6 | .017376 | 99.3451% | .8937 |
| Repetition, higher | 21 | 18 | .012718 | 99.5634% | .8637 |
| Constrained SMOTE, lower | 20 | 17 | .013079 | 99.5952% | .9324 |
| Constrained SMOTE, higher | 17 | 14 | .014236 | 99.5713% | .8996 |
| Joint-profile SMOTENC, lower | 18 | 15 | .015610 | 99.4681% | .8412 |
| Joint-profile SMOTENC, higher | 12 | 9 | .015290 | 99.4681% | .8424 |

Validation minority counts are true positives / false positives.

| Configuration | R2L | U2R |
| --- | --- | --- |
| Frozen enhanced | 176 / 25 | 9 / 19 |
| Repetition, lower | 177 / 55 | 8 / 6 |
| Repetition, higher | 177 / 12 | 9 / 24 |
| Constrained SMOTE, lower | 166 / 7 | 9 / 4 |
| Constrained SMOTE, higher | 181 / 27 | 9 / 10 |
| Joint-profile SMOTENC, lower | 175 / 26 | 9 / 33 |
| Joint-profile SMOTENC, higher | 178 / 42 | 9 / 29 |

Lower constrained SMOTE had the highest random-split macro F1 and four U2R false positives, but lost ten R2L detections relative to the control. Higher constrained SMOTE gained five R2L detections and reduced U2R false positives from 19 to 10 at unchanged U2R recall. Higher repetition had the best R2L F1 (0.9124) and added five U2R false positives. Both SMOTENC trials reduced macro F1 and both minority F1 scores. The constrained SMOTE settings advanced to the subtype study and were left out of the official suite after transfer proved uneven.

### Attack-Subtype Holdout Validation

Random splitting leaves common subtypes on both sides of the split. The holdout study asks how the same models handle four withheld subtypes at once. Rank subtypes by their KDDTrain+ counts within each attack family and break ties alphabetically. Fold 1 holds out the largest subtype in each family, fold 2 the second largest, and fold 3 the third largest. Normal contributes seen controls.

| Fold | DoS | Probe | R2L | U2R |
|---:|---|---|---|---|
| 1 | `neptune` (41,214) | `satan` (3,633) | `warezclient` (890) | `buffer_overflow` (30) |
| 2 | `smurf` (2,646) | `ipsweep` (3,599) | `guess_passwd` (53) | `rootkit` (10) |
| 3 | `back` (956) | `portsweep` (2,931) | `warezmaster` (20) | `loadmodule` (9) |

Process the retained subtypes alphabetically. Permute source indices within each subtype with a NumPy generator seeded at 42. Send floor(n/5) rows to the outer set and floor(remaining/5) to inner validation, then fit on the remainder in original source order. The fit/inner/outer sizes were 51,345/12,828/61,800, 76,599/19,141/30,233, and 78,131/19,523/28,319. Outer unseen supports were 45,767, 6,308, and 3,916. Fit preprocessing on the original fit rows and pad the resulting feature array with trailing zeros to width 122 if necessary. Only fitting rows are repeated or interpolated. Inner validation selects the MLP checkpoint. The higher SMOTE run in fold 3 rebalances the last two batches to 63 and 2 to avoid a singleton BatchNorm batch.

Each cell below gives outer accuracy / macro F1. The random-split results are the corrected development comparison.

| Model | Random split | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|---|
| Enhanced MLP | 99.4642% / .8675 | 30.6602% / .2693 | 87.1432% / .7327 | 91.0978% / .7360 |
| Threshold-adjusted enhanced MLP | 99.4920% / .8928 | 30.6602% / .3000 | 87.1630% / .7619 | 91.1261% / .7362 |
| Constrained SMOTE, lower | 99.5952% / .9324 | 30.3091% / .2370 | 87.3119% / .7591 | 90.9142% / .7404 |
| Constrained SMOTE, higher | 99.5713% / .8996 | 30.4725% / .2377 | 87.5368% / .7432 | 91.7017% / .7351 |
| Random Forest | 99.8928% / .9579 | 29.5777% / .1880 | 90.0241% / .7963 | 91.7264% / .8243 |
| XGBoost | 99.9047% / .9635 | 31.5777% / .2722 | 89.6967% / .8154 | 95.9497% / .8702 |

| Model | Fold 1 pooled / macro | Fold 2 pooled / macro | Fold 3 pooled / macro |
|---|---|---|---|
| Enhanced MLP | 2,985/45,767 (6.5%) / 37.07% | 2,515/6,308 (39.9%) / 19.96% | 1,533/3,916 (39.1%) / 18.61% |
| Threshold-adjusted enhanced MLP | 2,985/45,767 (6.5%) / 37.07% | 2,515/6,308 (39.9%) / 19.96% | 1,532/3,916 (39.1%) / 15.84% |
| Constrained SMOTE, lower | 2,774/45,767 (6.1%) / 19.09% | 2,588/6,308 (41.0%) / 20.47% | 1,468/3,916 (37.5%) / 18.06% |
| Constrained SMOTE, higher | 2,866/45,767 (6.3%) / 20.55% | 2,658/6,308 (42.1%) / 20.96% | 1,735/3,916 (44.3%) / 23.11% |
| Random Forest | 2,259/45,767 (4.9%) / 15.55% | 3,327/6,308 (52.7%) / 25.60% | 1,609/3,916 (41.1%) / 28.81% |
| XGBoost | 3,494/45,767 (7.6%) / 29.00% | 3,217/6,308 (51.0%) / 24.84% | 2,795/3,916 (71.4%) / 52.30% |

Seen controls were classified correctly in 99.31% to 99.93% of cases across the six rules and three folds. Every rule missed all held-out DoS rows as five-class family assignments. All missed `warezclient` and `guess_passwd`. In fold 3, XGBoost identified 14/20 `warezmaster` and Random Forest 1/20. Under lower and higher constrained SMOTE, `buffer_overflow` fell from 20/30 with Enhanced to 0/30 and 1/30. The fixed U2R offset reduced U2R false positives from 212 to 79 in fold 1 and from 15 to 2 in fold 2 with unchanged true-positive counts. In fold 3 it reduced false positives from 30 to 20 and `loadmodule` detections from 2/9 to 1/9. Good mixed-partition accuracy can conceal a failure on a withheld family. Run `python -m experiments.subtype_holdouts KDDTrain+.txt`, optionally with `--fold 1`, `2`, or `3`.

### Feature Engineering and Selection

The same Enhanced recipe was retrained for seven feature designs on the random split and all three holdouts. Select or fit features on the original fitting rows before sampling. The categorical ablations zero the indicated group and preserve its slots. The variance filter drops values at or below 1e-12. The correlation filter retains earlier numeric columns and removes later ones whose absolute Pearson correlation reaches 0.95 with a retained column. ANOVA uses `f_classif` to select the 64 highest F scores among nonconstant features, with ties and final column order determined by the original column order.

The derived design adds a separately scaled block of five features computed from raw inputs. These are `log1p(src_bytes + dst_bytes)`, `(src_bytes - dst_bytes)/(src_bytes + dst_bytes + 1)`, `log1p((src_bytes + dst_bytes)/(duration + 1))`, `(srv_count - count)/(srv_count + count + 1)`, and `(dst_host_srv_count - dst_host_count)/(dst_host_srv_count + dst_host_count + 1)`. Its input width is 127. The variance-plus-correlation design uses 113 to 115 slots depending on the split. Run `python -m experiments.feature_engineering KDDTrain+.txt` for the four protocols.

| Design | Random split | Fold 1 | Fold 2 | Fold 3 |
| --- | --- | --- | --- | --- |
| Baseline | 99.4642% / 0.8675 | 30.6602% / 0.2693 | 87.1432% / 0.7327 | 91.0978% / 0.7360 |
| No protocol | 99.4523% / 0.8813 | 30.5162% / 0.2597 | 87.0737% / 0.7316 | 91.8782% / 0.7736 |
| No service | 99.2221% / 0.8953 | 29.1861% / 0.2615 | 87.0770% / 0.7371 | 89.7242% / 0.7316 |
| No flag | 99.5475% / 0.8912 | 31.0728% / 0.2607 | 87.1730% / 0.7453 | 91.3027% / 0.7281 |
| Variance + correlation | 99.4562% / 0.8769 | 30.6311% / 0.2176 | 87.3946% / 0.7309 | 90.7871% / 0.7708 |
| ANOVA top 64 | 99.5197% / 0.8730 | 30.2767% / 0.3197 | 87.4607% / 0.7661 | 91.6240% / 0.7254 |
| Derived features | 99.7341% / 0.9030 | 30.9385% / 0.3262 | 87.7121% / 0.8002 | 91.4121% / 0.8238 |

| Design | Mean unseen macro recall |
| --- | --- |
| Baseline | 25.22% |
| No protocol | 26.50% |
| No service | 18.63% |
| No flag | 23.21% |
| Variance + correlation | 22.55% |
| ANOVA top 64 | 21.51% |
| Derived features | 26.73% |

The most common family for each service covered 86.73% to 94.40% of fit rows across these protocols. Three seeded permutations per categorical group shuffled indicators within blocks sharing the other two categories. The service permutation reduced held-out macro recall by 12.31, 9.13, and 3.55 percentage points across the three folds. Removing service improved random macro F1 and reduced mean unseen recall from 25.22% to 18.63%. The permutation measures reliance in the fitted model. It cannot identify a causal shortcut.

`num_outbound_cmds` was constant in every fitting partition, and `num_compromised` and `num_root` had correlation near 0.999. Removing correlated or low-variance features and ANOVA selection did not improve mean transfer. The derived design reached 26.73% mean unseen macro recall, with improvements on folds 2 and 3 and a fall from 37.07% to 29.69% on fold 1. It detected 5/9 `loadmodule` examples in fold 3 compared with 2/9 for the baseline. All feature designs missed every held-out DoS and R2L example. The 122-input Enhanced configuration remained the reference. The derived features and protocol ablation were candidates for confirmation.

### Hyperparameter Optimization and Additional MLP Variants

The screen varied one setting at a time around Enhanced. All runs kept the same 122 features, sampling, seed, optimizer family, checkpoint rule, and 30-epoch cap. The table gives random validation results. Run `python -m experiments.hyperparameter_search KDDTrain+.txt --split random` for the screen.

| Trial | Change | Parameters | Selected / run | Validation loss | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` | Enhanced reference | 24,709 | 11/14 | 0.017167 | 99.4642% | 0.8675 |
| `lower_lr` | Learning rate 0.0005 | 24,709 | 13/16 | 0.013990 | 99.5674% | 0.8932 |
| `batch_128` | Batch size 128 | 24,709 | 8/11 | 0.015081 | 99.5237% | 0.9169 |
| `narrower` | Hidden widths 64 → 32 | 10,309 | 18/21 | 0.016618 | 99.4999% | 0.8908 |
| `deeper` | Hidden widths 128 → 64 → 32 | 26,693 | 12/15 | 0.018369 | 99.4999% | 0.8881 |
| `dropout_045` | Dropout 0.45 | 24,709 | 6/9 | 0.020817 | 99.2181% | 0.8458 |
| `l2_5e4` | Weight decay 0.0005 | 24,709 | 6/9 | 0.020098 | 99.2816% | 0.8340 |
| `patience_6` | Patience 6 | 24,709 | 19/25 | 0.014311 | 99.5197% | 0.8405 |

Advance the top two random macro-F1 alternatives other than the prespecified Narrower capacity probe. Ties favor lower restored validation loss and then trial name. Test these three alternatives alongside the baseline on each subtype fold using `--split 1`, `2`, or `3` and repeat `--config` for `baseline`, `batch_128`, `lower_lr`, and `narrower`.

| Trial | Mean unseen macro recall | All unseen correct | Unseen U2R | Mean outer macro F1 |
| --- | --- | --- | --- | --- |
| `baseline` | 25.22% | 7033/55991 (12.56%) | 23/49 | 0.5793 |
| `batch_128` | 20.81% | 6743/55991 (12.04%) | 8/49 | 0.5777 |
| `lower_lr` | 25.47% | 6999/55991 (12.50%) | 24/49 | 0.5747 |
| `narrower` | 25.64% | 7453/55991 (13.31%) | 21/49 | 0.6044 |

Batch 128 led random macro F1 at 0.9169 and fell to 20.81% mean unseen macro recall. Lower-LR improved random macro F1 and mean unseen macro recall relative to Enhanced, with lower pooled unseen detections and mean outer macro F1. Narrower had the best mean unseen macro recall in this screen and the fewest parameters. The deeper model missed 22 more validation R2L rows than the baseline. Dropout 0.45 and heavier decay reduced R2L recall. Patience 6 found a lower validation loss and increased U2R false positives from 19 to 37. The official shortlist retained Lower-LR and Narrower alongside Enhanced. The official ranking was established only after the approved run.

### Specialized Binary Classifiers

The one-vs-rest study trains a classifier for R2L and another for U2R. It uses the nested random protocol and the three subtype folds. Specialists use original fit rows once per epoch or round. The Enhanced comparator keeps U2R repetition. A specialist is trained with either unit positive weight or sqrt(negative fit count / positive fit count). Negative rows always have weight 1.

| Estimator | Fixed settings |
| --- | --- |
| MLP | One 32-unit ReLU layer, dropout 0.10, and one output logit. Adam with learning rate 0.001, weight decay 0.0001, batch size 512, up to 25 epochs, and patience 4. |
| XGBoost | CPU histogram trees, depth 3, learning rate 0.15, up to 120 boosting rounds, and patience 12. |

Select the epoch or boosting round by unweighted inner binary log loss. Among the distinct scores from that checkpoint, pick the inclusive threshold that maximizes positive-class F1. Ties favor the higher cutoff. A specialist can override a base Enhanced decision under two gates. The normal-only gate considers normal decisions. The nonminority gate also permits DoS and Probe. Override only when exactly one specialist is positive. Preserve existing R2L and U2R decisions under both gates.

| Model and gate | Accuracy | Macro F1 | R2L FP | U2R FP |
| --- | --- | --- | --- | --- |
| Frozen enhanced MLP | 99.2419% | 0.8922 | 69 | 5 |
| MLP unweighted, normal only | 99.2499% | 0.8882 | 70 | 6 |
| MLP unweighted, any nonminority | 99.2499% | 0.8882 | 70 | 6 |
| MLP sqrt-weighted, normal only | 99.2459% | 0.8944 | 81 | 5 |
| MLP sqrt-weighted, any nonminority | 99.2459% | 0.8944 | 81 | 5 |
| XGBoost unweighted, normal only | 99.2975% | 0.9000 | 75 | 7 |
| XGBoost unweighted, any nonminority | 99.2975% | 0.9000 | 75 | 7 |
| XGBoost sqrt-weighted, normal only | 99.3134% | 0.9013 | 70 | 7 |
| XGBoost sqrt-weighted, any nonminority | 99.3134% | 0.9013 | 70 | 7 |

The table above scores the integrated five-class rules on the nested random outer partition. The standalone binary classifiers use that same outer partition.

| Binary model | Target | Target precision / recall | False positives |
| --- | --- | --- | --- |
| Frozen MLP projection | R2L | 0.7160 / 0.8744 | 69 |
| Frozen MLP projection | U2R | 0.6154 / 0.8000 | 5 |
| MLP unweighted | R2L | 0.8502 / 0.8844 | 31 |
| MLP unweighted | U2R | 0.7000 / 0.7000 | 3 |
| MLP sqrt-weighted | R2L | 0.8170 / 0.9196 | 41 |
| MLP sqrt-weighted | U2R | 0.8750 / 0.7000 | 1 |
| XGBoost unweighted | R2L | 0.9604 / 0.9749 | 8 |
| XGBoost unweighted | U2R | 0.8000 / 0.8000 | 2 |
| XGBoost sqrt-weighted | R2L | 0.9847 / 0.9698 | 3 |
| XGBoost sqrt-weighted | U2R | 0.7500 / 0.9000 | 3 |

Square-root-weighted XGBoost's standalone classifiers caught 193/199 R2L and 9/10 U2R rows there, with three false positives each. On fold 3, the R2L version caught 14/20 `warezmaster`. Its integration raised macro F1 from 0.7360 to 0.7585 at unchanged R2L false positives (19). Unweighted XGBoost with the normal-only gate raised fold-1 `buffer_overflow` detection from 20/30 to 26/30 and added five U2R false positives. Square-root-weighted XGBoost with the broader gate added 255 U2R false positives on fold 1 and lowered macro F1 from 0.2693 to 0.2589. Unweighted MLP integration added 25 R2L false positives in fold 2 without increasing detection of unseen minority subtypes. The square-root-weighted MLP detected 22/30 unseen U2R rows in fold 1 as a standalone classifier and zero in folds 2 and 3.

These results motivated pairing square-root-weighted XGBoost for R2L with unweighted XGBoost for U2R. They used the same inner scoring protocol in the ensemble study. Run `python -m experiments.specialized_classifiers KDDTrain+.txt`, optionally with `--split random` or a fold number.

### Ensemble Learning

Four members shared the same fit transforms and U2R repetition: Enhanced MLP, Narrower MLP, Random Forest, and XGBoost. Hard voting gives each one vote and breaks ties by the mean raw probabilities among the tied labels, then label index. Soft voting averages the four probability vectors uniformly. Calibrated voting chooses a temperature for each member by inner multiclass log loss over [0.25, 4], falls back to 1, and blends uniform weights and normalized inverse calibrated losses in equal proportions. The normal-only specialist gate was tried on calibrated voting and on XGBoost. It preserves all attack decisions and uses only a single positive specialist to replace normal.

| Model or rule | Mean unseen macro recall | Mean outer macro F1 | All unseen correct | U2R | R2L / U2R FP | Fit CPU s |
| --- | --- | --- | --- | --- | --- | --- |
| Enhanced MLP | 25.22% | 0.5793 | 7,033/55,991 | 23/49 | 39 / 257 | 493.9 |
| Narrower MLP | 25.64% | 0.6044 | 7,453/55,991 | 21/49 | 60 / 46 | 462.4 |
| Random Forest | 23.32% | 0.6029 | 7,195/55,991 | 6/49 | 4 / 7 | 50.1 |
| XGBoost | 35.38% | 0.6526 | 9,506/55,991 | 11/49 | 6 / 7 | 84.5 |
| Soft vote | 24.32% | 0.6393 | 7,577/55,991 | 15/49 | 10 / 8 | 1090.8 |
| Hard vote | 24.22% | 0.6346 | 7,534/55,991 | 15/49 | 10 / 12 | 1090.8 |
| Calibrated weighted vote | 27.47% | 0.6274 | 8,656/55,991 | 10/49 | 3 / 7 | 1095.7 |
| Calibrated weighted vote + specialists | 37.89% | 0.6634 | 8,685/55,991 | 26/49 | 7 / 15 | 1139.6 |
| XGBoost + specialists | 39.82% | 0.6764 | 9,520/55,991 | 25/49 | 10 / 15 | 128.4 |

The mean scores cover the three subtype folds. False positives are summed over the full outer sets, including seen controls. On the nested random split, soft voting scored 99.8412% accuracy and 0.9807 macro F1. Random Forest was the strongest individual there at 99.9127% and 0.9673. Hard and soft voting produced no correct unseen R2L assignments across the holdouts. Calibration raised mean unseen recall above hard and soft voting. Standalone XGBoost scored higher still. The XGBoost specialist gate added 14 correct unseen U2R assignments and increased U2R false positives from 7 to 15 across the three folds. It cost 128.4 fit CPU seconds, compared with 84.5 for XGBoost and 1,139.6 for gated calibrated voting.

Stacking was considered and not fitted. An oracle that selects a correct member whenever one exists added at most one correct minority row beyond the strongest individual on any subtype fold's inner validation. Each such partition contained only two to five U2R rows. Outer disagreement also often reflected shared errors. On fold 1, Enhanced and XGBoost disagreed on 29,693 unseen rows, while both were wrong on 42,226. The official suite retained the soft vote and the simpler XGBoost specialist gate. Run `python -m experiments.ensemble_learning KDDTrain+.txt --split 1` and repeat for `random`, `2`, and `3`.

### Anomaly Detection

This study tests binary review alerts. The anomaly detector's decision does not change the supervised family label. The detector's scaler and categorical vocabulary fit only on normal fit rows. The nested random split has 43,099 such rows and the subtype folds have 43,100 each. The fitted anomaly feature array has 77 columns before zero padding to 122. The Enhanced and XGBoost controls keep the all-family transforms and U2R repetition.

| Detector | Preset | Anomaly score |
| --- | --- | --- |
| Isolation Forest | 100 trees, 256 normal examples per tree, original normal pool, seed 42 | Negative of scikit-learn's sample score |
| One-Class SVM | RBF kernel, gamma set to scale, nu 0.01, 4,096 normal fit rows drawn without replacement using seed 42 | Negative decision function |
| Autoencoder | 122 → 64 → 16 → 64 → 122, ReLU hidden layers, linear output, Adam at 0.001, shuffled batches of 512, 20 fixed epochs, seed 42 | Mean squared reconstruction error over all feature slots |

Set a threshold using only inner normal scores. For budget b and n normal rows, allow floor(bn) false positives. Take the next representable value above the first excluded score in descending order, so boundary ties are excluded. Both 0.10% and 1.00% budgets were used. The supervised binary score is the largest attack probability minus the normal probability. The combined rule preserves the supervised argmax alerts and flags otherwise-normal predictions that cross the anomaly cutoff. The budget for a pair constrains only added inner-normal alerts. For ranking, take the maximum of the two signed distances from their cutoffs, each divided by its inner-normal score IQR. Fall back to population standard deviation, then 1 for a constant score.

| Binary rule | Operating point | Mean unseen recall | All unseen detected | Outer normal FP | Mean unseen AUROC / AUPRC |
| --- | --- | --- | --- | --- | --- |
| Enhanced MLP | Argmax | 38.50% | 48,080/55,991 | 157 (0.389%) | 0.8458 / 0.8115 |
| Enhanced MLP | 0.10% | 29.77% | 46,910/55,991 | 52 (0.129%) | 0.8458 / 0.8115 |
| Enhanced MLP | 1.00% | 46.72% | 49,483/55,991 | 423 (1.047%) | 0.8458 / 0.8115 |
| XGBoost | Argmax | 41.74% | 21,370/55,991 | 27 (0.067%) | 0.9834 / 0.9634 |
| XGBoost | 0.10% | 51.73% | 28,666/55,991 | 61 (0.151%) | 0.9834 / 0.9634 |
| XGBoost | 1.00% | 62.23% | 47,224/55,991 | 403 (0.997%) | 0.9834 / 0.9634 |
| Isolation Forest | 0.10% | 12.02% | 35,258/55,991 | 30 (0.074%) | 0.9589 / 0.8930 |
| Isolation Forest | 1.00% | 31.29% | 46,469/55,991 | 417 (1.032%) | 0.9589 / 0.8930 |
| One-Class SVM | 0.10% | 9.89% | 116/55,991 | 54 (0.134%) | 0.9229 / 0.8800 |
| One-Class SVM | 1.00% | 50.03% | 46,846/55,991 | 420 (1.040%) | 0.9229 / 0.8800 |
| Autoencoder | 0.10% | 11.40% | 129/55,991 | 57 (0.141%) | 0.9641 / 0.8847 |
| Autoencoder | 1.00% | 44.00% | 39,375/55,991 | 432 (1.069%) | 0.9641 / 0.8847 |
| Enhanced MLP + Isolation Forest | 0.10% | 38.70% | 48,210/55,991 | 178 (0.441%) | 0.9627 / 0.9217 |
| Enhanced MLP + Isolation Forest | 1.00% | 52.23% | 50,176/55,991 | 551 (1.364%) | 0.9627 / 0.9217 |
| Enhanced MLP + One-Class SVM | 0.10% | 47.25% | 48,104/55,991 | 196 (0.485%) | 0.9272 / 0.9119 |
| Enhanced MLP + One-Class SVM | 1.00% | 64.18% | 50,830/55,991 | 541 (1.339%) | 0.9272 / 0.9119 |
| Enhanced MLP + Autoencoder | 0.10% | 47.26% | 48,104/55,991 | 201 (0.497%) | 0.9696 / 0.9295 |
| Enhanced MLP + Autoencoder | 1.00% | 60.36% | 49,643/55,991 | 555 (1.374%) | 0.9696 / 0.9295 |
| XGBoost + Isolation Forest | 0.10% | 46.99% | 46,314/55,991 | 48 (0.119%) | 0.9659 / 0.9357 |
| XGBoost + Isolation Forest | 1.00% | 57.20% | 51,204/55,991 | 435 (1.077%) | 0.9659 / 0.9357 |
| XGBoost + One-Class SVM | 0.10% | 43.33% | 21,383/55,991 | 72 (0.178%) | 0.9312 / 0.9271 |
| XGBoost + One-Class SVM | 1.00% | 65.90% | 51,819/55,991 | 436 (1.079%) | 0.9312 / 0.9271 |
| XGBoost + Autoencoder | 0.10% | 43.90% | 21,385/55,991 | 78 (0.193%) | 0.9733 / 0.9467 |
| XGBoost + Autoencoder | 1.00% | 65.03% | 48,440/55,991 | 450 (1.114%) | 0.9733 / 0.9467 |

At 0.10%, XGBoost plus Isolation Forest alerted on 36,733/41,214 `neptune` rows on fold 1 with 11 normal false positives. XGBoost's budgeted margin detected 18,813 with 21 false positives there. The SVM pair's leading mean unseen recall at 1.00% was uneven across DoS subtypes: all 41,214 `neptune`, 452/2,646 `smurf`, and 0/956 `back`. Both the SVM and autoencoder at 1.00% could flag all 53 `guess_passwd` rows. At 0.10% the standalone autoencoder flagged none of 44,816 unseen DoS rows. At 1.00%, XGBoost's own binary margin detected 44/49 unseen U2R rows, more than the best anomaly pair's 36/49. On nested random outer rows, XGBoost at 0.10% detected 11,721/11,726 attacks with 17 false positives. Its Isolation Forest pair detected 11,715 and produced 21 false positives. These results supported retaining the standalone XGBoost margins and the two XGBoost anomaly pairs at their chosen budgets. Run `python -m experiments.anomaly_detection KDDTrain+.txt --split 1` and repeat for `random`, `2`, and `3`.

### Official Benchmark Results

#### Frozen configuration and verification

The approved runner checked the manifest hash, runtime, and source fingerprints. It replayed all fitting, checkpoint selection, and threshold calibration on KDDTrain+, verified the fitted-state fingerprints, then checked the official file against its expected hash and scored it once. Two independent development replays produced byte-identical manifests. The manifest covers the tree and linear settings, fitted transforms, partition identities, and the retained decision rules. The original runner and its eleven dependencies remain under `benchmark/frozen/`, with their source hashes intact.

The four-way soft vote uses uniform weights of 0.25. The Enhanced offset is -0.30 for U2R and zero for the other logits. The XGBoost gate uses a depth-3 R2L specialist with positive weight 11.207387190518178 and an unweighted U2R specialist, both at learning rate 0.15 with a 120-round cap and patience 12. The R2L specialist selected round 120, the U2R specialist round 66. The gate considers only XGBoost's normal predictions. A dual positive or dual negative leaves the base decision unchanged. The approved binary rules retain the two XGBoost margin thresholds and use Isolation Forest at 0.10% and One-Class SVM at 1.00%, standalone and paired with XGBoost argmax.

| Validation-derived rule | Frozen inclusive cutoff |
| --- | ---: |
| R2L specialist probability | 0.6843355894088745 |
| U2R specialist probability | 0.3584305942058563 |
| XGBoost attack margin, 0.10% | -0.5643760433463322 |
| XGBoost attack margin, 1.00% | -0.9947449964923638 |
| Isolation Forest, 0.10% | 0.6137308608567151 |
| One-Class SVM, 1.00% | 0.22158298920531996 |

On the 13,469 validation normals, the 0.10% and 1.00% budgeted cutoffs allowed 13 and 134 positives respectively. The IQR scales used for paired ranking are 2.372809599104908e-05 for the XGBoost margin, 0.07609056934130631 for Isolation Forest, and 0.15500696128548863 for One-Class SVM.

```text
Approved manifest SHA-256
5a7fd4277187395e4b1a0d2bb11b8df797df12c225e6ec14bcba02ac8f0b7e4d
Official results JSON SHA-256
7c0c1fc4492837596044aedc1a254278e92ea47afe267a3354b845e3363c2939
Lower-LR fitted tensor SHA-256
d42feeb370d5de1e102c9bbad44920f33519d8546870e07aeb9046ec2dbebc9f
```

The export verified the Lower-LR tensor digest and all validation inputs, logits, predictions, and reports after loading the serialized bundle. The same inference interface also reproduced the Initial and Enhanced tensors and validation outputs. Ten regression tests passed in the recorded pipeline verification. Independent arithmetic checks reproduced the official confusion-derived metrics and the seen and unseen counts. Notebook execution then repeated the development fits in clean kernels and matched the frozen validation references for all three presets. The published bundle promotes those Lower-LR weights to `artifacts/model.pth` and reconstructs the categorical encoder from its ordered schema.

#### Five-class attack-family classification

The approved run scored 22,544 rows. The table gives correct family recall on seen and unseen attacks. The normal false-positive count measures the number of normal rows assigned any attack family. R2L and U2R false positives count assignments from all other classes.

| Classifier | Accuracy | Macro F1 | Weighted F1 | Seen recall | Unseen recall | Unseen macro subtype recall | Normal FP (rate) | R2L FP | U2R FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial MLP | 75.3682% | 0.5996 | 0.7228 | 77.28% | 20.08% | 19.63% | 492 (5.066%) | 12 | 30 |
| Enhanced MLP | 78.4466% | 0.5568 | 0.7529 | 76.77% | 36.24% | 23.74% | 358 (3.687%) | 4 | 391 |
| Narrower MLP | 76.7211% | 0.6145 | 0.7337 | 76.55% | 35.09% | 23.29% | 684 (7.044%) | 6 | 4 |
| Lower-LR MLP | 78.9611% | 0.6295 | 0.7539 | 76.47% | 38.00% | 25.58% | 281 (2.894%) | 8 | 35 |
| Enhanced MLP / U2R offset | 78.4466% | 0.5551 | 0.7528 | 76.75% | 36.21% | 23.28% | 355 (3.656%) | 4 | 379 |
| Random Forest | 74.4544% | 0.5197 | 0.7035 | 75.88% | 11.68% | 8.01% | 256 (2.636%) | 0 | 5 |
| XGBoost | 77.1070% | 0.5633 | 0.7329 | 77.47% | 24.35% | 15.49% | 278 (2.863%) | 3 | 8 |
| Logistic Regression | 76.2952% | 0.5959 | 0.7176 | 75.00% | 36.13% | 20.68% | 678 (6.982%) | 14 | 23 |
| Four-way soft vote | 78.3623% | 0.6064 | 0.7472 | 77.22% | 32.03% | 21.68% | 260 (2.677%) | 4 | 3 |
| XGBoost + specialists | 77.4441% | 0.5839 | 0.7396 | 78.30% | 24.37% | 15.95% | 278 (2.863%) | 4 | 8 |

| Classifier | DoS | Probe | R2L | U2R | normal |
| --- | --- | --- | --- | --- | --- |
| Initial MLP | 0.9528 / 0.7800 / 0.8578 | 0.7315 / 0.6584 / 0.6930 | 0.9649 / 0.1144 / 0.2045 | 0.4915 / 0.4328 / 0.4603 | 0.6653 / 0.9493 / 0.7823 |
| Enhanced MLP | 0.9647 / 0.8426 / 0.8995 | 0.7935 / 0.7253 / 0.7579 | 0.9845 / 0.0880 / 0.1616 | 0.0843 / 0.5373 / 0.1457 | 0.7123 / 0.9631 / 0.8190 |
| Narrower MLP | 0.9656 / 0.8548 / 0.9069 | 0.6894 / 0.6584 / 0.6736 | 0.9784 / 0.0943 / 0.1720 | 0.8667 / 0.3881 / 0.5361 | 0.6777 / 0.9296 / 0.7839 |
| Lower-LR MLP | 0.9639 / 0.8543 / 0.9058 | 0.8333 / 0.7001 / 0.7609 | 0.9711 / 0.0932 / 0.1701 | 0.4928 / 0.5075 / 0.5000 | 0.6958 / 0.9711 / 0.8107 |
| Enhanced MLP / U2R offset | 0.9647 / 0.8426 / 0.8995 | 0.7935 / 0.7253 / 0.7579 | 0.9845 / 0.0880 / 0.1616 | 0.0801 / 0.4925 / 0.1378 | 0.7118 / 0.9634 / 0.8187 |
| Random Forest | 0.9612 / 0.7666 / 0.8529 | 0.8415 / 0.6076 / 0.7057 | 1.0000 / 0.0461 / 0.0881 | 0.5833 / 0.1045 / 0.1772 | 0.6432 / 0.9736 / 0.7746 |
| XGBoost | 0.9635 / 0.8362 / 0.8954 | 0.8565 / 0.6138 / 0.7151 | 0.9862 / 0.0742 / 0.1380 | 0.6000 / 0.1791 / 0.2759 | 0.6691 / 0.9714 / 0.7924 |
| Logistic Regression | 0.9194 / 0.8319 / 0.8735 | 0.8772 / 0.7819 / 0.8268 | 0.7407 / 0.0139 / 0.0272 | 0.5490 / 0.4179 / 0.4746 | 0.6676 / 0.9302 / 0.7773 |
| Four-way soft vote | 0.9656 / 0.8424 / 0.8998 | 0.8511 / 0.6869 / 0.7602 | 0.9843 / 0.0867 / 0.1593 | 0.8571 / 0.2687 / 0.4091 | 0.6845 / 0.9732 / 0.8037 |
| XGBoost + specialists | 0.9635 / 0.8362 / 0.8954 | 0.8565 / 0.6138 / 0.7151 | 0.9863 / 0.0995 / 0.1807 | 0.6522 / 0.2239 / 0.3333 | 0.6728 / 0.9714 / 0.7950 |

The second table reports precision / recall / F1. In the published suite, Lower-LR led on accuracy, macro F1, weighted F1, pooled unseen recall, and unseen macro subtype recall. It improved macro F1 over Enhanced and reduced U2R false positives from 391 to 35, while U2R detections fell from 36 to 34 of 67. The fixed offset reduced Enhanced U2R false positives by 12 and cost three U2R detections at the same overall accuracy. The Narrower MLP had the most normal false positives (684). Logistic Regression led the classical models on macro F1 and pooled unseen recall, and XGBoost led them on accuracy. Soft voting led the ensembles on accuracy and macro F1. The specialist gate gained 73 correct R2L and three U2R assignments over XGBoost, adding only one correct unseen family assignment.

Relative to the earlier Windows figures, corrected Initial changed from 76.12% to 75.3682%, and corrected Enhanced from 77.64% to 78.4466%. Fitting-set size and checkpoint selection both changed, so these differences are not a controlled estimate of either change alone.

#### Binary intrusion detection

The multiclass projections flag any nonnormal prediction. The margin thresholds and anomaly detectors add separate binary policies. None assigns a new attack family. AUROC and AUPRC require a ranking score. The specialist gate projection supplies a hard decision only.

| Binary rule | Accuracy | Macro F1 | Attack precision | Attack recall | Normal FP (rate) | AUROC | AUPRC | Unseen recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial MLP | 77.2445% | 0.7720 | 94.34% | 63.86% | 492 (5.066%) | 0.8950 | 0.9224 | 26.96% |
| Enhanced MLP | 81.6581% | 0.8165 | 96.20% | 70.57% | 358 (3.687%) | 0.9272 | 0.9320 | 44.93% |
| Narrower MLP | 77.9232% | 0.7791 | 92.58% | 66.55% | 684 (7.044%) | 0.9446 | 0.9519 | 41.47% |
| Lower-LR MLP | 80.4693% | 0.8045 | 96.88% | 67.88% | 281 (2.894%) | 0.9405 | 0.9442 | 45.89% |
| Enhanced MLP / U2R offset | 81.6182% | 0.8161 | 96.22% | 70.47% | 355 (3.656%) | 0.9269 | 0.9319 | 44.88% |
| Random Forest | 75.5944% | 0.7543 | 96.74% | 59.12% | 256 (2.636%) | 0.9552 | 0.9587 | 16.48% |
| XGBoost | 78.0740% | 0.7800 | 96.71% | 63.65% | 278 (2.863%) | 0.9638 | 0.9683 | 29.63% |
| Logistic Regression | 77.0405% | 0.7702 | 92.48% | 64.95% | 678 (6.982%) | 0.9215 | 0.9174 | 39.97% |
| Four-way soft vote | 79.5245% | 0.7949 | 97.02% | 66.06% | 260 (2.677%) | 0.9585 | 0.9638 | 38.29% |
| XGBoost + specialists | 78.4155% | 0.7836 | 96.74% | 64.25% | 278 (2.863%) | n/a | n/a | 29.68% |
| XGBoost / 0.10% | 79.4934% | 0.7946 | 96.75% | 66.20% | 285 (2.935%) | 0.9638 | 0.9683 | 36.16% |
| XGBoost / 1.00% | 86.2225% | 0.8620 | 95.91% | 79.17% | 433 (4.459%) | 0.9638 | 0.9683 | 59.79% |
| Isolation Forest | 53.1006% | 0.4739 | 99.52% | 17.70% | 11 (0.113%) | 0.9402 | 0.9531 | 8.45% |
| One-Class SVM | 74.2104% | 0.7390 | 98.40% | 55.60% | 116 (1.195%) | 0.8948 | 0.9269 | 36.51% |
| XGBoost + Isolation Forest | 78.1938% | 0.7813 | 96.72% | 63.86% | 278 (2.863%) | 0.9445 | 0.9563 | 30.29% |
| XGBoost + One-Class SVM | 82.9445% | 0.8294 | 96.53% | 72.65% | 335 (3.450%) | 0.9146 | 0.9451 | 52.67% |

At the 1.00% validation-normal budget, XGBoost's margin alerted on 10,160/12,833 attacks. It had the highest binary accuracy (86.2225%) and macro F1 (0.8620). The official normal false-positive rate was 4.459%. It detected 2,242/3,750 unseen attacks, including 96/686 unseen R2L and 20/30 unseen U2R. Its unchanged continuous score also led AUROC and AUPRC. The SVM pair had lower unseen recall than the 1.00% margin and 98 fewer normal false positives. The Isolation Forest pair added 27 alerts on attacks, including 25 unseen, to the XGBoost argmax rule at the same 278 normal false positives. Standalone Isolation Forest flagged only 317 unseen attack rows with 11 normal false positives.

#### Target-specific specialists

These are one-vs-rest diagnostics for the two constituents of the gate. Their negatives include normal traffic and other attack families.

| Target | Rest P/R/F1 | Target P/R/F1 | Rest FP (rate) | Rest true row | Target true row |
| --- | --- | --- | --- | --- | --- |
| R2L | 0.8832 / 0.9998 / 0.9379 | 0.9862 / 0.0988 / 0.1796 | 4 (0.020%) | 19,655, 4 | 2,600, 285 |
| U2R | 0.9975 / 0.9998 / 0.9987 | 0.7333 / 0.1642 / 0.2683 | 4 (0.018%) | 22,473, 4 | 56, 11 |

The specialist gate limits overrides to XGBoost's normal predictions. Its official improvement in family macro F1 depends on which binary positives are eligible and whether both specialists fire.

#### Measured compute cost

These times use the recorded two-thread CPU runtime. Scoring times cover the full official batch. The table excludes preprocessing and metric calculation. Composite costs include the timed member operations, and the soft vote shares its fitted members with other entries. The 0.000 CPU seconds for Lower-LR batch scoring is below the timer's resolution.

| Rule | Fit CPU / wall s | Selection CPU / wall s | Batch scoring CPU / wall s |
| --- | --- | --- | --- |
| Lower-LR MLP | 72.109 / 37.270 | 0.000 / 0.000 | 0.000 / 0.014 |
| Four-way soft vote | 166.672 / 85.454 | 0.000 / 0.000 | 0.703 / 0.237 |
| XGBoost / 1.00% | 11.141 / 5.660 | 0.156 / 0.088 | 0.266 / 0.106 |

### Seen vs. Unseen Attack Analysis

The official benchmark defines seen by raw subtype presence in the actual fitting partition. Of 12,833 official attack rows, 9,083 belong to 20 seen subtypes and 3,750 to 17 unseen subtypes. Normal is excluded from attack recall. The previously exposed historical analysis defined seen against the full KDDTrain+ file. Its per-subtype studies and official estimates refer to different fitted models.

| Official subset | Support |
| --- | ---: |
| Unseen DoS | 1,719 |
| Unseen Probe | 1,315 |
| Unseen R2L | 686 |
| Unseen U2R | 30 |

| Rule | Correct / support | Macro subtype recall | DoS | Probe | R2L | U2R |
| --- | --- | --- | --- | --- | --- | --- |
| Initial MLP | 753/3,750 | 19.63% | 131/1,719 | 607/1,315 | 2/686 | 13/30 |
| Enhanced MLP | 1,359/3,750 | 23.74% | 587/1,719 | 759/1,315 | 0/686 | 13/30 |
| Narrower MLP | 1,316/3,750 | 23.29% | 685/1,719 | 619/1,315 | 1/686 | 11/30 |
| Lower-LR MLP | 1,425/3,750 | 25.58% | 689/1,719 | 720/1,315 | 1/686 | 15/30 |
| Enhanced MLP / U2R offset | 1,358/3,750 | 23.28% | 587/1,719 | 759/1,315 | 0/686 | 12/30 |
| Random Forest | 438/3,750 | 8.01% | 70/1,719 | 365/1,315 | 0/686 | 3/30 |
| XGBoost | 913/3,750 | 15.49% | 527/1,719 | 380/1,315 | 0/686 | 6/30 |
| Logistic Regression | 1,355/3,750 | 20.68% | 534/1,719 | 808/1,315 | 2/686 | 11/30 |
| Four-way soft vote | 1,201/3,750 | 21.68% | 580/1,719 | 611/1,315 | 0/686 | 10/30 |
| XGBoost + specialists | 914/3,750 | 15.95% | 527/1,719 | 380/1,315 | 0/686 | 7/30 |

Lower-LR correctly assigned 1,425 unseen rows, including 1/686 R2L. No five-class configuration correctly assigned more than two unseen R2L rows. The binary XGBoost margin at 1.00% flagged 96 unseen R2L rows. These numbers quantify different outcomes.

#### Historical minority diagnostics

| Test subset | Rows | Initial recall | Enhanced recall |
|---|---:|---:|---:|
| R2L, seen | 2,199 | 270/2,199 (12.28%) | 402/2,199 (18.28%) |
| R2L, unseen | 686 | 1/686 (0.15%) | 2/686 (0.29%) |
| U2R, seen | 37 | 16/37 (43.24%) | 19/37 (51.35%) |
| U2R, unseen | 30 | 4/30 (13.33%) | 11/30 (36.67%) |

The historical Initial and Enhanced MLPs assigned 2,501 and 2,472 of the 2,885 R2L rows to normal. They assigned 34 and 37 of 67 U2R rows to normal. R2L represented about 0.79% of raw training but 12.80% of official test rows. Of the 995 training R2L rows, 890 were `warezclient`, a subtype absent from the official split. The original U2R repetition increased the exposure of the same 52 distinct profiles.

Shift also occurs within a subtype. All 53 training `guess_passwd` rows used `telnet`. The historical test breakdown was 385 `telnet`, 750 `pop_3`, and 96 `ftp` rows. The Initial and Enhanced models correctly classified 13 and 370 of the `telnet` rows respectively and none of the 846 `pop_3` and `ftp` rows. Across R2L, the share of rows with `logged_in=1` fell from 91.4% to 44.6%. The total-variation distance in service frequencies was 0.571 for R2L and 0.136 for U2R.

Euclidean neighborhoods under the historical 122-feature transform placed 2,774/2,885 R2L rows and 55/67 U2R rows closer to a different family than to one of their own. Twenty-nine R2L rows shared all 41 raw feature values with a different-class training row. Historical one-vs-rest average precision was 0.494 Initial and 0.467 Enhanced on R2L, and 0.310 Initial and 0.404 Enhanced on U2R. Distances depend on scaling and density. These observations support a coverage and feature-overlap explanation without isolating their causal contributions.

<details>
<summary>Historical subtype counts and correct family assignments</summary>

Training counts come from the full original file and precede repetition. The two recall columns refer to the historical Windows run. The separate official benchmark used the corrected fitting partition.

| Family | Raw label | Train | Test | Test status | Initial recall | Enhanced recall |
|---|---|---:|---:|---|---:|---:|
| DoS | `apache2` | 0 | 737 | Unseen | 596/737 (80.9%) | 575/737 (78.0%) |
| DoS | `back` | 956 | 359 | Seen | 228/359 (63.5%) | 352/359 (98.1%) |
| DoS | `land` | 18 | 7 | Seen | 7/7 (100.0%) | 0/7 (0.0%) |
| DoS | `mailbomb` | 0 | 293 | Unseen | 0/293 (0.0%) | 0/293 (0.0%) |
| DoS | `neptune` | 41,214 | 4,657 | Seen | 4,637/4,657 (99.6%) | 4,635/4,657 (99.5%) |
| DoS | `pod` | 201 | 41 | Seen | 39/41 (95.1%) | 36/41 (87.8%) |
| DoS | `processtable` | 0 | 685 | Unseen | 0/685 (0.0%) | 107/685 (15.6%) |
| DoS | `smurf` | 2,646 | 665 | Seen | 665/665 (100.0%) | 631/665 (94.9%) |
| DoS | `teardrop` | 892 | 12 | Seen | 12/12 (100.0%) | 12/12 (100.0%) |
| DoS | `udpstorm` | 0 | 2 | Unseen | 0/2 (0.0%) | 0/2 (0.0%) |
| DoS | `worm` | 0 | 2 | Unseen | 0/2 (0.0%) | 0/2 (0.0%) |
| Probe | `ipsweep` | 3,599 | 141 | Seen | 139/141 (98.6%) | 138/141 (97.9%) |
| Probe | `mscan` | 0 | 996 | Unseen | 369/996 (37.0%) | 369/996 (37.0%) |
| Probe | `nmap` | 1,493 | 73 | Seen | 73/73 (100.0%) | 73/73 (100.0%) |
| Probe | `portsweep` | 2,931 | 157 | Seen | 153/157 (97.5%) | 149/157 (94.9%) |
| Probe | `saint` | 0 | 319 | Unseen | 312/319 (97.8%) | 308/319 (96.6%) |
| Probe | `satan` | 3,633 | 735 | Seen | 634/735 (86.3%) | 612/735 (83.3%) |
| R2L | `ftp_write` | 8 | 3 | Seen | 2/3 (66.7%) | 0/3 (0.0%) |
| R2L | `guess_passwd` | 53 | 1,231 | Seen | 13/1,231 (1.1%) | 370/1,231 (30.1%) |
| R2L | `httptunnel` | 0 | 133 | Unseen | 0/133 (0.0%) | 0/133 (0.0%) |
| R2L | `imap` | 11 | 1 | Seen | 0/1 (0.0%) | 0/1 (0.0%) |
| R2L | `multihop` | 7 | 18 | Seen | 1/18 (5.6%) | 0/18 (0.0%) |
| R2L | `named` | 0 | 17 | Unseen | 0/17 (0.0%) | 0/17 (0.0%) |
| R2L | `phf` | 4 | 2 | Seen | 1/2 (50.0%) | 0/2 (0.0%) |
| R2L | `sendmail` | 0 | 14 | Unseen | 1/14 (7.1%) | 1/14 (7.1%) |
| R2L | `snmpgetattack` | 0 | 178 | Unseen | 0/178 (0.0%) | 0/178 (0.0%) |
| R2L | `snmpguess` | 0 | 331 | Unseen | 0/331 (0.0%) | 0/331 (0.0%) |
| R2L | `spy` | 2 | 0 | Train only | n/a | n/a |
| R2L | `warezclient` | 890 | 0 | Train only | n/a | n/a |
| R2L | `warezmaster` | 20 | 944 | Seen | 253/944 (26.8%) | 32/944 (3.4%) |
| R2L | `xlock` | 0 | 9 | Unseen | 0/9 (0.0%) | 1/9 (11.1%) |
| R2L | `xsnoop` | 0 | 4 | Unseen | 0/4 (0.0%) | 0/4 (0.0%) |
| U2R | `buffer_overflow` | 30 | 20 | Seen | 13/20 (65.0%) | 15/20 (75.0%) |
| U2R | `loadmodule` | 9 | 2 | Seen | 2/2 (100.0%) | 2/2 (100.0%) |
| U2R | `perl` | 3 | 2 | Seen | 1/2 (50.0%) | 1/2 (50.0%) |
| U2R | `ps` | 0 | 15 | Unseen | 2/15 (13.3%) | 2/15 (13.3%) |
| U2R | `rootkit` | 10 | 13 | Seen | 0/13 (0.0%) | 1/13 (7.7%) |
| U2R | `sqlattack` | 0 | 2 | Unseen | 0/2 (0.0%) | 2/2 (100.0%) |
| U2R | `xterm` | 0 | 13 | Unseen | 2/13 (15.4%) | 7/13 (53.8%) |
| normal | `normal` | 67,343 | 9,711 | Seen | 9,005/9,711 (92.7%) | 9,072/9,711 (93.4%) |

</details>

### Conclusions and Limitations

Lower-LR is the strongest observed five-class configuration in the approved suite and the repository's primary model. The other configurations provide controls for interpreting that result. Lower-LR achieved 99.5674% accuracy on random validation and 78.9611% on the official data. Random validation shares common subtypes with the fitting partition and also selects the checkpoint. The official partition differs in subtype coverage, service distributions, and class priors. The comparison measures the generalization gap, but it cannot isolate the contribution of each source of shift.

Minority precision and recall can move in opposite directions, especially when only ten validation U2R rows determine recall. Repetition cannot create new examples. The subtype folds reuse one corpus, vary sharply in support, and were used repeatedly to inspect candidate behavior. The official suite is a single-seed comparison on a previously exposed test set. Claims about unseen networks or operational false-positive rates would require independent data.