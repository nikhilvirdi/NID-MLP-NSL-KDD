## Network Intrusion Detection MLP

This PyTorch project classifies NSL-KDD network connections as normal traffic or one of four attack families. The notebooks trace its development from training and regularizing a small multilayer perceptron to measuring its performance under a changed attack mix.

### Stack

| Purpose | Tools |
| --- | --- |
| Model training | PyTorch |
| Notebook development | Jupyter, originally Google Colab |
| Data preparation and metrics | pandas, NumPy, scikit-learn |
| Visualization | Matplotlib, Seaborn |

### Dataset

NSL-KDD contains 125,973 training records and 22,544 official test records. Each row describes a connection using 41 features, including `protocol_type`, `service`, and `flag`. The official split contains 17 attack subtypes absent from training. [NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html)

### Problem framing

The classifier predicts one of five families: normal, denial of service (DoS), Probe, remote to local (R2L), and user to root (U2R). Family labels let the classifier make a correct prediction even for a subtype absent from fitting.

### Notebooks

Two notebooks document the progression to the final preset.

- [Initial MLP](notebooks/network_intrusion_detection_mlp_initial.ipynb) trains the fixed ten-epoch reference.
- [Enhanced and Lower-LR MLP](notebooks/network_intrusion_detection_mlp_enhanced.ipynb) documents BatchNorm, dropout, weight decay, and validation-based early stopping. Its default run uses the final lower learning rate.

Each notebook uses the same pipeline.

1. Read KDDTrain+ and split the rows into fitting and validation partitions.
2. Explore the fitting rows, map attack labels to families, and fit scaling and one-hot encoding on the fitting partition.
3. Repeat U2R fitting rows and train the selected preset.
4. Report validation loss, per-class metrics, and confusion matrices. Present archived test results separately.

### Official benchmark results

Lower-LR MLP is the primary model going forward. The table reports five-class results from the approved KDDTest+ run. Unseen recall is the fraction of rows with an unseen raw subtype that received the correct family label.

| Model | Accuracy | Macro F1 | Unseen recall |
| --- | --- | --- | --- |
| Lower-LR MLP | 78.9611% | 0.6295 | 38.00% |
| Initial MLP | 75.3682% | 0.5996 | 20.08% |
| Enhanced MLP | 78.4466% | 0.5568 | 36.24% |

<a id="corrected-validation-baseline"></a><a id="random-forest-and-xgboost-validation-baselines"></a><a id="enhanced-mlp-class-weighting-experiment"></a><a id="enhanced-mlp-minority-oversampling-experiment"></a><a id="historical-test-results-previously-exposed"></a>

Full experimental history, rejected techniques, and benchmark methodology are in [RESEARCH.md](RESEARCH.md).

### Running it

Use Python 3.12 and place the full `KDDTrain+.txt` in the repository root. Train the primary preset into a separate directory to keep the published artifacts intact. [Dataset files](https://github.com/jmnwong/NSL-KDD-Dataset)

```console
python -m pip install -r requirements.txt
python train.py KDDTrain+.txt --model lower-lr --artifact-dir runs/lower-lr
```

The published inference bundle is in `artifacts/`. Run the notebooks from a Jupyter-compatible editor with a Python kernel that uses the same environment.

- `model.pth` contains the Lower-LR checkpoint.
- `scaler.pkl` supplies the fitted numeric transform.
- `onehot_columns.json` records the categorical vocabulary and column order.
- `label_map.json` maps output indices to class names.

With a DataFrame named `raw_rows` containing the 41 input fields, load the trusted published bundle and predict labels.

```python
from evaluation import load_artifacts, predict_labels

model, scaler, encoder, classes = load_artifacts("artifacts")
labels = predict_labels(raw_rows, model, scaler, encoder, classes)
```