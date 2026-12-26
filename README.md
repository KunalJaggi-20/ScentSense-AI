# ScentSense AI

Enter a **SMILES string** for one molecule to predict three possible scent notes. Version 3 combines molecular similarity, neural networks and decision trees to rank 138 descriptions. The website runs offline.

## Try the predictor

Download or clone the project and open [dist/index.html](dist/index.html) in a modern browser. Keep the other files in `dist` alongside it. No Python installation or server is needed to use the website.

- Select **Menthol**, **Vanillin**, **Limonene** or **Geraniol**, or enter a SMILES code and select **Predict scent**.
- Select **How to read these scores** to compare the predictions with the recorded labels of the 15 closest training examples.
- **History** keeps up to 20 distinct inputs in the current tab. Reloading, closing the page or clearing the history removes them.

For example, enter `CC1CCC(C(C)C)C(O)C1` for menthol. The model returns **mint**, **herbal** and **floral**. The dataset lists mint and herbal. It does not list floral for this molecule.

## How the model works

The [structure parser](scentsense/features.py) turns the code into a graph of atoms and bonds. For example, `CCO` and `OCC` produce the same fingerprint even though their letters appear in a different order.

```mermaid
flowchart TD
    A["One SMILES string"] --> B["Atoms and bonds"]
    B --> C["Four similarity measures"]
    B --> D["Pattern counts and 85 measurements"]
    C --> E["Kernel ridge regression"]
    D --> F["Neural networks"]
    D --> G["Decision trees"]
    E -->|"40%"| H["Combine 138 note scores"]
    F -->|"40%"| H
    G -->|"20%"| H
    H --> I["Choose three notes"]
```

The [combined model](scentsense/ensemble.py) uses three methods.

| Method | How it scores a molecule |
| --- | --- |
| [Kernel ridge regression](scentsense/model.py) | Compare the input with all 3,986 training molecules. Average four similarities based on local atom patterns, paths of up to six bonds, atom pair distances and 21 properties of the graph. Learn coefficients for each scent with regularization of 0.6. |
| Neural networks | Average six networks with two layers of 128 hidden units. They use 85 graph measurements, including ring sizes and branch counts, plus common patterns such as carbon and oxygen atoms joined by a particular path. |
| Decision trees | Average 96 Extra Trees and 96 Random Forest trees. Each tree groups examples by asking questions about their structure and reports how often each note occurs in the selected group. |

Molecules with very few recorded labels would otherwise contribute less to training. The kernel scales each label vector by the square root of five divided by the number of recorded notes. Three of the neural networks apply a milder adjustment to the training loss. The other three networks and the tree models use the original labels.

ScentSense picks the highest-scoring note first. It then gives a small discount to notes often recorded alongside the chosen one and repeats the process for the third pick. This uses label overlap measured on the training examples. The scores can exceed 1 and indicate rank, without measuring probability or intensity. The 15 nearest examples give context in the interface.

## Measured performance

**The original test gives an 88.57% top-three hit rate.** A molecule counts as a hit if at least one of the three predictions appears in its recorded labels. Precision at 3 counts each prediction separately. The first-guess column counts only the top prediction.

All three versions use the same 997 test molecules from OpenPOM. We reserved 20% at random with seed 42 and trained on the other 3,986 molecules. The website uses this split.

| Model | First guess correct | At least one match in three | Precision at 3 |
| --- | ---: | ---: | ---: |
| V1 · SMILES text and 15 neighbors | 64.59% | 82.75% (825/997) | 49.92% (1,493/2,991) |
| V2 · Structural similarity | 70.51% | 87.86% (876/997) | 56.57% (1,692/2,991) |
| V3 · Combined model | **72.42%** | **88.57% (883/997)** | **58.24% (1,742/2,991)** |

Compared with V2, the first guess matched for 19 more molecules and the three guesses produced 50 more individual matches. The top-three hit count rose by seven. Reaching 90% requires 898 hits, 15 more than V3 achieved. The paired 95% bootstrap interval for the change in hit rate spans −0.30 to +1.71 percentage points, so the seven extra hits alone leave uncertainty about the size of the improvement.

The original test includes 28 disconnected records such as salts. On the **969 connected structures** accepted by the website, V3 had 859 hits (88.65%) and 1,718 correct guesses (59.10%). The [browser check](tests/check_browser.py) compares all 969 results, scores and neighbor counts with Python.

### Why the percentage varies

We chose the settings using five-fold validation on the **3,986 training rows only**, with shuffle seed 19. We fitted the vocabulary, scaling, label overlap and weights separately in each fold. The top-three hit rates were 83.52% for V1, 89.16% for V2 and 90.72% for V3.

We then fixed the settings and ran a second check across all **4,983 molecules**. The first group is exactly the original test set. Each of the other groups also gets a model trained on the remaining four groups. Every molecule contributes one prediction made while it was left out.

| Test group | V2 hit rate | V3 hit rate | V3 hits |
| --- | ---: | ---: | ---: |
| 1 · Original test | 87.86% | 88.57% | 883/997 |
| 2 | 90.17% | 90.97% | 907/997 |
| 3 | 91.37% | 92.88% | 926/997 |
| 4 | 88.25% | 89.86% | 895/996 |
| 5 | 88.05% | 89.36% | 890/996 |
| **Combined** | **89.14%** | **90.33%** | **4,501/4,983** |

This broader result is an internal comparison. Some rows contributed to earlier model selection and the original test set has been used to evaluate earlier versions. Performance on a completely new collection of molecules remains unknown. See the [saved evaluation](docs/benchmark.json) for exact counts and intervals.

## Run the notebook

Open the project root in your editor and keep the [scentsense](scentsense) and [docs](docs) folders beside [ScentSense_AI.ipynb](ScentSense_AI.ipynb). The notebook includes training, validation, test results and an editable prediction in **step 7**.

With the existing Anaconda installation on macOS, run either of these from the project root.

```bash
/opt/anaconda3/bin/jupyter-notebook ScentSense_AI.ipynb
```

For an interactive terminal session, run the following.

```bash
/opt/anaconda3/bin/ipython -i ScentSense_AI.ipynb
```

At the IPython prompt, try these calls.

```python
predict_smell('CC1CCC(C(C)C)C(O)C1')
predict_smell('CC(C)Oc1cc(C=O)ccc1O', show_scores=True)
```

For a fresh Python 3.12+ environment on macOS or Linux, use the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook ScentSense_AI.ipynb
```

### Dataset

The notebook uses a local copy of `curated_GS_LF_merged_4983.csv` when available. Otherwise it reads the [OpenPOM CSV](https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv) online. To work offline, regenerate the export or run the parity test, download the CSV into the project root. Git ignores the local CSV.

### Reproduce the results and update the website

The notebook reads the two five-fold reports from the saved evaluation unless you set `rerun_folds = True`. It always trains the website model and scores the 997 test molecules.

The first command recomputes the full report, including the paired bootstrap intervals for V3 versus V2. Omit `--all-folds` to skip the second five-group check. The second command refits the website model and exports its numerical data. The third creates a standalone offline HTML file.

```bash
python -m scentsense.evaluation --all-folds
python tools/export_model.py
python tools/preview.py
```

The browser uses [structure.js](dist/structure.js) and [predictor.js](dist/predictor.js). It stores learned weights as 32-bit floats and uses training row indices to reconstruct the values at tree leaves. The standalone preview is about 22 MB.

The saved results used NumPy 2.4.6, SciPy 1.18.0 and scikit-learn 1.9.0. Retraining with different versions or CPU math libraries may produce small differences. For the browser comparison, regenerate the export and run the check in the same environment. Use Python and Node.js 20 or newer for the tests.

```bash
python -m unittest discover -s tests
node --test tests/predictor.test.js
python tests/check_browser.py
```

## Limits

- Inputs must be a single connected structure with at least two atoms and at most 512 characters. The parser handles a subset of SMILES, catches common mistakes and does not guarantee chemical validity.
- The model ignores stereochemistry and does not standardize every equivalent SMILES representation. Related molecules can appear in both training and testing. New chemical families can be harder to predict.
- A warning appears if the closest training similarity falls below the fifth percentile of training molecules’ best non-self similarities. This flags unusual inputs without changing their scores.
- Inputs matching a training fingerprint are marked. Avoid using them as evidence of performance on unseen structures.
- The artwork illustrates scents. The website cannot sample the air, look up chemical names or predict the smell of mixtures.

## References

- [OpenPOM project and dataset](https://github.com/BioMachineLearning/openpom)
- [DeepChem tutorial on odor prediction](https://deepchem.io/tutorials/predict-multi-label-odor-descriptors-using-openpom/)
- [Lee et al., A principal odor map unifies diverse tasks in olfactory perception, Science, 2023](https://doi.org/10.1126/science.ade4401)
- [Original text-neighbor model walkthrough](docs/ScentSense_Explained.png)

The metrics above describe this project’s own models on the OpenPOM dataset.
