# ScentSense AI

Enter a **SMILES string** for one molecule to predict three possible scent notes. Version 2 reads the connections between atoms and uses kernel ridge regression to score 138 smell descriptions. The website runs offline.

## Try the predictor

Download or clone the project and open [dist/index.html](dist/index.html) in a modern browser. Keep the other files in `dist` alongside it. No Python installation or server is needed to use the website.

- Select **Menthol**, **Vanillin**, **Limonene** or **Geraniol**, or enter a SMILES code and select **Predict scent**.
- Select **How to read these scores** to compare the predictions with the recorded labels of the 15 closest training examples.
- **History** keeps up to 20 distinct inputs in the current tab. Reloading, closing the page or clearing the history removes them.

For example, enter `CC1CCC(C(C)C)C(O)C1` for menthol. The model returns **mint**, **herbal** and **floral**. The dataset lists mint and herbal. It does not list floral for this molecule.

## How the model works

The [structure parser](scentsense/features.py) turns the code into a graph of atoms and bonds. For instance, `CCO` and `OCC` produce the same graph fingerprint even though the characters appear in a different order.

```mermaid
flowchart TD
    A["SMILES string"] --> B["Atom and bond graph"]
    B --> C["Atom neighborhoods"]
    B --> D["Bond paths"]
    B --> E["Atom pair distances"]
    B --> F["Whole molecule features"]
    C --> G["Average structural similarity"]
    D --> G
    E --> G
    F --> G
    G --> H["Kernel ridge regression"]
    H --> I["Three highest scoring notes"]
```

The [Python model](scentsense/model.py) compares the query to each of 3,986 training molecules. It averages four measures of similarity with equal weights.

| View | Features | Similarity |
| --- | --- | --- |
| Atom neighborhoods | Counts of patterns out to two bonds from each atom | Tanimoto on square-root counts |
| Bond paths | Counts of simple paths one to six bonds long | Sum of minimum counts divided by sum of maximum counts |
| Atom pairs | Presence of atom types at each shortest-path distance | Jaccard |
| Whole molecule | 21 features including atom counts, branching, graph diameter and ring information | Gaussian kernel on scaled features |

The model learns a coefficient for each training example and smell label. It fits all labels together with regularization set to 0.6, after subtracting each label’s training frequency. At prediction time it combines the similarities with those coefficients and adds back the label frequencies.

Scores rank the labels. They can exceed 1 and do not represent probabilities or scent intensities. The 15 closest molecules are shown for context only. The original model used a weighted vote from 15 neighbors based on character TF-IDF.

## Measured performance

The original and new models use the **same 997 held-out rows** of the OpenPOM dataset. The split is random, with 20% reserved for testing and seed 42. The label text and recorded tags of the test molecules are excluded from training.

| Method | First guess correct | At least one correct in top 3 | Correct individual guesses |
| --- | ---: | ---: | ---: |
| Original text neighbors | 64.6% | 82.7% (825/997) | 49.9% (1,493/2,991) |
| Structure + kernel ridge | **70.5%** | **87.9% (876/997)** | **56.6% (1,692/2,991)** |

The model got at least one label right for **51 more molecules** and made **199 more correct individual guesses**. A hit means one or more of the three notes was recorded. Precision at 3 counts each of the three guesses individually. Some molecules improved and others regressed. For example, the original third guess for menthol was cooling, which did match.

The test includes 28 disconnected records such as salts to preserve the original comparison. On the **969 connected test structures** accepted by the website, the hit rate increased from 82.9% to 88.0% and precision at 3 increased from 50.6% to 57.4%. The [cross-runtime check](tests/check_browser.py) compares all 969 predictions and neighbor counts against Python.

During development, five-fold validation on the 3,986 training rows gave 83.5% and 89.2% hit rates for the original and new models respectively. Precision at 3 was 49.1% and 56.1%. The validation folds shuffle with seed 19 and refit shared features and weights on each fold. Model settings were chosen on training data. The benchmark has been used before. It is not an independent external evaluation.

## Run the notebook

Open the project root in your editor and keep the [scentsense](scentsense) package beside [ScentSense_AI.ipynb](ScentSense_AI.ipynb). The notebook includes training, validation, test results and an editable prediction in **step 7**.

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

The first command prints five-fold validation, held-out metrics and paired bootstrap intervals for the improvement. The second refits on the training rows and exports numerical data to the website. The third creates a single HTML file for offline use.

```bash
python -m scentsense.evaluation
python tools/export_model.py
python tools/preview.py
```

The browser uses [structure.js](dist/structure.js) and [predictor.js](dist/predictor.js). It stores the fitted coefficients as 32-bit floats. To run the tests, use Python and Node.js 20 or newer.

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
