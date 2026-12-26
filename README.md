# ScentSense AI

Predict three possible smell descriptions for a single molecule from its **SMILES** string, a text representation of its chemical structure. The notebook runs on a CPU. It compares character patterns in molecular codes and uses the smell labels of similar examples.

For the held-out menthol example, the notebook predicts **mint**, **herbal** and **cooling**. All three appear in the recorded labels for this example.

## Run the notebook

Open the project folder in an editor such as Antigravity IDE. Use its terminal to run the commands below from the folder containing `ScentSense_AI.ipynb`. GitHub displays a preview of the notebook. Run it locally to change the input.

### Existing Anaconda environment on macOS

If Anaconda is installed at `/opt/anaconda3` and includes the packages in [requirements.txt](requirements.txt), run the notebook interactively with this command.

```bash
/opt/anaconda3/bin/ipython -i ScentSense_AI.ipynb
```

When you see the `In [1]:` prompt, try the two lines below. Each call returns a list of predicted labels.

```python
predict_smell('CC1CCC(C(C)C)C(O)C1')
predict_smell('CC(C)Oc1cc(C=O)ccc1O')
```

The first example should return `['mint', 'herbal', 'cooling']`. The second should return `['vanilla', 'sweet', 'creamy']`. Only vanilla matches the recorded labels for the second example. Type `exit` to return to the terminal.

To work through the code one cell at a time, use this command in the terminal.

```bash
/opt/anaconda3/bin/jupyter-notebook ScentSense_AI.ipynb
```

In the browser, select **Run → Run All Cells**. In step 7, replace the text between the quotes with a valid SMILES string and press **Shift + Enter**. Save your changes. Use one editor at a time for the same notebook.

### Fresh setup on macOS or Linux

With Python 3.12 or newer, create an isolated environment in the project folder and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook ScentSense_AI.ipynb
```

For the terminal version, run `python -m IPython -i ScentSense_AI.ipynb` in the activated environment.

### Dataset

The notebook looks for a local copy of `curated_GS_LF_merged_4983.csv` before reading the [OpenPOM CSV](https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv) online. A fresh clone needs internet access for this step. For offline use, download the CSV and place it beside the notebook. Git ignores the local dataset.

## How the prediction works

1. pandas loads 4,983 examples with 138 possible smell labels. A repeatable split reserves 997 examples for testing.
2. A TF-IDF vectorizer learns two- to five-character patterns from the 3,986 training strings. It uses the same encoding for each query.
3. A scikit-learn nearest-neighbour model compares the encoded query with the training rows using cosine similarity. The 15 closest examples vote for their labels. Closer examples carry more weight.
4. NumPy ranks the scores and returns the top three labels.

## Test results

On the random 80/20 split with seed 42, the model found at least one recorded label for **825 of 997** test molecules. Always guessing the three most frequent training labels yielded 626 hits.

| Method | Hit rate at 3 | Precision at 3 |
| --- | ---: | ---: |
| Most frequent labels | 62.8% | 32.3% |
| Weighted nearest neighbours | 82.7% | 49.9% |

Hit rate measures how often at least one of the three guesses matched. Precision measures the fraction of all guesses that matched. A label can be missing from the source data. The weighted scores rank labels and do not measure odour intensity.

To inspect errors, run the notebook and change `example` in step 5. Try `252` for three matches, `6` for a partial match or `0` for a miss.

## Limits

The model works with SMILES text for individual molecules. It cannot look up a chemical name, check chemical validity or sense the air. Different text representations of the same molecule can lead to different results. The random split may put closely related molecules in both sets. A stronger evaluation would hold out entire chemical families.

## Walkthrough

![The menthol example shows how a SMILES query becomes three smell predictions.](docs/ScentSense_Explained.png)

## References

- [OpenPOM project and dataset](https://github.com/BioMachineLearning/openpom)
- [DeepChem tutorial on odour prediction](https://deepchem.io/tutorials/predict-multi-label-odor-descriptors-using-openpom/)
- [Lee et al., A principal odor map unifies diverse tasks in olfactory perception, Science, 2023](https://doi.org/10.1126/science.ade4401)

This project uses the OpenPOM dataset with a separate nearest-neighbour baseline. The reported metrics belong to this notebook.
