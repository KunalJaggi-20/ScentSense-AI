# ScentSense AI [![Tests](https://github.com/KunalJaggi-20/ScentSense-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/KunalJaggi-20/ScentSense-AI/actions/workflows/tests.yml)

**[Try the live predictor](https://scentsense-ai.vercel.app/)** · [Training notebook](ScentSense_AI.ipynb) · [Model card](docs/model-card.md) · [Offline download](https://github.com/KunalJaggi-20/ScentSense-AI/releases)

Enter a **SMILES string**, a text description of a molecule’s structure, to get three possible scent notes. A model trained in Python ranks 138 descriptions. Once the page loads, the prediction runs entirely in your browser.

[![Menthol example in ScentSense AI. Mint scores 0.85, herbal 0.55 and floral 0.27. Open the live predictor.](docs/menthol.png)](https://scentsense-ai.vercel.app/)

## Try a molecule

Select an example in the app or paste one of these strings and choose **Predict scent**. Both molecules were held out during training.

| Molecule | SMILES | Ranked predictions |
| --- | --- | --- |
| Menthol | `CC1CCC(C(C)C)C(O)C1` | Mint, herbal, floral |
| Geraniol | `CC(C)=CCCC(C)=CCO` | Floral, sweet, citrus |

For menthol, the dataset lists **mint** and **herbal**. The third prediction, **floral**, is absent from the record. The scores rank the notes. A score of 0.85 doesn’t mean an 85% chance of being correct.

Use **How to read these scores** to compare the predictions with similar molecules. **History** holds up to 20 inputs in the current tab and clears when you reload.

## How well does it work?

On **997 held-out molecules**, the model matched at least one recorded note for **883**. That’s 58 more molecules than the original text-based model matched on the same test.

| Model | First note matched | At least one match in three | Precision at 3 |
| --- | ---: | ---: | ---: |
| SMILES text and nearest neighbors | 64.59% | 82.75% | 49.92% |
| Structural similarity | 70.51% | 87.86% | 56.57% |
| **ScentSense v3** | **72.42%** | **88.57%** | **58.24%** |

Precision at 3 counts each guess separately. For menthol, two of the three guesses matched, so its precision was 2/3. A separate five-fold evaluation across all 4,983 molecules gave a **90.33% top-three hit rate**. It reuses data from model development. The [model card](docs/model-card.md) explains both evaluations and their limits.

## From structure to scent

1. [Parse the SMILES string](scentsense/features.py) into atoms and bonds. The code measures features such as ring sizes, branches and distances between atoms.
2. [Combine three predictions](scentsense/ensemble.py) from kernel ridge regression (40%), neural networks (40%) and decision trees (20%).
3. [Rank the notes in the browser](dist/predictor.js). After each pick, the model slightly lowers the scores of notes often recorded together. The app also shows how many of the 15 closest training examples share each note.

The app accepts one connected molecule at a time and ignores stereochemistry. Different molecules can therefore get identical predictions. It cannot identify a perfume blend or measure scent intensity.

## Run it locally

**For the website**, [download the source ZIP](https://github.com/KunalJaggi-20/ScentSense-AI/archive/refs/heads/main.zip), extract it and open `dist/index.html`. Keep the files in `dist` together. The trained model is included, so no server or Python installation is required.

**For the notebook**, start with Python 3.12 or newer. On macOS or Linux, run the following commands.

```bash
git clone https://github.com/KunalJaggi-20/ScentSense-AI.git
cd ScentSense-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook ScentSense_AI.ipynb
```

Run the notebook in order, then change the example in **step 7**. The first run reads the [OpenPOM dataset](https://github.com/BioMachineLearning/openpom) online if the CSV is missing. The project uses its labeled data and trains its own models.

[Reproduce the evaluation](docs/model-card.md#reproduce-the-results) · [Run tests and contribute](CONTRIBUTING.md) · [Report a problem](https://github.com/KunalJaggi-20/ScentSense-AI/issues/new/choose)

Built by [Kunal Jaggi](https://github.com/KunalJaggi-20).
