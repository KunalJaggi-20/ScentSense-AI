# ScentSense AI model card

[Live predictor](https://scentsense-ai.vercel.app/) · [Notebook](../ScentSense_AI.ipynb) · [Evaluation data](benchmark.json) · [Project overview](../README.md)

**Version 3** ranks 138 scent descriptions from the structure of a single molecule. Its intended use is to explore the relationship between structure and reported odor. The output describes possible notes. It cannot identify an airborne chemical, assess safety or predict how a perfume blend smells.

## Reading a result

A SMILES string describes a molecule using text. The browser shows the three highest-ranked notes, their scores and a count of how often each note occurs among the 15 closest training structures.

For example, menthol (`CC1CCC(C(C)C)C(O)C1`) was in the test set. The model saw only the structure when making this prediction.

| Rank | Note | Score | Nearby examples with that label | Recorded for menthol |
| ---: | --- | ---: | ---: | --- |
| 1 | Mint | 0.85 | 10 of 15 | Yes |
| 2 | Herbal | 0.55 | 7 of 15 | Yes |
| 3 | Floral | 0.27 | 8 of 15 | No |

Herbal ranks above floral even though more nearby molecules carry the floral label. The neighbor counts give context, while the ensemble determines the ranking. Scores can exceed 1 and have no calibrated probability or intensity interpretation.

For this one example, the first guess matches, the top three contain a match, and precision at 3 is 2/3. An absent label means the record does not list the note. It does not rule out that someone might perceive it.

## Data and training

The [OpenPOM project](https://github.com/BioMachineLearning/openpom) distributes the [curated GoodScents and Leffingwell CSV](https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv). It has 4,983 rows, each with a non-stereo SMILES string, a description and 138 binary labels. ScentSense uses the structure as input and the labels as training targets. The descriptive text is excluded. ScentSense trains its own ensemble and uses no pretrained OpenPOM model weights.

```mermaid
flowchart TD
    A["SMILES input"] --> B["Atoms and bonds"]
    B --> C["Similarity to training structures"]
    B --> D["Pattern counts and 85 graph measurements"]
    C --> E["Kernel ridge regression"]
    D --> F["Six neural networks"]
    D --> G["Two tree ensembles"]
    E -->|"40%"| H["Scores for 138 notes"]
    F -->|"40%"| H
    G -->|"20%"| H
    H --> I["Select three notes with overlap adjustment"]
    C --> J["15 nearest examples"]
    I --> K["Scent profile"]
    J --> K
```

- **Structural similarity.** [Kernel ridge regression](../scentsense/model.py) averages four measures of similarity across atom neighborhoods, paths up to six bonds, atom pairs and 21 whole-molecule properties. It learns coefficients for the 3,986 training examples with regularization set to 0.6.
- **Neural networks.** Six networks each have two hidden layers of 128 units. They learn from two sets of frequent structural patterns and the same 85 measurements of ring sizes, branching and atom distances. Three seeds are used for each set.
- **Trees.** A random forest and an Extra Trees model each average 96 trees trained on common patterns and graph measurements.
- **Ranking.** To give examples with few labels more influence, the kernel rescales each target vector by `sqrt(5 / label_count)`. Three of the networks apply a milder adjustment to their loss. After selecting each of the first two notes, the [ensemble](../scentsense/ensemble.py) gives a small discount to remaining notes that often occur with the chosen one in training.

## Evaluation

The [evaluation code](../scentsense/evaluation.py) uses the same 80/20 random split with seed 42 for all three versions. The browser model was trained on the 3,986 training rows only. The table counts matches on all 997 test rows.

| Version | First note correct | At least one match in three | Correct notes out of 2,991 |
| --- | ---: | ---: | ---: |
| V1 · Text and nearest neighbors | 644 (64.59%) | 825 (82.75%) | 1,493 (49.92%) |
| V2 · Kernel ridge regression | 703 (70.51%) | 876 (87.86%) | 1,692 (56.57%) |
| V3 · Ensemble | **722 (72.42%)** | **883 (88.57%)** | **1,742 (58.24%)** |

The test contains 28 disconnected records to preserve the original comparison. On the 969 connected structures accepted by the browser, V3 matched at least one note for 859 (88.65%) and matched 1,718 of 2,907 individual guesses (59.10%).

**Uncertainty.** We resampled test molecules in pairs across V2 and V3, keeping each set of three notes together. Across 5,000 bootstrap samples, the 95% interval for the change in top-three hit rate was −0.30 to +1.71 percentage points. The seven additional hits on this test leave the size of the gain uncertain. The corresponding interval for first-note accuracy was +0.40 to +3.41 points.

### Why the five-fold result differs

Development used five-fold validation on the **training rows only**, with shuffle seed 19. Each fold fitted its own vocabulary, feature scaling, label overlap and model weights. The top-three hit rates were 83.52% for V1, 89.16% for V2 and 90.72% for V3. These results helped select the model.

With the settings fixed, we also split **all 4,983 rows** into five groups. A fresh model trained on the other four groups predicted each group's notes. The first group keeps the original test set and training order.

| Group | V2 hit rate | V3 hit rate | V3 hits |
| --- | ---: | ---: | ---: |
| 1 · Original test | 87.86% | 88.57% | 883/997 |
| 2 | 90.17% | 90.97% | 907/997 |
| 3 | 91.37% | 92.88% | 926/997 |
| 4 | 88.25% | 89.86% | 895/996 |
| 5 | 88.05% | 89.36% | 890/996 |
| **Combined** | **89.14%** | **90.33%** | **4,501/4,983** |

The combined rate is an internal comparison. Some of these molecules informed earlier model selection. Related structures can appear on both sides of a random split, so performance on unfamiliar chemical families remains uncertain.

## Input limits and warnings

- The [parser](../scentsense/features.py) handles a subset of SMILES, with a limit of 512 characters and at least two connected atoms. Its checks catch common errors but cannot guarantee chemical validity.
- The model ignores stereochemistry. For example, `C/C=C/C` and `C/C=C\C` produce the same representation. Some equivalent ways of writing a molecule can produce different fingerprints.
- A **training match** indicates a matching fingerprint. Use held-out examples to estimate generalization.
- A **low similarity warning** appears when the nearest match falls below the fifth percentile of training molecules’ best non-self similarities. This warning leaves the scores unchanged.

## Reproduce the results

Follow the [Python setup](../README.md#run-it-locally) and run from the repository root. The CSV loads online when missing. For a local copy, save it as `curated_GS_LF_merged_4983.csv` in that directory.

```bash
python -m scentsense.evaluation --all-folds > evaluation.json
```

Compare the output with [benchmark.json](benchmark.json). Omit `--all-folds` to skip the second five-group comparison. The notebook recomputes the original test and loads the saved fold results by default. Set `rerun_folds = True` in step 4 to run both fold checks.

The saved evaluation used NumPy 2.4.6, SciPy 1.18.0 and scikit-learn 1.9.0. Library versions and CPU math implementations can affect retraining. The [contributor guide](../CONTRIBUTING.md) covers export and verification against the browser implementation.

## Further reading

- [OpenPOM data preparation and model tutorial](https://deepchem.io/tutorials/predict-multi-label-odor-descriptors-using-openpom/)
- [Lee et al., A principal odor map unifies diverse tasks in olfactory perception, Science (2023)](https://pubmed.ncbi.nlm.nih.gov/37651511/)
- [Historical walkthrough of the V1 text model](ScentSense_Explained.png)
