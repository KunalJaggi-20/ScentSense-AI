# Contributing to ScentSense AI

Start with the [live predictor](https://scentsense-ai.vercel.app/) or open `dist/index.html` in your browser. The site includes the trained model and works offline.

## Find the relevant code

| To change | Start here |
| --- | --- |
| SMILES parsing and molecular features | [Python](scentsense/features.py) and [JavaScript](dist/structure.js) |
| Similarity, training and ranking | [Kernel model](scentsense/model.py) and [ensemble](scentsense/ensemble.py) |
| Website layout and interactions | [HTML](dist/index.html), [CSS](dist/styles.css) and [UI logic](dist/app.js) |
| Browser inference and export | [Predictor](dist/predictor.js) and [export script](tools/export_model.py) |
| Metrics or test splits | [Evaluation](scentsense/evaluation.py) and [model card](docs/model-card.md) |

## Run the checks

Use the [Python setup](README.md#run-it-locally) and Node.js 20 or newer. Run from the repository root. These tests use small examples and the committed browser export, so they work without the training CSV.

```bash
python -m unittest discover -s tests
node --test tests/predictor.test.js
```

To try the single-file build, run `python tools/preview.py` and open `ScentSense-Preview.html`. Check the menthol and geraniol examples, an invalid input such as `C1CC`, and the **Model details** dialog. The generated preview is ignored by Git.

## If you change the model

Save the [OpenPOM CSV](https://raw.githubusercontent.com/ARY2260/openpom/main/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv) in the repository root under its original filename. The export and comparison scripts need this local file.

```bash
python -m scentsense.evaluation --all-folds > evaluation.json
python tools/export_model.py
python tests/check_browser.py
```

The export replaces `dist/model-data.js`. It contains learned weights and compact tree data. Regenerate it from Python instead of editing it by hand. The last command compares the JavaScript and Python predictions, scores, warnings and neighbor counts for all 969 connected test molecules.

Keep training and test rows separate. Compare against the same baseline and describe any changes to the split, the label set or the ranking rule. If results change, update the [saved benchmark](docs/benchmark.json), notebook output, test examples and reported metrics together.

## Reporting a problem or opening a pull request

- Use the [issue form](https://github.com/KunalJaggi-20/ScentSense-AI/issues/new/choose) and include a public example that reproduces the behavior. Keep confidential molecular structures and private data out of public reports.
- For a prediction disagreement, include the expected notes and a reference if available. A dataset can omit a note even when people perceive it.
- For a pull request, describe the change and which checks you ran. A before-and-after image helps for interface changes.
