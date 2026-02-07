# Colab RNA Baseline

This folder contains a minimal Colab-friendly baseline for the Stanford RNA 3D Folding competitions.

- `colab_rna_baseline.py`: baseline script that reads `test_sequences.csv` and writes `submission.csv`.
- `sample_test_sequences.csv`: small example you can use to test the script locally.

Quick run (in Colab or locally):

```bash
# install minimal deps
pip install pandas numpy

# run (if you uploaded test_sequences.csv, it will be used; otherwise the sample file will be used)
python colab_rna_baseline.py --input test_sequences.csv --output submission.csv
```

To extend:
- Replace the placeholder helix generator with template retrieval logic.
- Add ML-based refinement (RibonanzaNet or e3nn/SE3-Transformer) as a second stage.
- Produce diverse candidates by varying templates, seeds, or refinement checkpoints.
