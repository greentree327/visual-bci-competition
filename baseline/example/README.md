# Conditional DDPM Example for Chinese Character Image Reconstruction

## Run on the Official Dataset

Follow the [dataset setup instructions](../README.md#official-dataset). From the repository root, run the following commands. If you keep the dataset elsewhere, set `--data` to the directory that directly contains `catalog.json`.

```bash
python -m pip install -r example/requirements.txt
python -m example.train --data data --output runs_full --epochs 10
python -m example.predict --data data --checkpoints runs_full --output submission
```

Training runs for 10 epochs by default and saves checkpoints under `runs_full/`. Prediction loads those checkpoints and generates one 64×64 grayscale PNG per test sample.

Prediction produces `submission/` and `submission.zip`.

Participants can modify the example model or use their own.
