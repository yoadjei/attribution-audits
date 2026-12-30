# When does a feature attribution audit need a combinatorial search?

Yaw Osei Adjei and Benjamin Tei Partey

A model update can reverse an attribution without changing its size. This audit asks whether a comparison with continued training still holds for every allowed choice of which feature groups retain their signs. The same choice must apply across runs.

## Check the published data

Download [Attribution_Audit_Data.zip](https://zenodo.org/records/25775804/files/Attribution_Audit_Data.zip?download=1) without unpacking it. With Python 3.12, NumPy and pandas installed, run

```sh
python verify_archive.py Attribution_Audit_Data.zip
```

This checks the archive digest and recalculates all 336 bounds from the stored fit arrays and prediction transitions from the seven pairs of logits. It does not import the solver. The last two cutoffs are exploratory sensitivity checks. Seed indices 0 and 1 correspond to series 1 and 2 in the article.

## Check the repository tables

Use Python 3.12 in a clean environment. From the repository root run

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test_solver.py
python verify.py
```

The checks use the saved tables and sparse release coefficients. Of 336 directional comparisons, 318 have an unsigned counterexample, 14 pass the simpler bound and four pass the chord bound. On 72 graph queries, chord search leaves six unresolved and the simpler search leaves 40.

The two review rules select different pairs in 109 of 10,000 paired resamples. The fixed rule selects its original pair in 5,510. This exercise measures sensitivity to the probe images. The review budget is hypothetical and no deployment decisions were observed.

## Rebuild the analyses

Work in a fresh copy. Some scripts overwrite output tables. [Supplement S2](https://doi.org/10.5281/zenodo.25775804) contains the saved arrays for offline analysis. The repository includes the smaller verification tables and code for rebuilding from the original providers.

* Run `bash independent/replay.sh train` to download the UCI Beijing air quality and smartphone activity data and fit the networks. In S2 omit `train` to use saved fits. Input checksums are in independent/inputs.sha256. The primary comparison uses a margin of 0.01. The reversed cohort analysis is exploratory.
* Run `python screen.py`, `python mixture.py`, `python bench.py`, `python final_times.py`, `python altbench.py` and `bash challenges.sh` in that order. Timing depends on hardware. The graph family deliberately creates conflicting signs.
* For the handwriting check save the [UCI digits archive](https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip) as pen.zip and run `python pen.py`.
* For full image inference install CPU torch 2.8.0, torchvision 0.23.0 and Pillow. Allow at least 6 GB free and run `bash releases/replay.sh`. In S2, enter releases/ and run `python results.py && python sensitivity.py && python stability.py && python check.py` to skip inference.

The image study uses [Imagenette](https://github.com/fastai/imagenette), [TorchVision](https://github.com/pytorch/vision/tree/main/gallery/assets) gallery probes and paired TorchVision weights. External scores come from [timm](https://github.com/huggingface/pytorch-image-models/tree/main/results), restricted to 224 pixel tv and tv2 rows. Upstream files may change. S2 preserves the relevant scores and weight identifiers. Missing scores stay missing. Consult each provider’s terms before downloading. No photographs, model weights or original comments are supplied.
