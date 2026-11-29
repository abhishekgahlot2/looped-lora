# Looping Pretrained Transformers with LoRA Does Not Help Hard Reasoning

This repository holds the code, configs and per-item results for the paper in [paper/looped-lora.pdf](paper/looped-lora.pdf).
The [extended version](paper/looped-lora-extended.pdf) adds the full appendix.

We compare a LoRA loop, which runs a block of layers 2 to 4 times, with two controls. The twin is a one-pass adapter on
the same block, and the all-layer adapter spreads the same number of trainable parameters over every layer. All three see
the same training data for the same number of updates.

On Qwen3.5 0.8B, 4B and 9B, the loop beats its twin by 1.2 to 3.1 points on a sealed grade-school test. Against the
all-layer adapter, its only gain with an interval above zero is 1.2 points at 0.8B. A redesigned 9B loop scores 54.8%
against 53.2% for a tuned all-layer adapter on the same test, a gain of 1.6 points that is positive on all eight seeds.

The hard tests are AIME 2026, HMMT February 2026, GPQA Diamond, IFBench and LiveCodeBench v6, answered in thinking mode.
At 9B the redesigned loop averages 73.8% on them, against 74.6% for the all-layer adapter. At Qwen3.8-27B the two
adapters' averages over AIME and GPQA differ by 0.09 points. No single hard test has an interval that excludes zero in
the loop's favor.

## Install

The code needs Python 3.12. The reported runs used one H100 80 GB per job, with the versions pinned in `pyproject.toml`.

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
pip install -e ".[test]"
```

## Reproduce the paper from the shipped results

`results/` holds the per-item correctness (`{item id: 0/1}`) and validity flags of every run, with no question or reply
text. Table and appendix numbers follow the extended version, and Tables 1-6 and Figures 1-5 are the same in both.

| Paper | Command |
|---|---|
| Table 1 (arms and trainable parameters) | `python scripts/analyze.py --table arms` |
| Table 2 and Figure 3 (main comparisons) | `python scripts/analyze.py --table main` |
| Table 3 and Figure 4 (redesigned loop, grade-school) | stored in `results/redesigned_loop/`, one file per comparison |
| Tables 4-5, Figure 5, Section 4.6, Appendices I, J, M and V (hard tests) | `python analysis/hard_tests.py` |
| Section 4.2 (the twin's adapter run in the loop) | `python scripts/analyze.py --table factorial` |
| Section 4.2 (majority vote) | `python scripts/analyze.py --table vote` |
| Other numbers in Sections 4.2-4.4 and Appendices C-E | `python scripts/analyze.py --table text` |
| Appendix B (pass counts from the dev data) | `python scripts/analyze.py --table picks` |
| Figure 6 (accuracy by number of passes) | `python scripts/analyze.py --table passes` |
| Table 7 (4B loop variants) | `python scripts/analyze.py --table variants` |
| Appendix F (HARP and MATH-500 after training on competition problems) | `python scripts/analyze.py --table competition` |
| Table 8, Appendix G and the GSM8K-Platinum numbers | `python scripts/analyze.py --table transfer` |
| Appendix R (reply validity) | `python scripts/analyze.py --table validity` |
| Appendix U (per-seed results) | `python scripts/analyze.py --table seeds` |

If the package is not installed, put `PYTHONPATH=src` in front of each command. The grade-school tables use a two-level
bootstrap with 100,000 draws and take about 27 minutes together on a laptop CPU. The hard-test point estimates, counts and
sign tests match the paper exactly, and the bootstrap intervals agree with it to within about 0.3 points. Figure 2 and
Appendix P cover early tests with repeated training data, which are not part of `results/`.

## Train and evaluate

Each experiment is one config in `configs/`, which pins the model and its revision, the data, the arms, the seeds and the
pass counts. The data files are not in this repository, and every script checks the sha256 pinned in the config.

```bash
python scripts/train.py --config configs/qwen3.5-9b.json --arm loop8 --seed 4 --data train.jsonl --out runs/qwen3.5-9b/loop8/s4
python scripts/evaluate.py --checkpoint runs/qwen3.5-9b/loop8/s4/final.pt --split test --data test.jsonl
python scripts/analyze.py --results runs --table main   # runs/ needs families.json: {id: family} of the test file
```

The redesigned loop and the hard tests have their own scripts under `redesigned_loop/`, and each file's docstring gives its
command.

## Layout

| Path | Contents |
|---|---|
| `src/looped_lora/` | Adapters, the three arms, pinned model loading, data plan, trainer, generation, strict answer parsers and statistics. |
| `configs/` | One JSON per experiment. `benchmarks.json` pins the public benchmarks and their overlap exclusions. |
| `scripts/` | `train.py`, `evaluate.py` and `analyze.py`. |
| `redesigned_loop/grade_school/` | The redesigned loop on grade-school math. `initial_design/` trains at learning rate 1e-4. `redesign/` trains at 2e-4 and also covers the three-epoch run. |
| `redesigned_loop/hard_tests_9b/` | Qwen3.5-9B hard tests. `first_engine/` has the training data, the trainer and the first inference engine. `fast_engine/` is a continuous-batching engine with speculative decoding that keeps the sampling distribution. |
| `redesigned_loop/hard_tests_27b/` | The Qwen3.8-27B loop, decoder and trainer. |
| `graders/` | `primary/` holds our graders: `grade_v1.py` for 27B, `grade_v2.py` for 9B and `grade_v3.py` for 9B IFBench. Their sha256 prefixes are in Appendix T. `second/` holds the second graders and their Dockerfile. |
| `analysis/hard_tests.py` | Every hard-test number, from the grade files in `results/hard_tests/`. |
| `results/` | Correctness and validity flags for each run. `hard_tests/` has the per-reply grades. `redesigned_loop/` has the grade-school comparisons. `pass_picks/` has the pass counts chosen on development data. |
| `tests/` | CPU tests on tiny random models and on the shipped results. Run `python -m pytest`. Tests that need local data are skipped. |
| `paper/` | The paper and its extended version. |

Not included: model checkpoints, model replies, the sealed grade-school test set and the hard benchmark files. The
benchmarks are public, but GPQA asks not to be redistributed.

## Citation

```bibtex
@misc{gahlot2026looping,
  title  = {Looping Pretrained Transformers with {LoRA} Does Not Help Hard Reasoning},
  author = {Gahlot, Abhishek},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.24660823},
  year   = {2026},
}
```

## License

Apache-2.0 (`LICENSE`).
