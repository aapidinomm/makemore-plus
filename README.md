# makemore-plus

Educational character-level language models inspired by Andrej Karpathy's
`makemore` lectures in the Neural Networks: Zero to Hero series.

This repo is a sibling project to `micrograd-plus`: `micrograd-plus` focuses on
scalar reverse-mode autodiff, while `makemore-plus` moves up to tensor-based
language modeling with PyTorch, embeddings, MLPs, batch normalization, and
manual backprop checks.

## Lecture Scope

This project is organized around:

| Lecture | Notebook | Repo focus |
|---------|----------|------------|
| Makemore part 2 | `makemore_part2_mlp.ipynb` | Embeddings, fixed context windows, MLP training |
| Makemore part 3 | `makemore_part3_bn.ipynb` | Activations, initialization, batch normalization |
| Makemore part 4 | `makemore_part4_backprop.ipynb` | Manual backpropagation checks |
| Makemore part 5 | `makemore_part5_cnn1.ipynb` | Reserved next milestone: WaveNet-style CNN |

Source notebooks:
[karpathy/nn-zero-to-hero/lectures/makemore](https://github.com/karpathy/nn-zero-to-hero/tree/master/lectures/makemore)

## Features

- Character vocabulary helpers with the makemore `.` start/end token
- Fixed-context dataset builder for next-character prediction
- Embedding MLP with optional batch normalization
- Lecture-style `Linear`, `BatchNorm1d`, `Tanh`, `FlattenConsecutive`, and `Sequential` layers
- Small training loop with deterministic sampling
- Name sampling from a trained model
- Manual cross-entropy gradient check against PyTorch autograd
- Tests for data, layers, model smoke training, sampling, and manual backprop

## Installation

Install in editable mode:

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

## Quick Start

Run a tiny smoke-training pass using the built-in sample names:

```bash
python examples/train_mlp.py --max-steps 200
```

Use Karpathy's full `names.txt` dataset after downloading it:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o data/names.txt
python examples/train_mlp.py --data data/names.txt --max-steps 20000
```

Run the manual backprop check:

```bash
python examples/manual_backprop.py
```

Sample from a briefly trained model:

```bash
python examples/sample_names.py
```

Inspect batch normalization behavior:

```bash
python examples/inspect_batchnorm.py
```

## Tests

```bash
pytest -v
```

## Project Structure

```text
makemore-plus/
├── makemore_plus/
│   ├── data.py
│   ├── vocab.py
│   ├── layers.py
│   ├── mlp.py
│   ├── train.py
│   ├── sample.py
│   ├── diagnostics.py
│   └── manual_backprop.py
├── examples/
├── tests/
├── docs/
└── pyproject.toml
```

## Next Milestones

- Port the WaveNet-style model from makemore part 5.
- Add notebook versions that import the package instead of duplicating code.
- Add activation and gradient histogram plots.
- Add a SageMaker setup section matching `micrograd-plus`.

## License

MIT
