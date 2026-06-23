# makemore-plus Project Notes

## Purpose

`makemore-plus` is an educational repo for building character-level language
models from the makemore lectures. It keeps the code small and inspectable while
separating reusable pieces from notebook exploration.

The intended learning path is:

1. Build fixed-context next-character datasets.
2. Train an embedding MLP.
3. Study initialization, activations, and batch normalization.
4. Re-derive selected gradients manually and compare them to PyTorch autograd.
5. Extend the layer stack toward the WaveNet-style architecture.

## Why Separate From micrograd-plus?

`micrograd-plus` is about scalar automatic differentiation. `makemore-plus` is
about tensor language models, PyTorch training loops, and neural-network
diagnostics. Keeping them as sibling repos makes each project easier to explain,
test, package, and extend.

## Architecture

| Module | Role |
|--------|------|
| `makemore_plus.vocab` | Character-to-index and index-to-character mapping |
| `makemore_plus.data` | Name loading, splitting, and fixed-context dataset creation |
| `makemore_plus.layers` | Explicit lecture-style neural network layers |
| `makemore_plus.mlp` | Embedding MLP model |
| `makemore_plus.train` | Minimal SGD training loop and evaluation helper |
| `makemore_plus.sample` | Autoregressive name generation |
| `makemore_plus.diagnostics` | Activation and gradient statistics |
| `makemore_plus.manual_backprop` | Manual gradient exercises |

## Data

The package includes a tiny built-in name list for tests and smoke runs. For
real experiments, use Karpathy's `names.txt` dataset:

```bash
mkdir -p data
curl -L https://raw.githubusercontent.com/karpathy/makemore/master/names.txt -o data/names.txt
```

`data/` is ignored by git so local datasets and checkpoints do not get committed
accidentally.
