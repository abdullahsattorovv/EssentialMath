# Gradient Lab

**[Live demo](https://abdullahsattorovv.github.io/gradient-lab/)**

Plain JavaScript in the browser and NumPy for training. No frameworks, no build step, no API keys.

| Demo | What it shows | How it is verified |
|---|---|---|
| [Digit classifier](experiments/README.md) | A NumPy-trained model running in the browser | Baselines, five seeds, held-out test, parity test |
| Optimizers | SGD, momentum, RMSProp and Adam, including the step-size stability limit | Gradients checked against finite differences |
| Backpropagation | An MLP trained live with a held-out split | Gradient check |
| Attention | Causal mask, temperature and √d scaling, using untrained weights | Rows are distributions and respect the mask |
| Value iteration | An editable grid world with a residual plot | Residual contracts by at least γ per sweep |

## Run it

```bash
cd lab
npm test        # Node 20 or newer
npm run serve   # http://localhost:8000
```

## Layout

```
src/            math modules and interface
experiments/    training, evaluation and Python tests
model/          exported weights and results
tests/          JavaScript tests
```
