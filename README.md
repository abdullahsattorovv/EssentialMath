# Gradient Lab

An interactive AI course that runs in the browser: seven lessons with from-scratch code, hands-on experiments, quizzes and progress tracking.

**[Live demo](https://abdullahsattorovv.github.io/gradient-lab/)** · [Induction study](experiments/INDUCTION.md) · [Digit study and model card](experiments/README.md)

![Gradient Lab preview](docs/preview.png)

## Highlights

- **Interpretability study:** a transformer trained from scratch, with [head ablations across three seeds](experiments/INDUCTION.md) you can repeat in the browser.
- **Digit classifier:** 98.1% on 360 held-out images, with baselines, error analysis and a model card.
- **Robustness finding:** shift augmentation raises accuracy on shifted digits from 46.0% to 96.6%.
- **Tested:** gradient checks and a JavaScript/NumPy parity test run in CI.

## Demos

| Demo | What it shows | How it is verified |
|---|---|---|
| Digit classifier | A NumPy-trained model running in the browser | Baselines, five seeds, held-out test, parity test |
| Optimizers | SGD, momentum, RMSProp and Adam, including the step-size stability limit | Gradients checked against finite differences |
| Backpropagation | An MLP trained live with a held-out split | Gradient check |
| Interpretability | Head ablation on a trained 2-layer transformer | Gradient check, parity test, three seeds |
| Attention | Causal mask, temperature and √d scaling, using untrained weights | Rows are distributions and respect the mask |
| Language sampling | Temperature, top-k and top-p on an n-gram model | Unit tests for backoff and filtering |
| Value iteration | An editable grid world with a residual plot | Residual contracts by at least γ per sweep |

## Run it

No build step and no API keys. Node 20 or newer.

```bash
npm test
npm run serve   # http://localhost:8000
```

## Layout

```
src/            math modules and interface
experiments/    training, evaluation and Python tests
model/          exported weights and results
tests/          JavaScript tests
```

This repository is a fork of [EssentialMath](https://github.com/yangyutu/EssentialMath) by Yuguang Yang, used as a theory reference; the earlier commit history is his.
