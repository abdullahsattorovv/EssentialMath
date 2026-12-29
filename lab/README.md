# Gradient Lab

The math behind machine learning, written from scratch in plain JavaScript and runnable in the browser. No frameworks, no build step, no API keys.

**[Open the live demo](https://abdullahsattorovv.github.io/EssentialMath/)**

![Gradient Lab: four optimizers on an ill-conditioned surface](docs/preview.png)

| Demo | What it shows | How it is verified |
|---|---|---|
| Optimizers | SGD, momentum, RMSProp and Adam on three surfaces, including the step-size stability limit | Analytic gradients checked against finite differences; divergence above 2/L |
| Backpropagation | An MLP trained live, with a held-out test split | Gradient check; held-out accuracy above 90% on moons, circles and XOR |
| Attention | Scaled dot-product attention, causal mask, temperature, √d scaling | Rows are distributions; mask is respected; scaling raises entropy |
| Value iteration | An editable grid world with a residual plot | Residual contracts by at least γ on every sweep |

## Run it

```bash
cd lab
npm test        # Node 20 or newer, no dependencies to install
npm run serve   # then open http://localhost:8000
```

## Layout

```
index.html, styles.css   page
src/optim.js             surfaces and optimizers
src/mlp.js               network, backpropagation, datasets
src/attention.js         softmax, attention, token embeddings
src/mdp.js               grid world and Bellman backups
src/app.js               canvas rendering and controls
tests/lab.test.js        numerical tests
```

## Scope and limits

- The attention demo uses random, untrained weights. It illustrates the computation only.
- The datasets are small synthetic 2-D problems, and training is full-batch on the CPU.
- Everything is seeded, so runs are reproducible.

## Credit

Gradient Lab is original code, built with AI assistance. The book elsewhere in this repository, [*Essentials of Mathematical Methods*](https://github.com/yangyutu/EssentialMath), is by Yuguang Yang and is not part of the lab. The lab does not copy its text or code.
