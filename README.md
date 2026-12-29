# Gradient Lab

Interactive machine learning, built from scratch: a trained digit classifier, optimizers, backpropagation, attention and value iteration.

**[Live demo](https://abdullahsattorovv.github.io/gradient-lab/)** · [Code](lab/) · [Digit study](lab/experiments/README.md)

![Gradient Lab preview](lab/docs/preview.png)

## Highlights

- **Digit classifier:** 98.1% on 360 held-out images, with baselines, error analysis and a model card.
- **Robustness finding:** shift augmentation raises accuracy on shifted digits from 46.0% to 96.6%.
- **Tested:** gradient checks and a JavaScript/NumPy parity test run in CI.

## Run it

```bash
cd lab
npm test
npm run serve   # http://localhost:8000
```

## Credits

The project is in [`lab/`](lab/). The other files come from [*Essentials of Mathematical Methods*](https://github.com/yangyutu/EssentialMath) by Yuguang Yang, shared for non-commercial use with attribution under the author's Creative Commons terms.
