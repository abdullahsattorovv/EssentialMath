# Digit study and model card

Can a small network beat a linear baseline on handwritten digits, and does it survive small translations?

## Protocol

- Data: `sklearn.datasets.load_digits`, 1,797 images of 8×8 pixels, derived from the UCI handwritten digits set.
- One stratified split: 1,078 train, 359 validation, 360 test.
- Regularisation, width and temperature are chosen on validation data. Network rows are means over five seeds.
- The shipped model is the augmented network with the lowest validation loss.

## Results

| Model | Test accuracy | Shifted by one pixel |
|---|---|---|
| Majority class | 10.3% | 10.3% |
| Logistic regression | 96.9% | 41.7% |
| MLP, 64 hidden units | 97.6 ± 0.4% | 46.0% |
| MLP with shift augmentation | 98.3 ± 0.4% | 96.6% |

The shipped model scores 98.1% on the test set (95% bootstrap interval 96.4% to 99.4%).

## Findings

- **Clean accuracy hides fragility.** Without augmentation, a one-pixel shift roughly halves accuracy or worse.
- **Augmentation fixes most of it.** The clean-accuracy gain over the plain MLP is small relative to a 360-image test set, but the shifted-accuracy gain is large.
- **Temperature scaling did not help.** Expected calibration error was about 1.3% both before and after.
- **Noise:** adding Gaussian noise with σ = 0.1, 0.2 and 0.3 gives 96.4%, 91.9% and 80.8%.

## Limits

- The test set is small, and the split does not separate writers, so accuracy for a new writer is likely lower.
- The browser drawing pad only approximates the dataset's preprocessing. In a spot check with scripted strokes, a single vertical line meant as "1" was read as 8.
- This is a teaching study, not a model for production use such as reading forms or cheques.

## Reproduce

```bash
cd lab
pip install -r experiments/requirements.txt
python -m pytest experiments
python experiments/digits.py   # rewrites model/*.json
```
