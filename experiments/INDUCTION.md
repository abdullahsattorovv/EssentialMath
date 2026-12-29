# Induction study: which heads does the model need?

**Question.** When a tiny attention-only transformer learns to continue repeated sequences, which heads carry the behaviour, and is that consistent across seeds?

## Setup

- 2 layers, 2 heads per layer, width 32, no MLP or layer norm. 20 symbols, context 18.
- Each sequence repeats a block of 5–9 distinct symbols, so a fixed positional offset cannot solve it.
- Forward and backward passes are written by hand in NumPy and checked against finite differences.
- 8,000 Adam steps, batch 64, seeds 0–2. Accuracy uses 2,000 freshly sampled sequences.

## Accuracy with heads ablated (zeroed)

| Removed | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| None | 100.0% | 100.0% | 100.0% |
| Head 0.0 | 32.3% | 33.2% | 33.7% |
| Head 0.1 | 100.0% | 97.4% | 97.5% |
| Head 1.0 | 93.4% | 83.5% | 93.4% |
| Head 1.1 | 80.7% | 93.4% | 78.0% |
| Both layer-1 heads | 4.6% | 5.1% | 4.7% |

Chance is 5%.

## Reading the result

- Head 0.0 is necessary in all three seeds. It puts substantial, though not exclusive, attention on the previous symbol.
- The layer-1 heads attend to the symbol that followed the earlier copy, the pattern expected of induction heads. Each is partly redundant with the other.
- Per-head attention scores for every seed are in [`model/induction_results.json`](../model/induction_results.json).

## Limits

- A toy task and model; nothing here shows how large language models behave.
- Zero ablation can push later layers off-distribution. Mean ablation and path patching would be stronger tests of the circuit.
- Attention patterns plus ablation support the previous-token → induction explanation but do not prove it.
- Three seeds is a small sample.

Background: Olsson et al., *In-context Learning and Induction Heads* (2022).

## Reproduce

```bash
pip install -r experiments/requirements.txt
python experiments/induction.py   # about 3 minutes on a CPU
```
