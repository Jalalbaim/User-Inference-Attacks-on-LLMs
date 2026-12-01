# Stage Prop1: Prop. 1 (generation-only sample channel) on trained models

**Status: RUN 2026-12-01, local RTX 3070.** The 300-step regime took 3.4 min and the 2,000-step regime 9.9 min.
- **Statement:** `papers/ui_note.pdf`, Prop. 12.
- **Proof:** `docs/proofs_prop1_prop2iii.md`.
- **Code:** `prop1_synth.py`; its docstring has the full design.

## Design

- **Synthetic language:** 8 tokens, sequences of length 8. All 16.7M sequences are enumerable, so TV and χ² are exact.
- **Distributions:** Q is a background Markov chain (rows Dirichlet(5)). The user chain P is tuned to TV(P,Q) = 0.400 and has χ²(P‖Q) = 2.26.
- **Game (add/remove):**
  - OUT: an autoregressive MLP language model trained on 4,000 fresh sequences from Q.
  - IN: the same, plus n_u = αN/(1−α) fresh sequences from P, for α ∈ {0.05, 0.1, 0.2, 0.3}.
  - 400 models per world, with fresh data and a fresh initialisation per model.
- **Attack:**
  - Generate q ≤ 4,096 sequences from the model.
  - Test Λ_q = Σ log(m_α/q)(x_i) > 0. This is the optimal test of the idealised channel, with exact likelihoods.
  - Its advantage across models is reported with Clopper–Pearson 95% intervals. The best-threshold Ĵ is reported too.
- **Theory:**
  - The ideal Adv*_q = TV(M_α^q, Q^q) is computed by Monte Carlo with exact likelihood ratios (10⁴ replicates, s.e. ≤ 0.007).
  - Its lower and upper bounds come from Prop. 1.
- **Two training regimes:**
  - 300 steps (about 19 epochs): the model fits smoothly, with KL(target‖model) of about 0.22–0.24 nats per sequence.
  - 2,000 steps (about 128 epochs): the model memorizes. Train NLL falls below the true entropy, and KL is about 0.7–1.4 nats per sequence.

## Results (52 cells = 4 α × 13 q per regime)

| check | 300 steps | 2,000 steps |
|---|---|---|
| ideal Adv*_q inside [LB, UB] (the theorem) | **52/52** | **52/52** |
| trained models: test CI above the upper bound | 0 | 0 |
| trained models: test CI entirely below the lower bound | **15** | 0 |
| ideal Adv*_q inside the trained-model CI | 17 | 36 |

Full tables are in `results_s300/` and `results_s2000/` (`prop1_results.csv`, `model_fit.csv`, `language.json`), and the logs are `run_s300.log` and `run_s2000.log`.

## Reading

1. **The theorem holds for the channel it is about.** The ideal advantage lies inside the sandwich in all 104 cells. At q = 1 it equals α·TV to within Monte Carlo error.
2. **Trained models never exceed the upper bound.**
3. **The idealisation describes trained models only at small q.**
   - For q ≲ 16–64 the trained-model CIs contain the ideal value in both regimes.
   - At large q, the smoothly fitted models (300 steps) fall below the ideal value, and even below Prop. 1's lower bound in 15 cells. With α=0.05, the fixed-threshold test's advantage drops back to 0 at q = 4,096.
   - **Cause:** model misfit, i.e. KL(target‖model) > 0. It shifts Λ_q for IN and OUT models alike. That shift grows linearly in q, so both worlds end up on the same side of the threshold.
   - The best-threshold Ĵ recovers part of the loss, but stays below the lower bound in 3 cells.
4. **Memorizing models (2,000 steps) behave much more like the idealisation:** 36/52 cells match, with none below the lower bound.
   - **Likely reason:** a memorizing model generates close to its training set, and the training set consists of true draws from M_α. So the generated samples look like samples from M_α even though KL(M_α‖model) is large.
5. **For the paper:** Prop. 1's lower bound is a statement about the idealised channel. It is **not** a lower bound on the advantage against a trained model. With a misfitting model and a test calibrated to the ideal channel, the advantage can be far smaller. The upper bound was never violated here, but that is not a proof: our test only gives a lower estimate of the trained channel's optimal advantage.

## Run

```
python Stage_prop1/prop1_synth.py --steps 300 --chunk 100 --out Stage_prop1/results_s300
python Stage_prop1/prop1_synth.py --steps 2000 --chunk 100 --out Stage_prop1/results_s2000
```

On an 8 GB GPU that other jobs may share, keep `--chunk 100`. `--smoke` runs the whole pipeline in under 1 min.
