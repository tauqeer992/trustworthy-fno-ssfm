Trustworthy FNO–SSFM: conformal gating with solver fallback
Code and results for: T. Ahmed, "Trustworthy Fourier neural operator surrogates for nonlinear pulse propagation: conformal gating, solver fallback, and silent-failure boundaries" (manuscript submitted to Optics Communications).
A five-member enhanced-FNO ensemble predicts NLSE pulse propagation; split-conformal calibration of ensemble disagreement gates acceptance at NMSE tolerance 1e-2, with rejected cases falling back to a matched-accuracy SSFM solver. The study generates 13,400 cases across training, validation, calibration and held-out evaluation splits, and evaluates the gated system on 8,800 held-out cases: in-distribution, graded parameter shifts, joint shifts, unseen pulse shapes, and noisy inputs. Headline: 0% false accepts in-distribution, 3.35% of all cases at shifts up to 0.25 box-widths, 7.07x batch-32 end-to-end speedup in-distribution (4.06x pooled); documented silent failure on super-Gaussian shapes and only 1.16x single-case latency speedup.
Terminology: in the results files, coverage denotes the gate acceptance rate (1 minus fallback rate), while coverage_bound denotes conformal bound coverage. The manuscript uses "acceptance rate" and "bound coverage" for these two distinct quantities.
Layout
src/ model and SSFM solver
scripts/ data generation, training (enhanced + plain baseline), evaluation, energy-vs-gate, timing
checkpoints/ trained 5-member ensembles (enhanced, plain)
results/ evaluation JSONs and per-case CSV (13,400 generated cases; 8,800 held-out evaluation)
docs/ frozen protocol and kill criteria (predeclared before training, including amendment v1.3 re-scoping K2 to batch-32 throughput)
Reproduce
pip install torch numpy
python scripts/generate_data.py
python scripts/train_ensemble.py
python scripts/train_plain.py
python scripts/evaluate_gate.py
python scripts/evaluate_plain.py
python scripts/energy_vs_gate.py
Data regenerate deterministically from fixed seeds (~8 min CPU); checkpoints provided to skip training.
License
MIT