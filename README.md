\# Trustworthy FNO–SSFM: conformal gating with solver fallback



Code and results for: T. Ahmed, "Trustworthy Fourier neural operator surrogates for nonlinear pulse propagation: conformal gating, failure characterization, and solver fallback" (manuscript in preparation for Optics Communications).



A five-member enhanced-FNO ensemble predicts NLSE pulse propagation; split-conformal calibration of ensemble disagreement gates acceptance at NMSE tolerance 1e-2, with rejected cases falling back to a matched-accuracy SSFM solver. Evaluated on 13,400 cases: in-distribution, graded parameter shifts, joint shifts, unseen pulse shapes, noisy inputs. Headline: 0% false accepts in-distribution, 3.35% of all cases at shifts up to 0.25 box-widths, 6.45x batch-32 end-to-end speedup; documented silent failure on super-Gaussian shapes.



\## Layout

\- `src/` model and SSFM solver

\- `scripts/` data generation, training (enhanced + plain baseline), evaluation, energy-vs-gate, timing

\- `checkpoints/` trained 5-member ensembles (enhanced, plain)

\- `results/` evaluation JSONs and per-case CSV (13,400 cases)

\- `docs/` frozen protocol and kill criteria (predeclared before training)



\## Reproduce

```

pip install torch numpy

python scripts/generate\_data.py

python scripts/train\_ensemble.py

python scripts/train\_plain.py

python scripts/evaluate\_gate.py

python scripts/evaluate\_plain.py

python scripts/energy\_vs\_gate.py

```

Data regenerate deterministically from fixed seeds (\~8 min CPU); checkpoints provided to skip training.



\## License

MIT



