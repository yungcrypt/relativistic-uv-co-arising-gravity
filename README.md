# Relativistic & UV Completion of the Co-Arising Gravitational Vacuum (Paper VIII)

**Author:** Peyton Randolph Barrett (`p@eftc.us`, *Independent Theoretical Physics Research*)  
**Scope:** Single 4D Einstein-compatible master action (*Ākāśa–Vāyu–Ap–Pṛthivī*) unifying Paper VII's conservative Helmholtz screening (`λ_D`), Paper VI's Complementary *Water–Wind* Phase Partition (`c_max`, `x_0`), and Paper I's cosmological AeST/Boltzmann constraints, alongside microphysical UV origins of `c_max` and `λ_D`.

## Structure

- `src/unified_master_action.py` — Core 4D Disformal Aether-Projected Helmholtz–AQUAL, PNGB/Bag Water–Wind phase transition, Aether PPN $(\alpha_1, \alpha_2)$, and Schwarzschild strong-field solvers.
- `experiments/` — Reproducible numerical verification scripts (`Exp 81`–`Exp 85`).
- `tests/` — Automated unit test suite verifying every theorem, conservation law, and observational gate.
- `results/` — Archived JSON verification ledgers.
- `paper/` — LaTeX manuscript, figures, and Zenodo metadata.

## Quick Start

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

MIT License — see [LICENSE](LICENSE).
