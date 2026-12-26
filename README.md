# Türkiye spectral acceleration model

Extract the folder and run these commands inside it with Python 3.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab example.ipynb
```

The notebook and `python example.py` predict SA at 1 s for one scenario
using both models. Change `period` to select another supported period (0.02–5 s).

For predictions alone, install NumPy and keep `turkey_gmm.py` beside
`parameters/`. Each `.npz` file stores the source, site and path data needed
for nonergodic prediction at one period, including the precomputed GP weights.
The residuals used to fit the model are not needed and are not included.

- **Inputs** — period (s), moment magnitude, epicentral distance and depth (km),
  and Vs30 (m/s). Nonergodic predictions also require distinct epicenter and
  station coordinates within 24–45.3° E and 34–42.7° N.
- **Outputs** — median SA (g), between-event τ and within-event φ in natural
  log units. Nonergodic τ and φ exclude uncertainty in spatial effects.
  Nonergodic τ₀ uses the published values from Liu et al. (2026), Table 1.
