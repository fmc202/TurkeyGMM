# Türkiye spectral acceleration model

Extract the folder and run these commands inside it with Python 3.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab example.ipynb
```

The notebook and `python example.py` predict SA at 1 s for one scenario
using both models, then draw correlated samples at three stations. Change `period` to select another supported period (0.02–5 s).

For predictions alone, install NumPy and keep `turkey_gmm.py` beside
`parameters/`. Each `.npz` file stores the source, site and path data needed
for nonergodic prediction at one period, including the precomputed GP weights.
`parameters/cell_draws/` holds 500 joint posterior draws of the cell attenuation
model per period, used only for sampling.
The residuals used to fit the model are not needed and are not included.

- **Inputs** — period (s), moment magnitude `M`, rupture distance `Rrup` (km),
  `Vs30` (m/s) and hypocentral depth `Zhyp` (km). Nonergodic predictions also
  require distinct epicenter and station coordinates within 24–45.3° E and
  34–42.7° N.
- **Distance** — `Rrup` is the closest distance to the rupture surface, not the
  epicentral distance (Repi). The two can differ greatly for large earthquakes.
- **Depth** — `Zhyp` is the hypocentral depth, not the depth to the top of
  rupture (Ztor). The depth term was fitted with hypocentral depth.
- **Outputs** — median SA (g), between-event τ and within-event φ in natural
  log units. Nonergodic τ and φ exclude uncertainty in spatial effects.
  Nonergodic τ₀ uses the published values from Liu et al. (2026), Table 1.

## Epistemic uncertainty in the source, site and path effects

`sample_nonergodic` takes the same scenario inputs as `nonergodic` and returns
correlated realizations of the median SA (g) and of each term (ln units).

```python
samples, terms = sample_nonergodic(period, M, Rrup, Vs30, Zhyp, EpiLon, EpiLat,
                                   STLon, STLat, n_samples=500, seed=1)
variance = terms["site"].var(axis=0)            # also "source", "cell", "velocity"
covariance = np.cov(terms["site"], rowvar=False)  # between scenarios (1-D inputs)
```

- **Correlation**: Pass all sites and events in one call. Separate calls and
  separate periods are sampled independently.
- **Source, site and velocity terms**: Gaussian processes, drawn from the
  posterior `C = K(X*, X*) - K(X*, X) [K(X, X) + s²I]⁻¹ K(X, X*)`. `X` and the
  hyperparameters are in the `.npz` files and `nonergodic.csv`. For speed, the
  velocity covariance uses up to 300 of the most correlated training paths per
  scenario, and at most 5000 per call. With hundreds of scenarios spread across
  Türkiye, this slightly overstates the velocity SD (by up to 0.02 ln units for
  225 scenarios at 5 s). Increase `max_train` in `_draw_velocity` to reduce this.
- **Cell term**: Not a Gaussian process. Each realization uses one joint MCMC
  draw, including the intercept. Cells without training paths are drawn from the
  truncated normal prior, whereas `nonergodic` sets them to zero. The sample mean
  can therefore differ slightly from `nonergodic` (up to about 0.06 ln units in
  our tests). Using more than 500 samples repeats the cell draws.
- **Aleatory variability**: The samples exclude τ and φ. The GP noise `s²` is
  already represented there and should not be added to `C`.
- **Assumptions**: The four terms are independent, the GP hyperparameters are
  fixed, and uncertainty in the ergodic backbone is not included.
