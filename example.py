import numpy as np

from turkey_gmm import ergodic, nonergodic, sample_nonergodic

# Period in s, rupture distance Rrup and hypocentral depth Zhyp in km, Vs30 in m/s.
scenario = dict(period=1.0, M=5.5, Rrup=41.0, Vs30=450.0, Zhyp=10.0)

sa, tau, phi = ergodic(**scenario)

# Epicenter and station coordinates in degrees east and north.
sa0, tau0, phi0 = nonergodic(
    **scenario, EpiLon=33.1, EpiLat=38.1, STLon=33.5, STLat=38.3
)

print(f"Ergodic:    SA = {sa:.6f} g, tau = {tau:.4f}, phi = {phi:.4f}")
print(f"Nonergodic: SA = {sa0:.6f} g, tau = {tau0:.4f}, phi = {phi0:.4f}")

# One earthquake recorded at three stations. The first two are close together.
sites = dict(
    period=1.0, M=5.5, Rrup=[41.0, 44.0, 98.0], Vs30=450.0, Zhyp=10.0,
    EpiLon=33.1, EpiLat=38.1, STLon=[33.5, 33.53, 32.0], STLat=[38.3, 38.32, 38.25],
)
samples, terms = sample_nonergodic(**sites, n_samples=500, seed=1)

# Rows are realizations and columns are stations. SA is in g, terms in ln units.
print("Samples:", samples.shape)
print("Epistemic SD of ln SA:", np.log(samples).std(axis=0).round(3))
for name, value in terms.items():
    print(f"  {name:8s}", value.std(axis=0).round(3))
print("Correlation of ln SA between stations:")
print(np.corrcoef(np.log(samples), rowvar=False).round(2))
