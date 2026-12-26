from turkey_gmm import ergodic, nonergodic

# Period in seconds, distances in km, Vs30 in m/s.
scenario = dict(period=1.0, M=5.5, Repi=41.0, Vs30=450.0, depth=10.0)

sa, tau, phi = ergodic(**scenario)

# Epicenter and station coordinates in degrees east and north.
sa0, tau0, phi0 = nonergodic(
    **scenario, EpiLon=33.1, EpiLat=38.1, STLon=33.5, STLat=38.3
)

print(f"Ergodic:    SA = {sa:.6f} g, tau = {tau:.4f}, phi = {phi:.4f}")
print(f"Nonergodic: SA = {sa0:.6f} g, tau = {tau0:.4f}, phi = {phi0:.4f}")
