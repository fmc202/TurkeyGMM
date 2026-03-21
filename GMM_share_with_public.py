import pandas as pd
import numpy as np
from pathlib import Path


from nonliner_site import get_nonlinear_site_term_numpy


class SWUSGMM:

    Turkey_coef = None

    def __init__(self, model, period) -> None:
        script_dir = Path(__file__).parent
        period_folder = "sa" + str(period).replace(".", "_") + "s"

        turkey_path = script_dir / period_folder / "tmp" / "swus_turkey_posterior.csv"

        self.model = model
        self.period = period

        if model == "Turkey":  # and SWUSGMM.Turkey_coef is None:
            df = pd.read_csv(turkey_path)
            SWUSGMM.Turkey_coef = df.mean().to_dict()
            print("coef loaded")

        if model == "Turkey":
            self.coef = SWUSGMM.Turkey_coef

    def get_coef(self):
        return self.coef

    def predict(self, M, Rrup, Vs30, Ztor=None, Frv=0, Fn=0, nonlinear=False):

        c4 = self.coef["c4"]
        a1 = self.coef["a1"]
        a2 = self.coef["a2"]
        a3 = self.coef["a3"]
        a4 = self.coef["a4"]
        a5 = self.coef["a5"]
        a6 = self.coef["a6"]
        a7 = self.coef["a7"]
        a8 = self.coef["a8"]
        a15 = self.coef["a15"]
        a17 = self.coef["a17"]
        a10 = self.coef["a10"]

        V_lin = self.coef["V_lin"]
        m1 = self.coef["m1"]
        m2 = self.coef["m2"]
        b = self.coef["b"]
        n = self.coef["n"]
        c = self.coef["c"]
        V1 = self.coef["V1"]

        if Ztor is None:
            Ztor = np.maximum(2.673 - 1.136 * np.maximum(M - 4.970, 0), 0) ** 2

        if self.model == "Turkey":

            h = c4 - (c4 - 1) * np.clip(5 - M, 0, 1)

            R = np.sqrt(Rrup**2 + h**2)

            f_mag_small = (
                a4 * (m2 - m1) + a8 * (8.5 - m2) ** 2 + a6 * (M - m2) + a7 * (M - m2) ** 2 + (a2 + a3 * (m2 - m1)) * np.log(R)
            )
            f_mag_med = a4 * (M - m1) + a8 * (8.5 - M) ** 2 + (a2 + a3 * (M - m1)) * np.log(R)
            f_mag_big = a5 * (M - m1) + a8 * (8.5 - M) ** 2 + (a2 + a3 * (M - m1)) * np.log(R)
            f_mag = (M <= m2) * f_mag_small + (M > m2) * (M < m1) * f_mag_med + (M >= m1) * f_mag_big

            f_ztor = a15 * np.clip(Ztor / 20, 0, 1)
            f_attn = a17 * Rrup

            # fault style

            # site amplifcation
            lny_without_site = a1 + f_mag + f_attn + f_ztor

            linear_term = (a10 + b * n) * np.log(np.minimum(1180.0, V1) / V_lin)

            Sa1180 = np.exp(lny_without_site + linear_term)

            nonlinear_site = get_nonlinear_site_term_numpy(Sa1180, V1, Vs30, a10, b, n, c, V_lin)

            lny = lny_without_site + nonlinear_site

        return lny
