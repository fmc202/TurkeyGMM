import pandas as pd
import numpy as np
import torch
import os

script_dir = os.path.dirname(os.path.abspath(__file__))


df = pd.read_csv(os.path.join(script_dir, "abrahamson_silva_kamai_2014.csv"))
df = df.iloc[:-2]


def get_nonlinear_site_coef(period):
    period_list = np.log(df["period"].to_numpy())
    b = np.interp(np.log(period), period_list, df["b"].to_numpy())
    n = np.interp(np.log(period), period_list, df["n"].to_numpy())
    c = np.interp(np.log(period), period_list, df["c"].to_numpy())
    v_lin = np.interp(np.log(period), period_list, df["v_lin"].to_numpy())

    return b, n, c, v_lin


def get_v1(period):
    V1 = np.exp(-0.35 * np.log(np.clip(period, 0.5, 3) / 0.5) + np.log(1500))

    return V1


def get_nonlinear_site_term_numpy(Sa1180, V1, Vs30, a10, b, n, c, v_lin):

    Vs30_ratio = np.minimum(Vs30, V1) / v_lin

    linear_term = (a10 + b * n) * np.log(Vs30_ratio)

    nonlinear_term = a10 * np.log(Vs30_ratio) - b * np.log(Sa1180 + c) + b * np.log(Sa1180 + c * (Vs30_ratio**n))

    amplification_term = (Vs30 >= v_lin) * linear_term + (Vs30 < v_lin) * nonlinear_term

    return amplification_term


def get_nonlinear_site_term_torch(Sa1180, V1, Vs30, a10, b, n, c, v_lin):

    Vs30_ratio = torch.minimum(Vs30, torch.tensor(V1)) / v_lin

    linear_term = (a10 + b * n) * torch.log(Vs30_ratio)

    nonlinear_term = a10 * torch.log(Vs30_ratio) - b * torch.log(Sa1180 + c) + b * torch.log(Sa1180 + c * (Vs30_ratio**n))

    amplification_term = (Vs30 >= v_lin) * linear_term + (Vs30 < v_lin) * nonlinear_term

    return amplification_term
