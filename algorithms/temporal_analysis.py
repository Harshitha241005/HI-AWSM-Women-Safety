"""temporal_analysis.py - monthly and three-hour crime patterns and the temporal intensity T_c (Eq. 2)."""
import numpy as np

import config as C


def compute_tc(crime, train_years):
    """Eq.(2)  T_c(t) = (C_t - C_min) / (C_max - C_min)  for each (month, 3-hour slot); C_t = mean incidents per district."""
    tr = crime[crime["year"].isin(train_years)]
    ct = tr.groupby(["month", "slot"])["total"].mean()
    tc = (ct - ct.min()) / (ct.max() - ct.min() + 1e-12)
    return tc.rename("Tc")


def _subset(crime, district_id):
    return crime if district_id is None else crime[crime["district_id"] == district_id]


def monthly_frequency(crime, district_id=None):
    """Average incidents per year for every calendar month (1..12)."""
    c = _subset(crime, district_id)
    n_years = max(c["year"].nunique(), 1)
    m = c.groupby("month")["total"].sum() / n_years
    return [float(m.get(i, 0.0)) for i in range(1, 13)]


def slot_frequency(crime, district_id=None):
    c = _subset(crime, district_id)
    n_years = max(c["year"].nunique(), 1)
    s = c.groupby("slot")["total"].sum() / n_years
    return [float(s.get(i, 0.0)) for i in range(C.N_SLOTS)]


def heatmap(crime, district_id=None):
    """12 x 8 matrix of average incidents per year for each month and 3-hour slot."""
    c = _subset(crime, district_id)
    n_years = max(c["year"].nunique(), 1)
    g = c.groupby(["month", "slot"])["total"].sum() / n_years
    return [[float(g.get((m, s), 0.0)) for s in range(C.N_SLOTS)] for m in range(1, 13)]


def yearly_trend(crime, district_id=None):
    c = _subset(crime, district_id)
    g = c.groupby("year")["total"].sum()
    return {int(k): int(v) for k, v in g.items()}


def slot_of_hour(hour):
    return int(hour) // 3
