"""threat_classifier.py - threat levels (Eq. 7), emergency priority (Eq. 8) and documented recommendation policy."""
import numpy as np
from sklearn.metrics import precision_recall_curve

import config as C

EMERGENCY_NUMBERS = "India: 112 (national emergency number), 181 (Women Helpline)"
DISCLAIMER = ("AI-based risk estimate for decision support. It is not a guarantee of safety or danger and it does NOT contact the police "
              "or any authority. In an emergency call the official emergency number yourself.")

PRIORITY_POLICY = [
    ("P1 - Critical", "Ep >= 0.65", "Very high estimated risk in a historically high-risk area", "Immediate precautions: leave the area if possible, contact emergency services and trusted contacts now"),
    ("P2 - High", "0.45 <= Ep < 0.65", "High estimated risk or high risk combined with a risky area", "Urgent attention: share your location with trusted contacts, move to a crowded or well-lit place, keep emergency numbers ready"),
    ("P3 - Moderate", "0.25 <= Ep < 0.45", "Some elevated risk", "Stay alert: prefer main roads, inform a trusted contact, avoid isolated places"),
    ("P4 - Low", "Ep < 0.25", "Low estimated risk", "Routine awareness: no special action beyond normal precautions"),
]
LEVEL_RULES = ("Rule 1: Ep = lambda*P_th + (1-lambda)*R_g with lambda = 0.7.  "
               "Rule 2: a LOW threat level can never be ranked above P3; a HIGH threat level is never ranked below P3.")


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


def choose_thresholds(y_val, p_val):
    """tau2 = F1-optimal threshold on the validation years; tau1 = highest threshold keeping >= 95 % recall."""
    tau2 = best_f1_threshold(y_val, p_val)
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    ok = np.where(rec[:-1] >= C.TAU1_RECALL)[0]
    tau1 = float(thr[ok[-1]]) if len(ok) else tau2 * 0.5
    if tau1 >= tau2:
        tau1 = tau2 * 0.5
    return tau1, tau2


def classify(p_th, tau1, tau2):
    return "HIGH" if p_th >= tau2 else "MEDIUM" if p_th >= tau1 else "LOW"


def emergency_priority_score(p_th, rg, lam=C.PRIORITY_LAMBDA):
    return float(lam * p_th + (1 - lam) * rg)


def assign_priority(level, ep):
    tier = 0 if ep >= 0.65 else 1 if ep >= 0.45 else 2 if ep >= 0.25 else 3
    if level == "LOW":
        tier = max(tier, 2)          # never above P3
    if level == "HIGH":
        tier = min(tier, 2)          # never below P3
    return PRIORITY_POLICY[tier][0]


def priority_info(priority):
    for p in PRIORITY_POLICY:
        if p[0] == priority:
            return {"priority": p[0], "rule": p[1], "meaning": p[2], "response": p[3]}
    return None


def recommendations(level, priority, slot, travel_context=None, nearest_station=None):
    """Documented, rule-based safety suggestions (they are suggestions, not dispatch)."""
    night = slot in C.NIGHT_SLOTS
    recs = {
        "HIGH": ["Avoid travelling alone through this area if you can; postpone non-essential movement.",
                 "Share your live location with at least two trusted contacts and tell them your route.",
                 "Stay on main, well-lit and crowded roads; avoid isolated stretches and shortcuts.",
                 "Keep your phone charged and emergency numbers ready (" + EMERGENCY_NUMBERS + ")."],
        "MEDIUM": ["Stay alert and keep a trusted contact informed about where you are.",
                   "Prefer well-lit, busy routes and avoid isolated places.",
                   "Keep emergency numbers ready (" + EMERGENCY_NUMBERS + ")."],
        "LOW": ["Estimated risk is low; continue with normal precautions.",
                "Keep emergency numbers handy (" + EMERGENCY_NUMBERS + ")."],
    }[level][:]
    if night and level != "LOW":
        recs.append("It is a night-time interval: arrange a trusted vehicle or companion and check in with a contact regularly.")
    ctx = (travel_context or "").lower()
    if level != "LOW":
        if "walk" in ctx:
            recs.append("Walking: choose the busiest road and consider a registered cab or auto for the last stretch.")
        elif "public" in ctx:
            recs.append("Public transport: wait at well-lit, staffed stops and sit near the driver or in a compartment with other passengers.")
        elif "cab" in ctx or "auto" in ctx:
            recs.append("Cab/auto: share the vehicle number and live trip with a contact before starting.")
        elif "private" in ctx:
            recs.append("Private vehicle: keep doors locked and avoid stopping in isolated places.")
    if nearest_station and level != "LOW":
        recs.append(f"Nearest police station in the loaded dataset: {nearest_station['name']} ({nearest_station['distance_km']:.1f} km away).")
    return recs
