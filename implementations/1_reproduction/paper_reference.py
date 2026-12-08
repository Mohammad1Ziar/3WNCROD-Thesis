"""
implementations/1_reproduction/paper_reference.py
Reference results reported for 3WNCROD in Tables 6, 7, and 8 of the paper,
plus dataset groupings for Fig. 4.
"""

from typing import Dict, List, Tuple

# Paper Table 6 (ROC AUC), Table 7 (AP), and Table 8 (Running Time in seconds)
# Keys match data_loaders.criteria.SUBSET_REGISTRY.
PAPER_3WNCROD_RESULTS: Dict[str, Dict[str, float]] = {
    "A1": {"roc": 0.732, "ap": 0.437, "time_sec": 15.748},
    "A2": {"roc": 0.692, "ap": 0.427, "time_sec": 19.689},
    "A3": {"roc": 0.775, "ap": 0.278, "time_sec": 18.799},
    "C1": {"roc": 0.990, "ap": 0.800, "time_sec": 0.219},
    "C2": {"roc": 0.999, "ap": 0.993, "time_sec": 0.084},
    "C3": {"roc": 0.997, "ap": 0.978, "time_sec": 0.467},
    "G1": {"roc": 0.987, "ap": 0.561, "time_sec": 0.831},
    "G2": {"roc": 0.986, "ap": 0.543, "time_sec": 0.398},
    "G3": {"roc": 0.996, "ap": 0.501, "time_sec": 0.393},
    "H1": {"roc": 0.989, "ap": 0.931, "time_sec": 0.009},
    "H2": {"roc": 0.998, "ap": 0.973, "time_sec": 0.012},
    "H3": {"roc": 0.988, "ap": 0.817, "time_sec": 0.011},
    "L1": {"roc": 1.000, "ap": 1.000, "time_sec": 0.040},
    "L2": {"roc": 1.000, "ap": 1.000, "time_sec": 0.011},
    "L3": {"roc": 1.000, "ap": 1.000, "time_sec": 0.013},
    "MA1": {"roc": 0.893, "ap": 0.355, "time_sec": 45.042},
    "MA2": {"roc": 0.775, "ap": 0.073, "time_sec": 61.293},
    "MA3": {"roc": 0.788, "ap": 0.187, "time_sec": 53.314},
    "M1": {"roc": 0.985, "ap": 0.920, "time_sec": 18.533},
    "M2": {"roc": 0.939, "ap": 0.898, "time_sec": 26.294},
    "M3": {"roc": 0.978, "ap": 0.753, "time_sec": 17.812},
    "MU1": {"roc": 1.000, "ap": 1.000, "time_sec": 110.730},
    "MU2": {"roc": 1.000, "ap": 1.000, "time_sec": 93.271},
    "MU3": {"roc": 1.000, "ap": 1.000, "time_sec": 101.388},
    "TH1": {"roc": 0.985, "ap": 0.716, "time_sec": 3.940},
    "TH2": {"roc": 0.985, "ap": 0.761, "time_sec": 6.714},
    "TH3": {"roc": 0.992, "ap": 0.852, "time_sec": 6.941},
    "W1": {"roc": 1.000, "ap": 1.000, "time_sec": 0.064},
    "W2": {"roc": 1.000, "ap": 1.000, "time_sec": 0.131},
    "W3": {"roc": 0.995, "ap": 0.921, "time_sec": 0.061},
}

# 8 datasets with numerical features for Fig. 4 (Lymphography and Mushroom are purely categorical).
# Tuple format: (subfigure_label, dataset_title, [(registry_key, legend_label), ...])
FIG4_DATASETS: List[Tuple[str, str, List[Tuple[str, str]]]] = [
    ("a", "Annthyroid", [("A1", "A1"), ("A2", "A2"), ("A3", "A3")]),
    ("b", "CreditA", [("C1", "C1"), ("C2", "C2"), ("C3", "C3")]),
    ("c", "German", [("G1", "G1"), ("G2", "G2"), ("G3", "G3")]),
    ("d", "Heart", [("H1", "H1"), ("H2", "H2"), ("H3", "H3")]),
    ("e", "Mammography", [("MA1", "MA1"), ("MA2", "MA2"), ("MA3", "MA3")]),
    ("f", "Musk", [("MU1", "MU1"), ("MU2", "MU2"), ("MU3", "MU3")]),
    ("g", "Thyroid", [("TH1", "T1"), ("TH2", "T2"), ("TH3", "T3")]),
    ("h", "Wdbc", [("W1", "W1"), ("W2", "W2"), ("W3", "W3")]),
]
