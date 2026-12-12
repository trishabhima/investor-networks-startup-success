"""Step 12: figures for the paper, written to figures/ as PNG.

Reads results/ and data/processed/ only; run after run_all.sh.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

LIGHT, DARK, ACCENT, GREY = "#85BBC0", "#3F7F83", "#E8662B", "#7A8C8E"
MODELS = ["model1", "ctrl", "model2", "model3"]
LABELS = ["Model 1\nstartup facts", "Control\n+ has records", "Model 2\n+ investor history", "Model 3\n+ network"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif"})


def auc(model, learner):
    d = json.load(open(RES / f"h3__{model}_metrics.json"))["results"][learner]
    return d["auc"] if "auc" in d else d["roc_auc"]


def fig_auc():
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x = np.arange(4)
    for k, (learner, col, name) in enumerate([("logistic", LIGHT, "Logistic regression"),
                                              ("xgboost", DARK, "XGBoost")]):
        v = [auc(m, learner) for m in MODELS]
        b = ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=col, label=name)
        for xi, vi in zip(x + (k - 0.5) * 0.38, v):
            ax.text(xi, vi + 0.003, f"{vi:.3f}", ha="center", fontsize=7)
    ax.set_ylim(0.5, 0.75)
    ax.set_xticks(x, LABELS, fontsize=7.5)
    ax.set_ylabel("Test ROC-AUC")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_auc.png", dpi=300)


def fig_paired():
    p = pd.read_csv(RES / "paired_contrasts.csv")
    p = p[p.design == "h3"]
    rows = [("1_model1->control", "Any investor record?\nModel 1 to Control"),
            ("2_control->model2 [PRIMARY]", "Investor track record\nControl to Model 2"),
            ("3_model2->model3 [PRIMARY]", "Network centrality\nModel 2 to Model 3")]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for i, (key, lab) in enumerate(rows):
        for off, learner, col in [(0.13, "logistic", LIGHT), (-0.13, "xgboost", DARK)]:
            r = p[(p.contrast == key) & (p.learner == learner)].iloc[0]
            y = -i + off
            ax.plot([r.auc_lo, r.auc_hi], [y, y], color=col, lw=2.2)
            ax.plot(r.d_auc, y, "o", color=col, ms=5)
            ax.text(r.auc_hi + 0.004, y, f"{r.d_auc:+.3f}", va="center", fontsize=7)
    ax.axvline(0, color=ACCENT, ls="--", lw=1)
    ax.set_yticks([-i for i in range(3)], [r[1] for r in rows], fontsize=7.5)
    ax.set_xlabel("Change in test AUC (95% paired bootstrap interval)")
    ax.plot([], [], "o-", color=LIGHT, label="Logistic regression")
    ax.plot([], [], "o-", color=DARK, label="XGBoost")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_paired.png", dpi=300)


def fig_capture():
    lc = pd.read_csv(RES / "lift_curves_h3.csv")
    names = ["Model 1", "Control", "Model 2", "Model 3"]
    v = []
    for n in names:
        r = lc[(lc.model == n) & (lc.learner == "xgboost") & (lc.top_pct == 10)]
        v.append(float(r.capture_pct.iloc[0]))
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    labs = ["Random"] + names
    vals = [10.0] + v
    cols = [GREY, LIGHT, LIGHT, DARK, DARK]
    ax.bar(labs, vals, color=cols, width=0.62)
    for i, val in enumerate(vals):
        ax.text(i, val + 0.5, f"{val:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("Acquisitions caught\nin top 10% of scores (%)")
    ax.set_ylim(0, 34)
    fig.tight_layout()
    fig.savefig(OUT / "fig_capture.png", dpi=300)


def fig_shap():
    s = pd.read_csv(RES / "shap_groups_model3.csv", index_col=0).iloc[:, 0]
    s = s.drop("Investor presence", errors="ignore")
    s = (s / s.sum() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    cols = [ACCENT if i == "Network centrality" else DARK for i in s.index]
    ax.barh(s.index, s.values, color=cols)
    for yi, vi in enumerate(s.values):
        ax.text(vi + 0.4, yi, f"{vi:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Share of mean absolute SHAP value (%)")
    ax.set_xlim(0, s.max() + 8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_shap.png", dpi=300)


def fig_network():
    spec = importlib.util.spec_from_file_location("m3", ROOT / "src" / "06_features_model3.py")
    m3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m3)
    inv = pd.read_csv(PROC / "investments_clean.csv", parse_dates=["funded_at"])
    inv = inv[inv.funded_at.notna() & inv.investor_id.notna()]
    edges = m3.build_edges(inv)
    e = edges[edges.date < pd.Timestamp("2010-01-01")]
    G = nx.Graph()
    G.add_edges_from(e[["a", "b"]].drop_duplicates().itertuples(index=False, name=None))
    n = G.number_of_nodes()
    pr = nx.pagerank(G, tol=1e-8, max_iter=200)
    core = nx.core_number(G)
    deg = dict(G.degree())
    rng = np.random.default_rng(0)
    top = sorted(pr, key=pr.get, reverse=True)[:12]
    nb = sorted({v for t in top[:4] for v in G[t]} - set(top))
    samp = list(rng.choice(nb, size=min(45, len(nb)), replace=False))
    periph = [v for v in G.nodes if deg[v] <= 2 and v not in samp and v not in top]
    samp += list(rng.choice(periph, size=25, replace=False))
    H = G.subgraph(set(top) | set(samp)).copy()
    big = H.subgraph(max(nx.connected_components(H), key=len))
    pos = nx.spring_layout(big, seed=3, k=0.9, iterations=300)
    c = np.mean(list(pos.values()), axis=0)
    rad = 1.35 * max(np.linalg.norm(v - c) for v in pos.values())
    lone = [v for v in H.nodes if v not in pos]
    for i, v in enumerate(lone):
        a = 2 * np.pi * i / max(len(lone), 1)
        pos[v] = c + rad * np.array([np.cos(a), np.sin(a)])
    nodes = list(H.nodes)
    size = [6 + 160 * (pr[v] / max(pr[t] for t in top)) ** 0.5 for v in nodes]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#B9CFD1", width=0.6)
    pts = ax.scatter([pos[v][0] for v in nodes], [pos[v][1] for v in nodes], s=size,
                     c=[core[v] for v in nodes], cmap="GnBu", edgecolors="white", linewidths=0.4)
    cb = fig.colorbar(pts, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
    cb.set_label("k-core number (deeper in the densely linked core)", fontsize=8)
    t = top[0]
    nm = inv.drop_duplicates("investor_id").set_index("investor_id")["investor_name"].get(t, str(t))
    ax.annotate(f"{nm}\nPageRank {pr[t] * n:.0f}x average\n{deg[t]} co-investors, k-core {core[t]}",
                pos[t], xytext=(0.0, 1.0), textcoords="axes fraction", fontsize=7, va="top", ha="left",
                arrowprops=dict(arrowstyle="-", color=ACCENT), color=ACCENT)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_network.png", dpi=300)
    print("network snapshot 2010-01-01:", n, "investors,", G.number_of_edges(), "edges; top:", nm)


if __name__ == "__main__":
    fig_auc()
    fig_paired()
    fig_capture()
    fig_shap()
    fig_network()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
