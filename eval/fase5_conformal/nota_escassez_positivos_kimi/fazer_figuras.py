import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.dpi": 200})
# Paleta Okabe-Ito (segura para daltonismo)
cores = {"split_lac": "#000000", "mondrian_classe": "#D55E00", "mondrian_estrato": "#0072B2", "cluster_bloco": "#009E73", "beta_binomial": "#CC79A7"}
labels = {"split_lac": "LAC marginal (split)", "mondrian_classe": "Mondrian por classe", "mondrian_estrato": "Mondrian por estrato (fallback LAC)", "cluster_bloco": "Cluster por bloco 50 km", "beta_binomial": "Beta-binomial (cauda posterior)"}

df = pd.read_csv("tabela_cobertura_por_pos_cal.csv")
s1 = df[(df.split == "S1") & (np.isclose(df.nivel_nominal, 0.90)) & (df.pos_cal <= 23)]

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
ax = axes[0, 0]
for m in ["split_lac", "mondrian_classe", "mondrian_estrato", "cluster_bloco"]:
    g = s1[s1.metodo == m].groupby("pos_cal")["cobertura_classe1_media"].mean()
    ax.plot(g.index, g.values, color=cores[m], lw=1.6, label=labels[m], ls="--" if m == "cluster_bloco" else "-")
ax.axhline(0.90, color="gray", ls=":", lw=1.2, label="Nominal 0,90")
ax.axhspan(0.85, 0.95, color="gray", alpha=0.10)
ax.set_title("A. Cobertura média da classe queimada (S1, 5 folds)")
ax.set_xlabel("Positivos na calibração ($k = \\mathrm{pos\\_cal}$)")
ax.set_ylabel("Cobertura média da classe 1")
ax.set_ylim(0.50, 1.02)
ax.legend(loc="lower right", framealpha=0.9)

ax = axes[0, 1]
for m in ["split_lac", "mondrian_classe", "mondrian_estrato", "cluster_bloco"]:
    g = s1[s1.metodo == m].groupby("pos_cal")["variancia_seeds_cob_classe1"].mean()
    ax.semilogy(g.index, g.values, color=cores[m], lw=1.6, label=labels[m])
ax.set_title("B. Variância entre sementes da cobertura de classe 1")
ax.set_xlabel("Positivos na calibração ($k$)")
ax.set_ylabel("Variância da média por seed (escala log)")
ax.set_ylim(5e-6, 2e-1)

# S4 fold-by-fold at k=1 vs k>=15 (max common 14 for folds MA/PI; report k=1 and k=10)
s4 = df[(df.split == "S4") & (np.isclose(df.nivel_nominal, 0.90)) & (df.pos_cal.isin([1, 10, 14]))]
ax = axes[1, 0]
x = np.arange(3)
w = 0.19
for i, m in enumerate(["split_lac", "mondrian_classe", "mondrian_estrato", "cluster_bloco"]):
    means = []
    for fold in ["fora_MA", "fora_PI", "fora_CE"]:
        vals = s4[(s4.metodo == m) & (s4.fold == fold) & (s4.pos_cal == 10)].cobertura_classe1_media
        means.append(float(vals.mean()) if len(vals) else np.nan)
    ax.bar(x + (i - 1.5) * w, means, width=w, color=cores[m], label=labels[m])
ax.axhline(0.90, color="gray", ls=":", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels(["S4 fora MA", "S4 fora PI", "S4 fora CE\n(3 positivos teste)"])
ax.set_ylim(0, 1.05)
ax.set_title("C. S4 (transferência entre UFs) em $k=10$ positivos")
ax.set_ylabel("Cobertura média da classe 1")

# Cobertura vs numero de teste positivos em S1 (heterogeneidade por fold em k=1)
ax = axes[1, 1]
f1 = s1[s1.pos_cal == 1].pivot_table(index="fold", columns="metodo", values="cobertura_classe1_media")
x = np.arange(len(f1))
for i, m in enumerate(["split_lac", "mondrian_classe", "mondrian_estrato", "cluster_bloco"]):
    ax.plot(x + (i - 1.5) * 0.18, f1[m].values, marker="o", color=cores[m], lw=0, markersize=5, label=labels[m])
ax.axhline(0.90, color="gray", ls=":", lw=1.2)
ax.set_xticks(x); ax.set_xticklabels([f"S1 fold {i}" for i in range(len(f1))])
ax.set_ylim(0.2, 1.02)
ax.set_title("D. Heterogeneidade por fold em $k=1$ positivo")
ax.set_ylabel("Cobertura média da classe 1")

fig.tight_layout()
fig.savefig("figura_conformal_pos_cal.png", dpi=300)
fig.savefig("figura_conformal_pos_cal.pdf")
print("figuras salvas")
