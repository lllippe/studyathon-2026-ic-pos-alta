"""Investigação 003 — pedido 1: "censura silenciosa".
Proporção da coorte (alta 07/2022–12/2024) SEM nenhum registro na Nexus (qualquer base) após a alta, em 6 e 12 meses
e até o fim dos dados (2025-12-31), por exposição (APAC de sacubitril-valsartana/dapagliflozina-I50 em 3 meses) e idade.
Registro após a alta: AIH com dt_in > alta, ou competência SIA > mês da alta (estrito; competência do próprio mês
da alta é ambígua e entra só na sensibilidade). Óbito hospitalar observado em H é contado à parte.
Só agregados; células <10 suprimidas; atribuição Nexus.
Uso: python src/ic003_censura.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic003_comum import OUT, carrega, prop_ci, rodape, salva_csv, sup

df = carrega()
alta = df.ep_out
FIM = pd.Timestamp("2025-12-31")
H = {"6 meses": pd.DateOffset(months=6), "12 meses": pd.DateOffset(months=12), "até o fim dos dados": None}


def status(d, h, col="first_pos"):
    lim = (d.ep_out + H[h]) if H[h] is not None else pd.Series(FIM, index=d.index)
    ob = d.t_obito_hosp.notna() & (d.t_obito_hosp <= lim)
    rec = d[col].notna() & (d[col] <= lim)
    sem = ~ob & ~rec
    return ob, sem


EXPO = {"a_previo": "(a) uso prévio", "b_iniciou_3m": "(b) com dispensação em 3 m",
        "c_nao_recebeu_3m": "(c) sem dispensação em 3 m"}
rows = []
grupos = [("Total", df)]
grupos += [(f"Exposição: {EXPO[g]}", d) for g, d in df.groupby("grupo_expo")]
grupos += [(f"Idade: {f}", d) for f, d in df.groupby("faixa", observed=True)]
grupos += [("Critério Nexus cumprido antes do índice", df[df.incl_pelo_passado]),
           ("Critério Nexus NÃO cumprido antes do índice", df[~df.incl_pelo_passado])]
grupos += [(f"Ano da alta: {a}", d) for a, d in df.groupby(df.ep_out.dt.year)]
for nome, d in grupos:
    r = {"grupo": nome, "n": sup(len(d))}
    for h in H:
        ob, sem = status(d, h)
        r[f"obito_hosp_{h}"] = prop_ci(int(ob.sum()), len(d))
        r[f"sem_registro_{h}"] = prop_ci(int(sem.sum()), len(d))
        r[f"_sem_{h}"] = sem.mean()
    for h in ["12 meses"]:
        _, sem2 = status(d, h, "first_pos_sem_am")
        r["sem_registro_12m_ignorando_APAC_medicamentos(sia_am)"] = prop_ci(int(sem2.sum()), len(d))
        _, sem3 = status(d, h, "first_pos_incl_mes")
        r["sem_registro_12m_contando_competencia_do_mes_da_alta"] = prop_ci(int(sem3.sum()), len(d))
    rows.append(r)
t = pd.DataFrame(rows)
pub = t[[c for c in t if not c.startswith("_")]]
print(pub.to_string(index=False))
salva_csv(pub, "agente1_1_censura_silenciosa.csv")

# seguimento disponível até o fim dos dados
fu = (FIM - alta).dt.days / 30.44
print(f"\nSeguimento até 2025-12-31 (meses): mediana {fu.median():.1f}, mín {fu.min():.1f}, máx {fu.max():.1f}")

# gráfico
sel = t[t.grupo.str.startswith(("Total", "Exposição", "Idade"))]
fig, ax = plt.subplots(figsize=(10, 5.5))
y = np.arange(len(sel))
w = 0.27
for i, (h, cor) in enumerate(zip(H, ["#9aa5b1", "#3a86ff", "#1f3b6f"])):
    v = 100 * sel[f"_sem_{h}"].values
    ax.barh(y + (i - 1) * w, v, height=w, color=cor, label=f"sem registro em {h}" if h != "até o fim dos dados" else "sem registro até 12/2025")
    for yy, vv in zip(y + (i - 1) * w, v):
        ax.text(vv + 0.3, yy, f"{vv:.1f}".replace(".", ","), va="center", fontsize=7)
ax.set_yticks(y)
ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(sel.grupo, sel.n)], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("% da coorte sem nenhum registro SIA/SIH após a alta e sem óbito hospitalar observado")
ax.set_title("“Censura silenciosa”: pacientes que somem da Nexus após a 1ª alta por IC\n"
             "Coorte índice, alta 07/2022–12/2024 (n=22.700)", fontsize=11)
ax.set_xlim(0, 100 * sel[[f"_sem_{h}" for h in H]].values.max() * 1.25)
ax.legend(fontsize=8, loc="center right")
rodape(fig, "Registro = AIH com internação após a alta ou competência SIA posterior ao mês da alta. "
       "Ausência de registro pode ser óbito fora do hospital, atendimento na atenção básica/fora do SUS ou mudança.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "agente1_1_censura_silenciosa.png", dpi=150)
plt.close(fig)
