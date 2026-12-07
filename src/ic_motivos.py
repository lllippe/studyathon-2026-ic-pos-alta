"""Investigação 002 — pedido 16: motivos (cidpri) das reinternações e das internações com óbito, 12 meses após o
landmark de 3 meses (coorte original 07/2022–09/2024), por grupo (a_previo, b_iniciou, c_nao_recebeu), na coorte
toda e no subgrupo robusto (incl_pelo_passado). Cox ajustado (covariáveis do pedido 7) para reinternação por qualquer
causa e por causa cardiovascular/relacionada (categorias 1+2+3). Covariáveis basais b × c no subgrupo robusto.
Só agregados; células <10 suprimidas; atribuição Nexus.

Categorias (cidpri, CID-10 sem ponto):
 1 IC: I50*
 2 outras cardiovasculares: I00–I99 exceto I50 (subcategorias: FA/flutter I48; isquêmica I20–I25; AVC I60–I69;
   hipertensivas I10–I15; demais I)
 3 relacionadas à descompensação: N17; N18–N19; E86–E87; J12–J18; J44; J96; R06; R60
 4 diabetes: E10–E14
 5 outras
 6 sem CID: cidpri nulo, vazio ou '0000'
Uso: python src/ic_motivos.py
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from ic_comum import DER, OUT, carrega, grupo, prop_ci, rodape, salva_csv, sup
from ic_cox import prepara

warnings.filterwarnings("ignore")


def categoria(c):
    if c is None or (isinstance(c, float) and np.isnan(c)) or str(c).strip() in ("", "0000"):
        return "6 sem CID", "6 sem CID"
    c = str(c).upper()
    l3 = c[:3]
    if l3 == "I50":
        return "1 IC (I50)", "1 IC (I50)"
    if c[0] == "I":
        sub = ("2a FA/flutter (I48)" if l3 == "I48" else "2b isquêmica (I20–I25)" if "I20" <= l3 <= "I25"
               else "2c AVC (I60–I69)" if "I60" <= l3 <= "I69" else "2d hipertensivas (I10–I15)" if "I10" <= l3 <= "I15"
               else "2e demais cardiovasculares")
        return "2 outras cardiovasculares", sub
    if l3 in ("N17", "N18", "N19", "E86", "E87", "J44", "J96", "R06", "R60") or "J12" <= l3 <= "J18":
        sub = ("3a IRA (N17)" if l3 == "N17" else "3b DRC (N18–N19)" if l3 in ("N18", "N19")
               else "3c hidroeletrolíticos (E86–E87)" if l3 in ("E86", "E87") else "3d pneumonia (J12–J18)" if "J12" <= l3 <= "J18"
               else "3e DPOC/IRpA (J44/J96)" if l3 in ("J44", "J96") else "3f dispneia/edema (R06/R60)")
        return "3 relacionadas à descompensação", sub
    if "E10" <= l3 <= "E14":
        return "4 diabetes (E10–E14)", "4 diabetes (E10–E14)"
    return "5 outras", "5 outras"


df = carrega()
df["g3"] = grupo(df, 3)
lm = df[df.ob_pre3.isna()].copy()
inter = pd.read_parquet(DER / "ic_internacoes.parquet", columns=["patient_id", "atendimento_id", "dt_in", "dt_out", "cid", "obito"])
inter = inter.merge(lm[["patient_id", "g3", "L3", "fim3", "incl_pelo_passado"]], on="patient_id")
for c in ("dt_in", "dt_out", "L3", "fim3"):
    inter[c] = pd.to_datetime(inter[c])
L12 = inter.L3 + pd.DateOffset(months=12)
cat = inter.cid.map(categoria)
inter["cat"], inter["sub"] = cat.str[0], cat.str[1]
re_ = inter[(inter.dt_in >= inter.L3) & (inter.dt_in < L12)]                    # reinternações (AIH distintas)
ob_ = inter[inter.obito & (inter.dt_out >= inter.L3) & (inter.dt_out <= inter.fim3)]  # AIH com óbito no seguimento
print("AIHs de reinternação:", sup(len(re_)), "| AIHs com óbito:", sup(len(ob_)))
print("cidpri '0000' ou vazio nas reinternações:", sup(int((re_.cat == "6 sem CID").sum())))

CATS = ["1 IC (I50)", "2 outras cardiovasculares", "3 relacionadas à descompensação", "4 diabetes (E10–E14)", "5 outras", "6 sem CID"]


def distrib(aih, base, rotulo_tipo):
    rows = []
    for pop, (msk_a, msk_b) in {"coorte toda": (slice(None), slice(None)),
                                "subgrupo robusto": ("incl_pelo_passado", "incl_pelo_passado")}.items():
        A = aih if pop == "coorte toda" else aih[aih.incl_pelo_passado]
        B = base if pop == "coorte toda" else base[base.incl_pelo_passado]
        for g in ["a_previo", "b_iniciou", "c_nao_recebeu"]:
            ag, bg = A[A.g3 == g], B[B.g3 == g]
            tot = len(ag)
            for nivel, col, lista in [("categoria", "cat", CATS), ("subcategoria", "sub", sorted(A["sub"].unique()))]:
                for k in lista:
                    x = ag[ag[col] == k]
                    if nivel == "subcategoria" and k == x["cat"].iloc[0] if len(x) else False:
                        continue
                    npac = x.patient_id.nunique()
                    rows.append({"tipo": rotulo_tipo, "populacao": pop, "grupo": g, "nivel": nivel, "categoria": k,
                                 "n_internacoes": sup(len(x)), "pct_das_internacoes": prop_ci(len(x), tot) if tot >= 10 else "supr.",
                                 "n_pacientes_grupo": sup(len(bg)), "n_pacientes_com_>=1": sup(npac),
                                 "pct_pacientes_com_>=1_ic95": prop_ci(npac, len(bg)),
                                 "_x": len(x), "_tot": tot})
    return pd.DataFrame(rows)


ta = distrib(re_, lm, "reinternação (todas as causas)")
tb = distrib(ob_, lm, "diagnóstico principal da internação com óbito — NÃO é causa básica do óbito (SIM não disponível)")
for t, nome in [(ta, "agente1_16_motivos_reinternacao.csv"), (tb, "agente1_16_motivos_internacao_obito.csv")]:
    salva_csv(t.drop(columns=["_x", "_tot"]), nome)
show = lambda t: t[t.nivel == "categoria"][["populacao", "grupo", "categoria", "n_internacoes", "pct_das_internacoes", "pct_pacientes_com_>=1_ic95"]]
print("\n== (a) Reinternações\n", show(ta).to_string(index=False))
print("\n== (b) Internações com óbito\n", show(tb).to_string(index=False))
print("\n  subcategorias (coorte toda, c):")
print(ta[(ta.nivel == "subcategoria") & (ta.populacao == "coorte toda") & (ta.grupo.isin(["b_iniciou", "c_nao_recebeu"]))]
      [["grupo", "categoria", "n_internacoes", "pct_das_internacoes"]].to_string(index=False))

# ---------------- (c) Cox para reinternação por qualquer causa e CV/relacionada
cvrel = re_[re_.cat.isin(CATS[:3])].groupby("patient_id").dt_in.min()
anyr = re_.groupby("patient_id").dt_in.min()
res = []
for pop, sub in [("coorte toda", None), ("subgrupo robusto", "incl_pelo_passado")]:
    X, drop = prepara(3, sub)
    base = df.loc[X.index]
    L, fim = pd.to_datetime(base.L3), pd.to_datetime(base.fim3)
    for desf, serie in [("reinternação qualquer causa", anyr), ("reinternação CV ou relacionada (cat. 1+2+3)", cvrel)]:
        t_ev = base.patient_id.map(serie)
        t_ev = pd.to_datetime(t_ev).where(pd.to_datetime(t_ev) <= fim)
        Xd = X.copy()
        Xd["E"] = t_ev.notna().astype(int).values
        Xd["T"] = np.where(t_ev.notna(), (t_ev - L).dt.days, (fim - L).dt.days).astype(float) + 0.5
        for nm, cols in [("bruto", ["T", "E", "iniciou_terapia"]), ("ajustado", list(Xd.columns))]:
            m = CoxPHFitter().fit(Xd[cols], "T", "E")
            s = m.summary.loc["iniciou_terapia"]
            res.append({"populacao": pop, "desfecho": desf, "modelo": nm, "n": sup(len(Xd)), "eventos": sup(int(Xd.E.sum())),
                        "n_iniciou": sup(int(Xd.iniciou_terapia.sum())),
                        "eventos_iniciou": sup(int(Xd.E[Xd.iniciou_terapia == 1].sum())),
                        "HR_b_vs_c": round(s["exp(coef)"], 3), "IC95_inf": round(s["exp(coef) lower 95%"], 3),
                        "IC95_sup": round(s["exp(coef) upper 95%"], 3), "p": f"{s['p']:.3g}"})
tc = pd.DataFrame(res)
salva_csv(tc, "agente1_16_cox_reinternacao.csv")
print("\n== (c) Cox\n", tc.to_string(index=False))

# ---------------- (d) covariáveis basais b × c no subgrupo robusto
rb = lm[lm.incl_pelo_passado & lm.g3.isin(["b_iniciou", "c_nao_recebeu"])]
rows = []


def smd(a, b):
    s = np.sqrt((a.var() + b.var()) / 2)
    return round((a.mean() - b.mean()) / s, 3) if s > 0 else np.nan


B, C = rb[rb.g3 == "b_iniciou"], rb[rb.g3 == "c_nao_recebeu"]
for lab, f in [("idade (anos)", lambda x: x.idade), ("sexo masculino (0/1)", lambda x: (x.sexo == "MASCULINO").astype(float)),
               ("AIHs nos 12 m anteriores", lambda x: x.n_int_12m_prev.astype(float)),
               (">=1 AIH nos 12 m anteriores (0/1)", lambda x: (x.n_int_12m_prev > 0).astype(float)),
               ("diárias de UTI no episódio índice", lambda x: x.ep_uti.astype(float)),
               ("UTI no episódio índice (0/1)", lambda x: (x.ep_uti > 0).astype(float)),
               ("diárias no episódio índice", lambda x: x.ep_diarias.astype(float)),
               ("nº de grupos cardiometabólicos antes de 2022", lambda x: x.n_grupos_antes22.fillna(0).astype(float)),
               ("diabetes teve_e10_e14 (0/1)", lambda x: x.teve_e10_e14.astype(float)),
               ("cardiopatia isquêmica teve_i20_i25 (0/1)", lambda x: x.teve_i20_i25.astype(float))]:
    b, c = f(B), f(C)
    binario = set(pd.unique(pd.concat([b, c]).dropna())) <= {0.0, 1.0}
    if binario:
        vb = prop_ci(int(b.sum()), len(b)); vc = prop_ci(int(c.sum()), len(c))
    else:
        vb = f"média {b.mean():.2f}; mediana {b.median():.0f} (IQR {b.quantile(.25):.0f}–{b.quantile(.75):.0f})"
        vc = f"média {c.mean():.2f}; mediana {c.median():.0f} (IQR {c.quantile(.25):.0f}–{c.quantile(.75):.0f})"
    rows.append({"covariavel": lab, f"b_iniciou (n={sup(len(B))})": vb, f"c_nao_recebeu (n={sup(len(C))})": vc,
                 "diferenca_padronizada_SMD": smd(b, c)})
td = pd.DataFrame(rows)
salva_csv(td, "agente1_16_covariaveis_robusto.csv")
print("\n== (d) Covariáveis basais (subgrupo robusto)\n", td.to_string(index=False))

# ---------------- gráfico: barras empilhadas (categorias) por grupo
cores = {"1 IC (I50)": "#e4572e", "2 outras cardiovasculares": "#f4a259", "3 relacionadas à descompensação": "#3a86ff",
         "4 diabetes (E10–E14)": "#8ac926", "5 outras": "#9aa5b1", "6 sem CID": "#d9d9d9", "células <10 (agrupadas)": "#ffffff"}
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
glab = {"a_previo": "(a) prévio", "b_iniciou": "(b) iniciou", "c_nao_recebeu": "(c) não recebeu"}
for ax, (t, tit) in zip(axs, [(ta, "Reinternações (todas as causas)"),
                              (tb, "Internações com óbito hospitalar\n(diagnóstico principal da internação — NÃO é causa básica; SIM não disponível)")]):
    tt = t[t.nivel == "categoria"]
    xl, x = [], 0
    for pop in ["coorte toda", "subgrupo robusto"]:
        for g in ["a_previo", "b_iniciou", "c_nao_recebeu"]:
            s = tt[(tt.populacao == pop) & (tt.grupo == g)]
            tot = s._tot.iloc[0]
            xl.append(f"{glab[g]}\n{'toda' if pop == 'coorte toda' else 'robusto'}\nn={sup(tot)}")
            if tot < 10:
                x += 1
                continue
            bottom, small = 0, 0
            for k in CATS:
                v = int(s[s.categoria == k]._x.iloc[0])
                if 0 < v < 10:
                    small += v
                    continue
                ax.bar(x, 100 * v / tot, bottom=bottom, color=cores[k], edgecolor="white",
                       label=k if (x == 0 and ax is axs[0]) else None)
                if v / tot >= 0.06:
                    ax.text(x, bottom + 50 * v / tot, f"{100 * v / tot:.0f}%", ha="center", va="center", fontsize=7)
                bottom += 100 * v / tot
            if small:
                ax.bar(x, 100 * small / tot, bottom=bottom, color="white", edgecolor="#444444", hatch="//")
            x += 1
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, fontsize=7)
    ax.axvline(2.5, color="black", lw=.6)
    ax.set_title(tit, fontsize=9)
axs[0].set_ylabel("% das internações (AIH distintas) em 12 meses após o landmark")
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=cores[k]) for k in CATS]
labels = list(CATS)
handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#444444", hatch="//"))
labels.append("categorias com <10 (agrupadas)")
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.07))
fig.suptitle("Motivo (CID principal) das reinternações e das internações com óbito após a 1ª internação por IC — coorte 07/2022–09/2024", fontsize=11)
rodape(fig, "Categoria 3 = N17, N18–N19, E86–E87, J12–J18, J44, J96, R06, R60. 'robusto' = critério de entrada da Nexus cumprido antes do índice. "
            "Grupos com n<10 sem barra.")
fig.tight_layout(rect=(0, 0.16, 1, 0.94))
fig.savefig(OUT / "agente1_16_motivos_categorias.png", dpi=150)
plt.close(fig)
