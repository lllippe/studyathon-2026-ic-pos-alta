"""Investigação 003 — pedidos 2 a 6: dataset, Tabela 1, modelos de predição na alta (logística com spline de idade,
escore de pontos, LightGBM), validação temporal (treino: altas 07/2022–12/2023; teste: altas 2024), concentração de
risco por decil, curva de decisão e SHAP agregado.

Desfecho principal: reinternação com AIH I50* ou óbito hospitalar (qualquer AIH) em 12 meses após a alta do episódio
índice. Secundário: o mesmo em 90 dias. Preditores: só informação registrada até a alta (ver ic003_coorte.py).

Regras (Termos Nexus v1.0): o console e os arquivos da pasta da investigação têm SÓ agregados (células <10 suprimidas);
modelos e predições individuais ficam em dados/nexus/derivados/ (não compartilhar). SHAP apenas agregado.
Uso (WSL): LD_LIBRARY_PATH=~/.venvs/dasa/lib/gomp python src/ic_modelo.py
"""
import pickle
import warnings

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import brier_score_loss, roc_auc_score

from ic003_comum import DER, OUT, carrega, rodape, salva_csv, sup

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(2026)
NBOOT = 2000

# =============================================================== dataset
df = carrega()
d = pd.DataFrame(index=df.index)
d["y"] = df.y_12m.astype(int)
d["y90"] = df.y_90.astype(int)
d["treino"] = df.treino
d["idade"] = df.idade.astype(float)
d["sexo"] = np.where(df.sexo_aih.fillna(df.sexo_pac).str.upper().str.startswith("M"), "M", "F")
rc = df.raca_aih.fillna("N/A").str.upper()
d["raca"] = np.select([rc == "BRANCA", rc == "PARDA", rc == "PRETA"], ["Branca", "Parda", "Preta"], "Outras_NA")
d["regiao"] = df.regiao.fillna("Ignorada")
d["cid_sub"] = np.select([df.cid == "I500", df.cid == "I501", df.cid == "I509"], ["I500", "I501", "I509"], "I50_outro")
d["log_diarias"] = np.log1p(df.ep_diarias.astype(float))
d["uti_any"] = (df.ep_uti > 0).astype(int)
d["log_uti"] = np.log1p(df.ep_uti.astype(float))
d["log_val"] = np.log1p(df.ep_val.astype(float))
d["transf"] = (df.n_aih_ep > 1).astype(int)
d["eco_idx"] = df.eco_idx.astype(int)
FLAGS = ["dm", "obes", "has", "dic", "avc", "art", "ven", "reum", "outcv", "febre_reum", "k760", "k758", "e282",
         "drc", "fa", "dpoc", "dialise", "sac", "dapa"]
for f in FLAGS:
    d[f"hx_{f}"] = df[f"hx6_{f}"].astype(int)
d["n_aih_6m"] = df.n_aih_6m.astype(float)
d["n_aih_6m_c"] = np.minimum(df.n_aih_6m, 2).astype(int).astype(str)
d["log_diarias_aih_6m"] = np.log1p(df.diarias_aih_6m.astype(float))
d["meses_bpai_6m"] = df.n6_meses_bpai.astype(float)
d["log_consultas_6m"] = np.log1p(df.n6_consultas.astype(float))
d["meses_apac_med_6m"] = df.n6_meses_apac_med.astype(float)
d["n_grupos_antes22"] = df.n_grupos_antes22.fillna(0).astype(float)
d["log_datas_antes22"] = np.log1p(df.n_datas_antes22.fillna(0).astype(float))
d["incl_pelo_passado"] = df.incl_pelo_passado.astype(bool)  # só para análise de subgrupo, NÃO é preditor
d["alta_ate_set24"] = df.ep_out <= "2024-09-30"
tr, te = d[d.treino], d[~d.treino]

# flags raras (<50 positivos no treino) saem do modelo
FL_OK = [f"hx_{f}" for f in FLAGS if tr[f"hx_{f}"].sum() >= 50]
FL_OUT = [f"hx_{f}" for f in FLAGS if f"hx_{f}" not in FL_OK]
NUM = ["log_diarias", "uti_any", "log_uti", "log_val", "transf", "eco_idx", "n_aih_6m", "log_diarias_aih_6m",
       "meses_bpai_6m", "log_consultas_6m", "meses_apac_med_6m", "n_grupos_antes22", "log_datas_antes22"]
CAT = ["sexo", "raca", "regiao", "cid_sub"]
print(f"== Dataset: treino {sup(len(tr))} (eventos {sup(tr.y.sum())}; {100 * tr.y.mean():.1f}%), "
      f"teste {sup(len(te))} (eventos {sup(te.y.sum())}; {100 * te.y.mean():.1f}%)")
print(f"   90 d: treino {100 * tr.y90.mean():.1f}%, teste {100 * te.y90.mean():.1f}%")
print(f"   flags fora do modelo (<50 positivos no treino): {FL_OUT}")

# ---------------------------------------------------------- dicionário de preditores + cobertura
DEF = {
    "idade": "nu_idade da AIH índice (anos)", "sexo": "nm_sexo da AIH índice (fallback: pacientes.sexo)",
    "raca": "nm_racacor da AIH índice: Branca/Parda/Preta/Outras_NA (Amarela, Indígena, N/A)",
    "regiao": "região da UF de residência da AIH índice", "cid_sub": "subcategoria CID da AIH índice (I500/I501/I509/outro)",
    "log_diarias": "log(1+diárias do episódio índice)", "uti_any": "≥1 diária de UTI no episódio índice",
    "log_uti": "log(1+diárias de UTI do episódio índice)", "log_val": "log(1+valor total das AIHs do episódio índice, R$)",
    "transf": "episódio índice com AIH encadeada (transferência/continuação ≤1 dia)",
    "eco_idx": "ecocardiograma (SIGTAP 02050100*) registrado em AIH do episódio índice",
    "n_aih_6m": "nº de AIHs (qualquer causa) com dt_in nos 6 m antes do índice, fora do episódio",
    "n_aih_6m_c": "idem, categorizado 0/1/2+ (escore)",
    "log_diarias_aih_6m": "log(1+diárias dessas AIHs)", "meses_bpai_6m": "nº de competências com BPA-I (sia_bi) na janela SIA",
    "log_consultas_6m": "log(1+nº de registros SIGTAP 0301010072 consulta médica em atenção especializada) na janela SIA",
    "meses_apac_med_6m": "nº de competências com APAC de medicamento (sia_am, qualquer) na janela SIA",
    "n_grupos_antes22": "pacientes.n_grupos_cardiometabolicos_distintos_antes_2022",
    "log_datas_antes22": "log(1+pacientes.n_datas_evento_cardiometabolico_antes_2022)",
}
LAB = {"dm": "E10–E14", "obes": "E65–E68", "has": "I10–I15", "dic": "I20–I25", "avc": "I60–I69", "art": "I70–I79",
       "ven": "I80–I89", "reum": "I05–I09", "outcv": "I95–I99", "febre_reum": "I00–I02", "k760": "K76.0", "k758": "K75.8",
       "e282": "E28.2", "drc": "cidpri N18/N19", "fa": "cidpri I48", "dpoc": "cidpri J44",
       "dialise": "procedimento SIGTAP 030501* (tratamento em nefrologia)", "sac": "APAC sacubitril-valsartana",
       "dapa": "APAC dapagliflozina (qualquer CID)"}
for f in FLAGS:
    DEF[f"hx_{f}"] = f"{LAB[f]} em qualquer registro da janela pré-alta (SIH: AIH com dt_in em [índice−6 m, alta]; SIA: competência em [mês índice−6 m, mês alta−1])"
cob = []
for v, txt in DEF.items():
    s_ = d[v]
    r = {"preditor": v, "definicao": txt, "no_modelo": "sim" if (v not in FL_OUT and v != "n_aih_6m_c") else ("escore" if v == "n_aih_6m_c" else "não (<50 positivos no treino)"),
         "cobertura_nao_ausente_pct": f"{100 * s_.notna().mean():.1f}"}
    if set(pd.unique(s_.dropna())) <= {0, 1}:
        r["resumo_treino"] = f"{sup(int(tr[v].sum()))} ({100 * tr[v].mean():.1f}%)" if not 0 < tr[v].sum() < 10 else "<10"
        r["resumo_teste"] = f"{sup(int(te[v].sum()))} ({100 * te[v].mean():.1f}%)" if not 0 < te[v].sum() < 10 else "<10"
    elif s_.dtype == object:
        r["resumo_treino"] = "; ".join(f"{k}: {sup(n)}" for k, n in tr[v].value_counts().items())
        r["resumo_teste"] = "; ".join(f"{k}: {sup(n)}" for k, n in te[v].value_counts().items())
    else:
        q = lambda x: f"mediana {x.median():.2f} [IQR {x.quantile(.25):.2f}–{x.quantile(.75):.2f}]; % >0: {100 * (x > 0).mean():.1f}"
        r["resumo_treino"], r["resumo_teste"] = q(tr[v]), q(te[v])
    cob.append(r)
salva_csv(pd.DataFrame(cob), "agente1_2_preditores_definicao_cobertura.csv")

# ---------------------------------------------------------- Tabela 1
def t1_col(x):
    out = {"n": sup(len(x))}
    out["idade, mediana [IQR]"] = f"{x.idade.median():.0f} [{x.idade.quantile(.25):.0f}–{x.idade.quantile(.75):.0f}]"
    for cat in ["sexo", "raca", "regiao", "cid_sub"]:
        for k in sorted(d[cat].unique()):
            n = int((x[cat] == k).sum())
            out[f"{cat}: {k}"] = f"{sup(n)} ({100 * n / len(x):.1f}%)" if not 0 < n < 10 else "<10"
    out["diárias episódio índice, mediana [IQR]"] = (lambda v: f"{v.median():.0f} [{v.quantile(.25):.0f}–{v.quantile(.75):.0f}]")(np.expm1(x.log_diarias))
    for b in ["uti_any", "transf", "eco_idx"] + FL_OK:
        n = int(x[b].sum())
        out[b] = f"{sup(n)} ({100 * n / len(x):.1f}%)" if not 0 < n < 10 else "<10"
    for k in ["0", "1", "2"]:
        n = int((x.n_aih_6m_c == k).sum())
        out[f"AIHs 6 m antes: {k}{'+' if k == '2' else ''}"] = f"{sup(n)} ({100 * n / len(x):.1f}%)" if not 0 < n < 10 else "<10"
    v = np.expm1(x.log_val)
    out["valor AIH episódio índice R$, mediana [IQR]"] = f"{v.median():,.0f} [{v.quantile(.25):,.0f}–{v.quantile(.75):,.0f}]"
    out["meses com BPA-I 6 m, mediana [IQR]"] = f"{x.meses_bpai_6m.median():.0f} [{x.meses_bpai_6m.quantile(.25):.0f}–{x.meses_bpai_6m.quantile(.75):.0f}]"
    out["≥1 consulta especializada 6 m"] = f"{100 * (x.log_consultas_6m > 0).mean():.1f}%"
    out["n_grupos antes de 2022 ≥1"] = f"{100 * (x.n_grupos_antes22 > 0).mean():.1f}%"
    out["critério Nexus cumprido antes do índice (não preditor)"] = f"{100 * x.incl_pelo_passado.mean():.1f}%"
    out["desfecho 12 m"] = f"{sup(int(x.y.sum()))} ({100 * x.y.mean():.1f}%)"
    out["desfecho 90 d"] = f"{sup(int(x.y90.sum()))} ({100 * x.y90.mean():.1f}%)"
    return out


t1 = pd.DataFrame({"treino (alta 07/2022–12/2023)": t1_col(tr), "teste (alta 2024)": t1_col(te),
                   "com evento 12 m (todos)": t1_col(d[d.y == 1]), "sem evento 12 m (todos)": t1_col(d[d.y == 0])})
t1.index.name = "variavel"
salva_csv(t1.reset_index(), "agente1_2_tabela1.csv")
comp = pd.DataFrame({"componente": ["reinternação I50 12 m", "óbito hospitalar 12 m", "reinternação I50 90 d", "óbito hospitalar 90 d"],
                     "treino": [f"{100 * df.loc[d.treino, c].mean():.1f}%" for c in ["y_reint_ic_12m", "y_obito_12m", "y_reint_ic_90", "y_obito_90"]],
                     "teste": [f"{100 * df.loc[~d.treino, c].mean():.1f}%" for c in ["y_reint_ic_12m", "y_obito_12m", "y_reint_ic_90", "y_obito_90"]]})
salva_csv(comp, "agente1_2_componentes_desfecho.csv")
print(comp.to_string(index=False))

# =============================================================== (a) logística com spline de idade
rhs = "cr(idade, df=4) + " + " + ".join([f"C({c})" for c in CAT] + NUM + FL_OK)
f_main = "y ~ " + rhs
m_log = smf.glm(f_main, data=tr, family=sm.families.Binomial()).fit()
coef = pd.DataFrame({"termo": m_log.params.index, "beta": m_log.params.values, "OR": np.exp(m_log.params.values),
                     "IC95_inf": np.exp(m_log.conf_int()[0].values), "IC95_sup": np.exp(m_log.conf_int()[1].values),
                     "p": m_log.pvalues.values}).round(4)
salva_csv(coef, "agente1_3_logistica_coeficientes.csv")
print(f"\n== Logística: {len(m_log.params)} parâmetros; eventos/parâmetro no treino = {tr.y.sum() / len(m_log.params):.0f}")

# =============================================================== (b) escore de pontos
sc = d.copy()
sc["idade_c"] = pd.cut(sc.idade, [17, 49, 64, 74, 84, 200], labels=["18-49", "50-64", "65-74", "75-84", "85+"]).astype(str)
sc["diarias_c"] = pd.cut(np.expm1(sc.log_diarias), [-1, 7, 14, 1e9], labels=["0-7", "8-14", "15+"]).astype(str)
sc["bpai_c"] = pd.cut(sc.meses_bpai_6m, [-1, 0, 3, 99], labels=["0", "1-3", "4-6"]).astype(str)
sc["consultas_c"] = pd.cut(np.expm1(sc.log_consultas_6m).round(), [-1, 0, 2, 1e9], labels=["0", "1-2", "3+"]).astype(str)
sc["grupos22_c"] = pd.cut(sc.n_grupos_antes22, [-1, 0, 1, 99], labels=["0", "1", "2+"]).astype(str)
sc["apacmed_c"] = (sc.meses_apac_med_6m > 0).astype(int)
CANDS = ["C(idade_c, Treatment('18-49'))", "C(sexo)", "C(regiao, Treatment('Sudeste'))", "C(diarias_c, Treatment('0-7'))",
         "uti_any", "transf", "eco_idx", "C(n_aih_6m_c, Treatment('0'))", "C(bpai_c, Treatment('0'))",
         "C(consultas_c, Treatment('0'))", "C(grupos22_c, Treatment('0'))", "apacmed_c"] + FL_OK
sctr = sc[sc.treino]
full = smf.glm("y ~ " + " + ".join(CANDS), data=sctr, family=sm.families.Binomial()).fit()
keep = []
for t in CANDS:  # teste de Wald conjunto por variável; mantém p < 0,001 (parcimônia)
    cols = [i for i, n in enumerate(full.params.index) if n.startswith(t) or n == t]
    R = np.zeros((len(cols), len(full.params)))
    for j, c in enumerate(cols):
        R[j, c] = 1
    p = float(full.wald_test(R, scalar=True).pvalue)
    if p < 0.001:
        keep.append(t)
m_sc = smf.glm("y ~ " + " + ".join(keep), data=sctr, family=sm.families.Binomial()).fit()
B = 0.25  # 1 ponto = 0,25 no log-odds (OR ≈ 1,28)
pts = (m_sc.params.drop("Intercept") / B).round().astype(int)
tab_pts = pd.DataFrame({"termo": pts.index, "beta_treino": m_sc.params.drop("Intercept").round(4).values,
                        "OR": np.exp(m_sc.params.drop("Intercept")).round(3).values, "pontos": pts.values})
from patsy import dmatrix  # noqa: E402

X_sc = dmatrix(" + ".join(keep), sc, return_type="dataframe")
assert set(pts.index) == set(X_sc.columns.drop("Intercept")), "colunas do escore não batem"
sc["pontos"] = X_sc[pts.index].values @ pts.values
cal_sc = smf.glm("y ~ pontos", data=sc[sc.treino], family=sm.families.Binomial()).fit()
d["p_score"] = cal_sc.predict(sc)
d["pontos"] = sc.pontos
salva_csv(tab_pts, "agente1_3_escore_pontos.csv")
print(f"\n== Escore: variáveis mantidas (Wald p<0,001): {len(keep)}; pontuação mín–máx possível "
      f"{pts.clip(upper=0).sum()} a {pts.clip(lower=0).sum()}; calibração: logit(p) = {cal_sc.params['Intercept']:.3f} + "
      f"{cal_sc.params['pontos']:.4f}×pontos")
print(tab_pts.to_string(index=False))
# risco observado por faixa de pontos (agregado; faixas com <10 suprimidas)
sc["pfx"] = pd.cut(sc.pontos, [-99, 0, 2, 4, 6, 8, 10, 99], labels=["≤0", "1–2", "3–4", "5–6", "7–8", "9–10", "≥11"])
rows = []
for k, g in sc.groupby("pfx", observed=False):
    for nm, gg in [("treino", g[g.treino]), ("teste", g[~g.treino])]:
        rows.append({"faixa_pontos": k, "amostra": nm, "n": sup(len(gg)),
                     "eventos": sup(int(gg.y.sum())),
                     "risco_observado_%": f"{100 * gg.y.mean():.1f}" if len(gg) >= 10 and not 0 < gg.y.sum() < 10 else "supr.",
                     "risco_predito_medio_%": f"{100 * d.loc[gg.index, 'p_score'].mean():.1f}" if len(gg) >= 10 else "supr."})
salva_csv(pd.DataFrame(rows), "agente1_3_escore_risco_por_faixa.csv")

# =============================================================== (c) LightGBM
FEAT = ["idade"] + CAT + NUM + FL_OK
Xl = d[FEAT].copy()
for c in CAT:
    Xl[c] = Xl[c].astype("category")
Xtr, Xte = Xl[d.treino], Xl[~d.treino]
best = None
grid = [(nl, mcs, lr) for nl in (7, 15, 31) for mcs in (50, 200) for lr in (0.03,)]
cvres = []
for nl, mcs, lr in grid:
    prm = {"objective": "binary", "metric": "auc", "num_leaves": nl, "min_child_samples": mcs, "learning_rate": lr,
           "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
           "seed": 2026, "num_threads": 8}
    cv = lgb.cv(prm, lgb.Dataset(Xtr, tr.y), num_boost_round=2000, nfold=5, stratified=True, seed=2026,
                callbacks=[lgb.early_stopping(100, verbose=False)])
    auc, nr = cv["valid auc-mean"][-1], len(cv["valid auc-mean"])
    cvres.append({"num_leaves": nl, "min_child_samples": mcs, "learning_rate": lr, "n_rounds": nr, "AUC_CV5_treino": round(auc, 4)})
    if best is None or auc > best[0]:
        best = (auc, prm, nr)
salva_csv(pd.DataFrame(cvres), "agente1_3_lgbm_tuning_cv.csv")
gbm = lgb.train(best[1], lgb.Dataset(Xtr, tr.y), num_boost_round=best[2])
d["p_lgbm"] = gbm.predict(Xl)
print(f"\n== LightGBM melhor CV: AUC {best[0]:.4f}, leaves={best[1]['num_leaves']}, mcs={best[1]['min_child_samples']}, rounds={best[2]}")

d["p_log"] = m_log.predict(d)

# CV AUC da logística no treino (comparabilidade com a do LightGBM)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

cvp = np.zeros(len(tr))
for a, b in StratifiedKFold(5, shuffle=True, random_state=2026).split(tr, tr.y):
    mm = smf.glm(f_main, data=tr.iloc[a], family=sm.families.Binomial()).fit()
    cvp[b] = mm.predict(tr.iloc[b])
auc_cv_log = roc_auc_score(tr.y, cvp)

# =============================================================== métricas no teste temporal
MOD = {"Logística (spline de idade)": "p_log", "Escore de pontos": "p_score", "LightGBM": "p_lgbm"}
te = d[~d.treino]
idx_boot = [RNG.integers(0, len(te), len(te)) for _ in range(NBOOT)]


def boot_auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    v = [roc_auc_score(y[i], p[i]) for i in idx_boot]
    return np.percentile(v, [2.5, 97.5]), np.array(v)


def calib(y, p):
    lp = np.log(p / (1 - p))
    sl = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    it = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit()
    return it.params[0], it.conf_int()[0], sl.params[1], sl.conf_int()[1]


met, bvals = [], {}
for nome, col in MOD.items():
    y, p = te.y.values, te[col].values
    auc = roc_auc_score(y, p)
    ci, bvals[nome] = boot_auc(y, p)
    ci90, _ = boot_auc(te.y90.values, p)
    ii, ici, ss, sci = calib(y, p)
    rr = {"modelo": nome, "AUC_12m_teste": round(auc, 3), "AUC_IC95": f"{ci[0]:.3f}–{ci[1]:.3f}",
          "AUC_aparente_treino": round(roc_auc_score(d.loc[d.treino, "y"], d.loc[d.treino, col]), 3),
          "Brier_teste": round(brier_score_loss(y, p), 4),
          "Brier_referencia_prevalencia": round(brier_score_loss(y, np.full(len(y), d.loc[d.treino, "y"].mean())), 4),
          "calib_intercepto": f"{ii:.3f} ({ici[0]:.3f}–{ici[1]:.3f})", "calib_slope": f"{ss:.3f} ({sci[0]:.3f}–{sci[1]:.3f})",
          "risco_predito_medio_teste_%": round(100 * p.mean(), 1), "risco_observado_teste_%": round(100 * y.mean(), 1),
          "AUC_90d_teste": round(roc_auc_score(te.y90, p), 3), "AUC_90d_IC95": f"{ci90[0]:.3f}–{ci90[1]:.3f}"}
    s9 = te[te.alta_ate_set24]
    rr["AUC_12m_teste_altas_jan-set24"] = round(roc_auc_score(s9.y, s9[col]), 3)
    for lab, msk in [("criterio_antes", te.incl_pelo_passado), ("criterio_nao_antes", ~te.incl_pelo_passado)]:
        rr[f"AUC_12m_teste_{lab}"] = round(roc_auc_score(te.y[msk], te[col][msk]), 3)
    met.append(rr)
met = pd.DataFrame(met)
met.loc[met.modelo.str.startswith("Log"), "AUC_CV5_treino"] = round(auc_cv_log, 3)
met.loc[met.modelo == "LightGBM", "AUC_CV5_treino"] = round(best[0], 3)
dif = bvals["LightGBM"] - bvals["Logística (spline de idade)"]
dif2 = bvals["Escore de pontos"] - bvals["Logística (spline de idade)"]
print("\n== Métricas no teste temporal (altas 2024)")
print(met.T.to_string())
print(f"  ΔAUC LightGBM − logística (bootstrap pareado): {np.mean(dif):.3f} (IC95% {np.percentile(dif, 2.5):.3f} a {np.percentile(dif, 97.5):.3f})")
print(f"  ΔAUC escore − logística: {np.mean(dif2):.3f} (IC95% {np.percentile(dif2, 2.5):.3f} a {np.percentile(dif2, 97.5):.3f})")
met["dAUC_vs_logistica_IC95"] = ["—", f"{np.mean(dif2):.3f} ({np.percentile(dif2, 2.5):.3f} a {np.percentile(dif2, 97.5):.3f})",
                                 f"{np.mean(dif):.3f} ({np.percentile(dif, 2.5):.3f} a {np.percentile(dif, 97.5):.3f})"]
salva_csv(met, "agente1_3_metricas_teste.csv")

# sensibilidade: modelo treinado só no subgrupo robusto (critério Nexus cumprido antes do índice)
trr = tr[tr.incl_pelo_passado]
m_rob = smf.glm(f_main, data=trr, family=sm.families.Binomial()).fit()
ter = te[te.incl_pelo_passado]
auc_rob = roc_auc_score(ter.y, m_rob.predict(ter))
ci_rob = np.percentile([roc_auc_score(ter.y.values[i], m_rob.predict(ter).values[i])
                        for i in [RNG.integers(0, len(ter), len(ter)) for _ in range(500)]], [2.5, 97.5])
print(f"  Sensibilidade: logística treinada/testada só no subgrupo robusto: n treino {sup(len(trr))}, teste {sup(len(ter))}, "
      f"AUC {auc_rob:.3f} ({ci_rob[0]:.3f}–{ci_rob[1]:.3f})")
salva_csv(pd.DataFrame([{"analise": "logística treinada e testada só no subgrupo com critério Nexus cumprido antes do índice",
                         "n_treino": sup(len(trr)), "n_teste": sup(len(ter)), "eventos_teste": sup(int(ter.y.sum())),
                         "AUC_12m_teste": round(auc_rob, 3), "IC95_bootstrap500": f"{ci_rob[0]:.3f}–{ci_rob[1]:.3f}"}]),
          "agente1_3_sensibilidade_subgrupo_robusto.csv")

# sensibilidade: preditores com janela de 12 m (+ indicador de lookback incompleto)
d12 = d.copy()
d12["n_aih_12m"] = df.n_aih_12m.astype(float)
d12["n_aih_ic_12m"] = df.n_aih_ic_12m.astype(float)
d12["meses_bpai_12m"] = df.n12_meses_bpai.astype(float)
d12["log_consultas_12m"] = np.log1p(df.n12_consultas.astype(float))
d12["lookback_incompleto"] = (df.dt_in < "2023-01-01").astype(int)
for f in FL_OK:
    d12[f] = df[f"hx12_{f[3:]}"].astype(int)
f12 = ("y ~ cr(idade, df=4) + " + " + ".join([f"C({c})" for c in CAT] + [n for n in NUM if n not in ("n_aih_6m", "log_diarias_aih_6m", "meses_bpai_6m", "log_consultas_6m")]
       + ["n_aih_12m", "n_aih_ic_12m", "meses_bpai_12m", "log_consultas_12m", "lookback_incompleto"] + FL_OK))
m12 = smf.glm(f12, data=d12[d12.treino], family=sm.families.Binomial()).fit()
auc12 = roc_auc_score(d12.loc[~d12.treino, "y"], m12.predict(d12[~d12.treino]))
print(f"  Sensibilidade janela 12 m: AUC teste {auc12:.3f}")
salva_csv(pd.DataFrame([{"analise": "logística com preditores em janela de 12 m + indicador de lookback incompleto (índice antes de 2023)",
                         "AUC_12m_teste": round(auc12, 3)}]), "agente1_3_sensibilidade_janela12m.csv")

# calibração por decil (gráfico)
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
for ax, (nome, col) in zip(axs, MOD.items()):
    q = pd.qcut(te[col].rank(method="first"), 10, labels=False)
    g = te.groupby(q).agg(pred=(col, "mean"), obs=("y", "mean"), n=("y", "size"))
    ax.plot([0, 0.8], [0, 0.8], ls="--", color="grey", lw=1)
    ax.plot(g.pred, g.obs, "o-", color="#1f3b6f")
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.8)
    r = met[met.modelo == nome].iloc[0]
    ax.set_title(f"{nome}\nAUC {r.AUC_12m_teste:.3f} ({r.AUC_IC95}); slope {r.calib_slope.split(' ')[0]}", fontsize=9)
    ax.set_xlabel("Risco predito médio no decil (proporção)")
axs[0].set_ylabel("Proporção observada com evento em 12 m")
fig.suptitle("Calibração por decil no teste temporal (altas 2024, n=8.843): reinternação por IC ou óbito hospitalar em 12 meses", fontsize=10)
rodape(fig, "Modelos treinados com altas 07/2022–12/2023. Cada ponto = decil de risco predito (~884 pacientes).")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(OUT / "agente1_3_calibracao_decis.png", dpi=150)
plt.close(fig)

# =============================================================== pedido 4: concentração de risco (teste)
conc, dec = [], []
for nome, col in MOD.items():
    o = te.sort_values(col, ascending=False)
    tot = o.y.sum()
    for k in (0.1, 0.2, 0.3):
        top = o.iloc[: int(round(k * len(o)))]
        conc.append({"modelo": nome, "top_%_maior_risco": int(100 * k), "n_pacientes": sup(len(top)),
                     "eventos_capturados": sup(int(top.y.sum())), "%_dos_eventos": round(100 * top.y.sum() / tot, 1),
                     "taxa_eventos_no_grupo_%": round(100 * top.y.mean(), 1), "lift_vs_media": round(top.y.mean() / o.y.mean(), 2)})
    q = pd.qcut(te[col].rank(method="first"), 10, labels=range(1, 11))
    for k, g in te.groupby(q, observed=True):
        dec.append({"modelo": nome, "decil": int(k), "n": sup(len(g)), "eventos_12m": sup(int(g.y.sum())),
                    "taxa_12m_%": round(100 * g.y.mean(), 1), "taxa_90d_%": round(100 * g.y90.mean(), 1),
                    "risco_predito_medio_%": round(100 * g[col].mean(), 1),
                    "reint_IC_12m_%": round(100 * df.loc[g.index, "y_reint_ic_12m"].mean(), 1),
                    "obito_hosp_12m_%": round(100 * df.loc[g.index, "y_obito_12m"].mean(), 1)})
conc, dec = pd.DataFrame(conc), pd.DataFrame(dec)
salva_csv(conc, "agente1_4_concentracao_risco.csv")
salva_csv(dec, "agente1_4_taxa_por_decil.csv")
print("\n== Concentração (teste)")
print(conc.to_string(index=False))
print(dec[dec.modelo.str.startswith("Log")].to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 5))
g = dec[dec.modelo.str.startswith("Log")]
ax.bar(g.decil, g["taxa_12m_%"], color=["#9aa5b1"] * 7 + ["#e4572e"] * 3)
ax.axhline(100 * te.y.mean(), ls="--", color="#1f3b6f", lw=1)
ax.text(0.6, 100 * te.y.mean() + 1, f"média do teste: {100 * te.y.mean():.1f}%".replace(".", ","), color="#1f3b6f", fontsize=8)
for x_, v, pdm in zip(g.decil, g["taxa_12m_%"], g["risco_predito_medio_%"]):
    ax.text(x_, v + 0.8, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8)
ax.set_xticks(range(1, 11))
ax.set_xlabel("Decil de risco predito na alta (1 = menor, 10 = maior) — regressão logística")
ax.set_ylabel("% com reinternação por IC ou óbito hospitalar em 12 meses")
c30 = conc[(conc.modelo.str.startswith("Log")) & (conc["top_%_maior_risco"] == 30)].iloc[0]
ax.set_title(f"Taxa observada de eventos por decil de risco — teste temporal (altas 2024, n=8.843)\n"
             f"Os 30% de maior risco concentram {c30['%_dos_eventos']:.1f}% dos eventos".replace(".", ","), fontsize=10)
rodape(fig, "Modelo treinado com altas 07/2022–12/2023; cada decil ~884 pacientes.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "agente1_4_taxa_por_decil.png", dpi=150)
plt.close(fig)

# =============================================================== pedido 5: curva de decisão
pts_ = np.round(np.arange(0.05, 0.6001, 0.01), 2)
prev = te.y.mean()
nb = []
for pt in pts_:
    w = pt / (1 - pt)
    r = {"limiar": pt, "tratar_todos": prev - (1 - prev) * w, "nenhum": 0.0}
    for nome, col in MOD.items():
        sel = te[col] >= pt
        tp = (sel & (te.y == 1)).sum() / len(te)
        fp = (sel & (te.y == 0)).sum() / len(te)
        r[nome] = tp - fp * w
        r[f"%_selecionados_{nome}"] = 100 * sel.mean()
    nb.append(r)
nb = pd.DataFrame(nb).round(4)
salva_csv(nb, "agente1_5_curva_decisao.csv")
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(nb.limiar, nb.tratar_todos, color="#9aa5b1", lw=1.5, label="Acompanhar todos")
ax.plot(nb.limiar, nb.nenhum, color="black", lw=1, label="Nenhum")
for (nome, cor) in zip(MOD, ["#1f3b6f", "#3a86ff", "#e4572e"]):
    ax.plot(nb.limiar, nb[nome], color=cor, lw=1.8, label=nome)
ax.set_ylim(-0.05, max(0.35, prev + 0.02))
ax.set_xlabel("Limiar de risco (probabilidade em 12 meses) para indicar acompanhamento")
ax.set_ylabel("Benefício líquido (eventos verdadeiros por paciente)")
ax.set_title("Curva de decisão no teste temporal (altas 2024): reinternação por IC ou óbito hospitalar em 12 meses", fontsize=10)
ax.legend(fontsize=8)
rodape(fig, "Benefício líquido = VP/n − FP/n × pt/(1−pt) (Vickers & Elkin 2006).")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_5_curva_decisao.png", dpi=150)
plt.close(fig)
# faixa de limiares em que a logística supera ambos
lg = nb["Logística (spline de idade)"]
sup_ = nb[(lg > nb.tratar_todos + 1e-4) & (lg > 1e-4)].limiar
print(f"\n== Curva de decisão: logística > tratar todos e > nenhum em limiares {sup_.min() if len(sup_) else 'nenhum'}–{sup_.max() if len(sup_) else ''}"
      f" ({len(sup_)} de {len(nb)} pontos)")

# =============================================================== pedido 6: SHAP agregado
expl = shap.TreeExplainer(gbm)
sv = expl.shap_values(Xte)
if isinstance(sv, list):
    sv = sv[1]
imp = pd.DataFrame({"preditor": FEAT, "media_abs_SHAP": np.abs(sv).mean(0), "media_SHAP": sv.mean(0)}).sort_values("media_abs_SHAP", ascending=False)
imp["rank"] = range(1, len(imp) + 1)
salva_csv(imp.round(5), "agente1_6_shap_importancia.csv")
print("\n== SHAP top 10")
print(imp.head(10).to_string(index=False))
# dependência por faixa (agregada) para os 3 principais preditores
depr = []
for v in imp.preditor.head(5):
    j = FEAT.index(v)
    x = Xte[v]
    cont = str(x.dtype) != "category" and x.nunique() > 6
    if cont:
        grp = pd.qcut(x.rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)]).astype(str)
    else:
        grp = x.astype(str)
    for k in sorted(grp.unique()):
        m = (grp == k).values
        if m.sum() < 10:
            continue
        # faixa descrita pela MEDIANA do grupo (agregado de >=10 pessoas), nunca por mín/máx individuais
        lab = f"{k} (mediana {x[m].median():.2f})" if cont else k
        depr.append({"preditor": v, "faixa": lab, "n": sup(int(m.sum())), "media_SHAP": round(sv[m, j].mean(), 4)})
salva_csv(pd.DataFrame(depr), "agente1_6_shap_dependencia_faixas.csv")
fig, ax = plt.subplots(figsize=(8, 5))
t10 = imp.head(10).iloc[::-1]
ax.barh(t10.preditor, t10.media_abs_SHAP, color="#1f3b6f")
ax.set_xlabel("Média de |SHAP| no teste (log-odds)")
ax.set_title("LightGBM: 10 preditores mais importantes (SHAP agregado, teste altas 2024)", fontsize=10)
rodape(fig, "SHAP apenas agregado (média sobre 8.843 pacientes do teste).")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "agente1_6_shap_top10.png", dpi=150)
plt.close(fig)

# =============================================================== salva artefatos individuais (só em derivados/)
pd.DataFrame({"patient_id": df.patient_id, "p_log": d.p_log, "p_score": d.p_score, "p_lgbm": d.p_lgbm,
              "pontos": d.pontos, "treino": d.treino}).to_parquet(DER / "ic003_predicoes.parquet", index=False)
with open(DER / "ic003_modelos.pkl", "wb") as fh:
    m_log.remove_data()
    pickle.dump({"logistica": m_log, "escore_pontos": tab_pts, "escore_calibracao": cal_sc.params, "lgbm": gbm.model_to_string()}, fh)
print("\nPredições e modelos gravados em dados/nexus/derivados/ (não compartilhar).")
