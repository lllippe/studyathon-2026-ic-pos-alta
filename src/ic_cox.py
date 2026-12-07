"""Investigação 002 — pedido 7: Cox ajustado do composto (reinternação por IC ou óbito hospitalar),
b (iniciou) vs c (não recebeu), a partir do landmark. Sensibilidades: janela de 6 meses; restrição a quem
já cumpria o critério de entrada da Nexus antes do índice. Só agregados (coeficientes); atribuição Nexus.

Uso: python src/ic_cox.py
"""
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from ic_comum import carrega, grupo, salva_csv, sup

warnings.filterwarnings("ignore")
df = carrega()
TEVE = [c for c in df.columns if c.startswith("teve_")]


def prepara(W, sub=None):
    d = df.copy()
    d["g"] = grupo(d, W)
    d = d[d[f"ob_pre{W}"].isna() & d.g.isin(["b_iniciou", "c_nao_recebeu"])]
    if sub is not None:
        d = d[d[sub]]
    L, fim = pd.to_datetime(d[f"L{W}"]), pd.to_datetime(d[f"fim{W}"])
    tc = pd.concat([pd.to_datetime(d[f"t_ic{W}"]), pd.to_datetime(d[f"t_ob{W}"])], axis=1).min(axis=1)
    X = pd.DataFrame(index=d.index)
    X["T"] = np.where(tc.notna(), (tc - L).dt.days, (fim - L).dt.days).astype(float) + 0.5
    X["E"] = tc.notna().astype(int)
    X["iniciou_terapia"] = (d.g == "b_iniciou").astype(int)
    X["idade_10anos"] = d.idade / 10
    X["sexo_masc"] = (d.sexo == "MASCULINO").astype(int)
    rc = d.raca_cor.where(d.raca_cor.isin(["BRANCA", "PARDA", "PRETA"]), "OUTRA_NA")
    for r in ["PARDA", "PRETA", "OUTRA_NA"]:
        X[f"raca_{r}"] = (rc == r).astype(int)
    for r in ["Norte", "Nordeste", "Centro-Oeste", "Sul"]:
        X[f"regiao_{r}"] = (d.regiao == r).astype(int)
    for t in TEVE:
        X[t] = d[t].astype(int)
    X["n_grupos_antes22"] = d.n_grupos_antes22.fillna(0)
    X["diarias_indice"] = np.log1p(d.ep_diarias.clip(lower=0))
    X["uti_indice"] = np.log1p(d.ep_uti.clip(lower=0))
    X["n_int_12m_prev"] = d.n_int_12m_prev
    X["lookback12_incompleto"] = (~d.lookback12_completo).astype(int)
    # remove covariáveis sem variância ou com <10 pessoas em alguma categoria binária
    drop = []
    for c in X.columns.drop(["T", "E"]):
        v = X[c]
        if v.nunique() < 2 or (v.isin([0, 1]).all() and min(v.sum(), len(v) - v.sum()) < 10):
            drop.append(c)
    return X.drop(columns=drop), drop


def main():
  res, sch = [], []
  for rot, W, sub in [("principal (janela 3m)", 3, None), ("sensibilidade: janela 6m", 6, None),
                      ("sensibilidade: só critério Nexus cumprido antes do índice (3m)", 3, "incl_pelo_passado")]:
    X, drop = prepara(W, sub)
    n, ev = len(X), int(X.E.sum())
    cu = CoxPHFitter().fit(X[["T", "E", "iniciou_terapia"]], "T", "E")
    ca = CoxPHFitter(penalizer=0.0).fit(X, "T", "E")
    for nm, m in [("bruto", cu), ("ajustado", ca)]:
        s = m.summary.loc["iniciou_terapia"]
        res.append({"analise": rot, "modelo": nm, "n": sup(n), "eventos": sup(ev),
                    "n_iniciou": sup(int(X.iniciou_terapia.sum())),
                    "HR": round(s["exp(coef)"], 3), "IC95_inf": round(s["exp(coef) lower 95%"], 3),
                    "IC95_sup": round(s["exp(coef) upper 95%"], 3), "p": f"{s['p']:.3g}",
                    "covariaveis_removidas": ";".join(drop) if nm == "ajustado" else ""})
    pt = proportional_hazard_test(ca, X, time_transform="rank")
    sch.append({"analise": rot, "p_schoenfeld_iniciou_terapia": f"{pt.summary.loc['iniciou_terapia', 'p']:.3g}",
                "covariaveis_p<0.05": ";".join(pt.summary.index[pt.summary.p < 0.05]),
                "C_index_ajustado": round(ca.concordance_index_, 3)})
    if rot.startswith("principal"):
        full = ca.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(3).reset_index()
        full.columns = ["covariavel", "HR", "IC95_inf", "IC95_sup", "p"]
        salva_csv(full, "agente1_7_cox_coeficientes_principal.csv")
    print(f"[{rot}] n={sup(n)} eventos={sup(ev)} removidas={drop}")

  r = pd.DataFrame(res)
  s = pd.DataFrame(sch)
  print(r.to_string(index=False))
  print(s.to_string(index=False))
  salva_csv(r, "agente1_7_cox_hr.csv")
  salva_csv(s, "agente1_7_cox_schoenfeld.csv")


if __name__ == "__main__":
    main()
