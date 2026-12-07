"""Investigação 003 — pedido 7: cenário de acompanhamento DIRECIONADO pelo risco predito × ampliação aleatória.
Mesmos parâmetros e fórmulas do pedido 10 da 002 (src/ic_cenarios.py); nada novo além do risco predito na alta
(logística da 003, coeficientes do treino) usado para ORDENAR os pacientes. O risco usado no cálculo é sempre o
OBSERVADO no grupo selecionado (p0 = reinternação por IC em 12 m após o landmark; q0 = óbito hospitalar).

População: c75 da 002 (não usuários prévios, <=75 anos, sem dispensação em 3 m, vivos no landmark; altas 07/2022–09/2024).
Tratados (N_trat): mesma fórmula do pedido 10 -> (i) meta melhor UF; (ii) meta 50% (N_trat = 0,5 × c75 × f).
Como a FEVE não é observada, para tratar N_trat é preciso acompanhar M = N_trat / f pacientes (fração f com FEVEr,
suposta independente do risco predito). Estratégias com o MESMO N_trat:
  aleatória : p0, q0 = média da população
  direcionada: p0, q0 = observados entre os M pacientes de maior risco predito (decis superiores)
evitadas = N_trat × (p0 − (1 − (1 − p0)^HR)); economia = evitadas × C_AIH; custo_f = N_trat × C_farm;
saldo = economia − custo_f; custo bruto por reint. evitada = custo_f / evitadas; custo líquido = −saldo / evitadas;
NNT = N_trat / evitadas; óbitos hosp. evitados = N_trat × (q0 − (1 − (1 − q0)^HR_morte)).
Só agregados; atribuição Nexus.
Uso: python src/ic_priorizacao.py   (requer ic_coorte.py, ic_elegiveis.py, ic003_coorte.py, ic_modelo.py)
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic_comum import carrega as carrega002, grupo
from ic003_comum import DER, OUT, ROOT, rodape, salva_csv, sup

N = ROOT / "dados" / "nexus"
df = carrega002()
df["g3"] = grupo(df, 3)
lm = df[df.ob_pre3.isna()]
np75 = lm[(~lm.prev_any) & (lm.idade <= 75)]
c75 = np75[np75.g3 == "c_nao_recebeu"].copy()
pr = pd.read_parquet(DER / "ic003_predicoes.parquet")[["patient_id", "p_log", "treino"]]
c75 = c75.merge(pr, on="patient_id", how="left")
assert c75.p_log.notna().all(), "paciente da c75 sem predição"
c75["y_ic"] = c75.t_ic3.notna()
c75["y_ob"] = c75.t_ob3.notna()
c75["alta2024"] = ~c75.treino

# ------------------------------------------------ parâmetros do pedido 10 (recalculados com o mesmo código)
nprev_all = df[(~df.prev_any) & (df.idade <= 75)]
cob_obs = (nprev_all.m_any.notna() & (nprev_all.m_any <= 3)).mean()
best = pd.read_csv(DER / "ic_melhor_uf_75.csv").iloc[0]
con = duckdb.connect()
con.register("lmk", lm[["patient_id", "L3"]])
aih = con.execute(f"""
WITH r AS (SELECT e.atendimento_id, e.val FROM lmk JOIN read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}') e
           ON e.patient_id = lmk.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= lmk.L3 AND e.dt_in < lmk.L3 + INTERVAL 12 MONTH),
p AS (SELECT atendimento_id, any_value(nm_sp_procrea) proc FROM read_parquet('{N.as_posix()}/eventos_*.parquet')
      WHERE base='sih_sp' AND atendimento_id IN (SELECT atendimento_id FROM r) GROUP BY 1)
SELECT r.val, (upper(p.proc) LIKE '%TRANSPLANTE%' OR upper(p.proc) LIKE '%CARDIOVERSOR DESFIBRILADOR%') excl
FROM r JOIN p USING (atendimento_id)""").df()
C = {"mediana": aih.val.median(), "media_sem_tx_cdi": aih.loc[~aih.excl, "val"].mean(), "media_total": aih.val.mean()}
b75 = np75[np75.g3 == "b_iniciou"]
tb = b75[b75.apac_sac_n3 > 0].apac_sac_vl3
FARM = {"media": tb.mean(), "p75": tb.quantile(.75)}
c75r = c75[c75.incl_pelo_passado]
print(f"c75 = {sup(len(c75))} (robusto {sup(len(c75r))}); N75 = {sup(len(np75))}; cob_obs = {100 * cob_obs:.1f}%; "
      f"melhor UF {best.uf} {100 * best.p3:.1f}%")
print(f"p0 c75 = {100 * c75.y_ic.mean():.1f}%; q0 = {100 * c75.y_ob.mean():.1f}%; C_AIH = "
      + ", ".join(f"{k} R$ {v:,.2f}" for k, v in C.items()) + "; C_farm = " + ", ".join(f"{k} R$ {v:,.2f}" for k, v in FARM.items()))
# checagem contra o pedido 10 da 002
assert len(c75) == 13988 and abs(C["media_sem_tx_cdi"] - 2594.32) < 0.01 and abs(FARM["media"] - 1630.14) < 0.01

FAIXA = {  # idêntico ao pedido 10 (efeito ARNI PARADIGM-HF)
    "pessimista": dict(hr=0.87, hrm=0.93, f=0.32, pop="robusto", c="mediana", fm="p75"),
    "central": dict(hr=0.79, hrm=0.84, f=(0.32 + 0.587) / 2, pop="c75", c="media_sem_tx_cdi", fm="media"),
    "otimista": dict(hr=0.73, hrm=0.76, f=0.587, pop="c75", c="media_total", fm="media"),
}

# ------------------------------------------------ risco observado por decil de risco predito (c75)
dec_rows = []
for nome, pop in [("c75 (todas as altas 07/2022–09/2024)", c75), ("c75 só altas 2024 (fora da amostra de treino)", c75[c75.alta2024]),
                  ("c75 subgrupo robusto", c75r)]:
    q = pd.qcut(pop.p_log.rank(method="first", ascending=False), 10, labels=range(1, 11))  # 1 = maior risco
    for k, g in pop.groupby(q, observed=True):
        dec_rows.append({"populacao": nome, "decil_risco (1=maior)": int(k), "n": sup(len(g)),
                         "reint_IC_12m_pos_landmark_%": round(100 * g.y_ic.mean(), 1) if g.y_ic.sum() >= 10 else "supr.",
                         "obito_hosp_12m_%": round(100 * g.y_ob.mean(), 1) if g.y_ob.sum() >= 10 else "supr.",
                         "risco_predito_medio_%": round(100 * g.p_log.mean(), 1)})
dec = pd.DataFrame(dec_rows)
salva_csv(dec, "agente1_7_risco_observado_por_decil_c75.csv")
print(dec[dec.populacao.str.startswith("c75 (")].to_string(index=False))


def topfrac(pop, frac):
    o = pop.sort_values("p_log", ascending=False)
    k = int(round(frac * len(o)))
    return o.iloc[:k]


def cenario(meta, faixa, estrategia, pop_c75):
    P = FAIXA[faixa]
    f = P["f"]
    alvo = len(c75) * f
    ntrat = min(alvo, max(0.0, best.p3 - cob_obs) * len(np75)) if meta.startswith("(i)") else 0.5 * alvo
    M = ntrat / f
    frac = M / len(c75)
    pop = pop_c75[pop_c75.incl_pelo_passado] if P["pop"] == "robusto" else pop_c75
    sel = pop if estrategia.startswith("aleat") else topfrac(pop, frac)
    p0, q0 = sel.y_ic.mean(), sel.y_ob.mean()
    evit = ntrat * (p0 - (1 - (1 - p0) ** P["hr"]))
    ob = ntrat * (q0 - (1 - (1 - q0) ** P["hrm"]))
    econ = evit * C[P["c"]]
    cf = ntrat * FARM[P["fm"]]
    return {"meta": meta, "faixa": faixa, "estrategia": estrategia, "HR_hosp": P["hr"], "HR_morte": P["hrm"],
            "f_FEVEr": round(f, 4), "acompanhados_M": round(M), "fracao_c75_acompanhada_%": round(100 * frac, 1),
            "tratados_N": round(ntrat), "n_base_p0": sup(len(sel)), "p0_observado_%": round(100 * p0, 2),
            "q0_obito_hosp_%": round(100 * q0, 2), "reint_IC_evitadas": round(evit, 1),
            "obitos_hosp_evitados": round(ob, 1), "C_AIH": round(C[P["c"]], 2), "C_farm": round(FARM[P["fm"]], 2),
            "economia_R$": round(econ), "custo_farmaco_R$": round(cf), "saldo_R$": round(econ - cf),
            "custo_bruto_por_reint_evitada_R$": round(cf / evit), "custo_liquido_por_reint_evitada_R$": round((cf - econ) / evit),
            "NNT_reint": round(ntrat / evit, 1), "NNT_obito_hosp": round(ntrat / ob, 1) if ob > 0 else np.nan}


METAS = ["(i) melhor UF", "(ii) 50% dos elegíveis"]
EST = ["aleatória (risco médio)", "direcionada (maior risco predito)"]
res = pd.DataFrame([cenario(m, fx, e, c75) for m in METAS for fx in FAIXA for e in EST])
salva_csv(res, "agente1_7_cenario_direcionado.csv")
cols = ["meta", "faixa", "estrategia", "tratados_N", "acompanhados_M", "p0_observado_%", "reint_IC_evitadas",
        "obitos_hosp_evitados", "economia_R$", "custo_farmaco_R$", "saldo_R$", "custo_bruto_por_reint_evitada_R$",
        "custo_liquido_por_reint_evitada_R$", "NNT_reint"]
print(res[cols].to_string(index=False))

# ganho relativo (direcionada vs aleatória)
g = res.pivot_table(index=["meta", "faixa"], columns="estrategia",
                    values=["reint_IC_evitadas", "obitos_hosp_evitados", "saldo_R$", "custo_bruto_por_reint_evitada_R$"])
ganho = pd.DataFrame({
    "reint_evitadas_razao_dir/aleat": (g["reint_IC_evitadas"][EST[1]] / g["reint_IC_evitadas"][EST[0]]).round(3),
    "obitos_evitados_razao_dir/aleat": (g["obitos_hosp_evitados"][EST[1]] / g["obitos_hosp_evitados"][EST[0]]).round(3),
    "custo_bruto_por_reint_razao_dir/aleat": (g["custo_bruto_por_reint_evitada_R$"][EST[1]] / g["custo_bruto_por_reint_evitada_R$"][EST[0]]).round(3),
    "melhora_saldo_R$": (g["saldo_R$"][EST[1]] - g["saldo_R$"][EST[0]]).round(0)}).reset_index()
salva_csv(ganho, "agente1_7_ganho_direcionamento.csv")
print(ganho.to_string(index=False))

# sensibilidade fora da amostra: só altas 2024 da c75 (risco nunca visto pelo treino); mesmo N_trat e frações
c24 = c75[c75.alta2024]
sens = []
for m in METAS:
    for e in EST:
        r = cenario(m, "central", e, c24)
        r["populacao_p0"] = f"c75 altas 2024 (n={sup(len(c24))})"
        sens.append(r)
sens = pd.DataFrame(sens)
salva_csv(sens, "agente1_7_sensibilidade_fora_amostra_2024.csv")
print("\nSensibilidade (central, p0 só de altas 2024):")
print(sens[["meta", "estrategia", "n_base_p0", "p0_observado_%", "reint_IC_evitadas", "custo_bruto_por_reint_evitada_R$", "saldo_R$"]].to_string(index=False))

# ------------------------------------------------ gráfico: custo bruto por reinternação evitada
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, tit in [(axs[0], "custo_bruto_por_reint_evitada_R$", "Custo do fármaco por reinternação por IC evitada (R$ mil)"),
                     (axs[1], "reint_IC_evitadas", "Reinternações por IC evitadas em 12 m (mesmo nº de tratados)")]:
    x = np.arange(len(METAS))
    w = 0.38
    for j, (e, cor) in enumerate(zip(EST, ["#9aa5b1", "#1f3b6f"])):
        sub = res[res.estrategia == e].set_index(["meta", "faixa"])
        k = 1000 if "custo" in col else 1
        c_ = np.array([sub.loc[(m, "central"), col] for m in METAS]) / k
        lo = np.array([sub.loc[(m, "pessimista"), col] for m in METAS]) / k
        hi = np.array([sub.loc[(m, "otimista"), col] for m in METAS]) / k
        ax.bar(x + (j - 0.5) * w, c_, width=w, color=cor, label=e)
        ax.vlines(x + (j - 0.5) * w, np.minimum(lo, hi), np.maximum(lo, hi), color="#e4572e", lw=2)
        for xx, v in zip(x + (j - 0.5) * w, c_):
            ax.text(xx, v, f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".") if k > 1 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)
    ntr = res[(res.faixa == "central") & (res.estrategia == EST[0])].set_index("meta").tratados_N
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(central: {ntr[m]:,} tratados)".replace(",", ".") for m in METAS], fontsize=8)
    ax.set_title(tit, fontsize=10)
axs[0].set_ylabel("R$ mil por reinternação evitada (nominais)")
axs[1].set_ylabel("Reinternações (1º evento) evitadas")
axs[0].legend(fontsize=8)
fig.suptitle("Cenário ilustrativo: acompanhamento direcionado pelo risco predito na alta × ampliação aleatória\n"
             "Sacubitril-valsartana, ≤75 anos sem dispensação em 3 meses (c75, n=13.988). Barra = central; linha = pessimista–otimista",
             fontsize=10)
rodape(fig, "Mesmos parâmetros do pedido 10 da investigação 002 (HR PARADIGM-HF 0,79 [0,87–0,73], FEVEr 32–58,7%, custos observados). "
       "Risco usado = observado nos decis selecionados. Cenário, não previsão. R$ nominais.")
fig.tight_layout(rect=(0, 0.07, 1, 0.9))
fig.savefig(OUT / "agente1_7_custo_por_evento_evitado.png", dpi=150)
plt.close(fig)
