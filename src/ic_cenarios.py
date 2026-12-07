"""Investigação 002 — pedido 10: cenário econômico (camada 2) com efeitos da LITERATURA (não a associação observada).
Cenários ilustrativos, não previsões. Só agregados; atribuição Nexus.

Fórmulas (por combinação de parâmetros):
  P_alvo   = c75 × f_FEVEr                      (c75 = não usuários prévios <=75, sem dispensação em 3 m, vivos no landmark)
  N_extra  = (i)  min(P_alvo, max(0, cob_melhorUF − cob_obs) × N75)   (N75 = não usuários prévios <=75 no landmark)
             (ii) 0,5 × P_alvo      (iii) 1,0 × P_alvo
  p1       = 1 − (1 − p0)^HR                    (risco de >=1 reinternação por IC em 12 m sob tratamento; riscos proporcionais)
  evitadas = N_extra × (p0 − p1)
  economia = evitadas × C_AIH
  custo_f  = N_extra × C_farm                   (custo anual observado de sacubitril-valsartana por paciente tratado)
  saldo    = economia − custo_f
  obitos_evitados = N_extra × (q0 − (1 − (1 − q0)^HR_morte))  (q0 = óbito HOSPITALAR observado; subestimado; não monetizado)

Uso: python src/ic_cenarios.py
"""
import itertools

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic_comum import DER, OUT, ROOT, carrega, grupo, rodape, salva_csv, sup

N = ROOT / "dados" / "nexus"
df = carrega()
df["g3"] = grupo(df, 3)
lm = df[df.ob_pre3.isna()]
np75 = lm[(~lm.prev_any) & (lm.idade <= 75)]
c75 = np75[np75.g3 == "c_nao_recebeu"]
b75 = np75[np75.g3 == "b_iniciou"]
c75r = c75[c75.incl_pelo_passado]

# ---------------- parâmetros observados
nprev_all = df[(~df.prev_any) & (df.idade <= 75)]
cob_obs = (nprev_all.m_any.notna() & (nprev_all.m_any <= 3)).mean()
best = pd.read_csv(DER / "ic_melhor_uf_75.csv").iloc[0]
p0_obs, p0_rob = c75.t_ic3.notna().mean(), c75r.t_ic3.notna().mean()
q0_obs, q0_rob = c75.t_ob3.notna().mean(), c75r.t_ob3.notna().mean()

con = duckdb.connect()
con.register("lmk", lm[["patient_id", "L3"]])
aih = con.execute(f"""
WITH r AS (SELECT e.atendimento_id, e.val FROM lmk JOIN read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}') e
           ON e.patient_id = lmk.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= lmk.L3 AND e.dt_in < lmk.L3 + INTERVAL 12 MONTH),
p AS (SELECT atendimento_id, any_value(nm_sp_procrea) proc FROM read_parquet('{N.as_posix()}/eventos_*.parquet')
      WHERE base='sih_sp' AND atendimento_id IN (SELECT atendimento_id FROM r) GROUP BY 1)
SELECT r.val, (upper(p.proc) LIKE '%TRANSPLANTE%' OR upper(p.proc) LIKE '%CARDIOVERSOR DESFIBRILADOR%') excl
FROM r JOIN p USING (atendimento_id)""").df()
C = {"média observada (todas as AIHs IC)": aih.val.mean(),
     "média observada sem transplante/CDI": aih.loc[~aih.excl, "val"].mean(),
     "mediana observada": aih.val.median(),
     "Betez 2026 (referência externa)": 2459.57}
tb = b75[b75.apac_sac_n3 > 0].apac_sac_vl3
FARM = {"média observada": tb.mean(), "p75 observado": tb.quantile(.75)}

par = pd.DataFrame([
    ("N75: não usuários prévios <=75 vivos no landmark", sup(len(np75))),
    ("b75: iniciaram em até 3 m", sup(len(b75))),
    ("c75: sem dispensação em 3 m (base da população-alvo)", sup(len(c75))),
    ("c75 no subgrupo robusto (critério Nexus cumprido antes do índice)", sup(len(c75r))),
    ("cobertura observada em 3 m, <=75 (todos os não prévios)", f"{100 * cob_obs:.1f}%"),
    (f"cobertura da melhor UF (n>=30): {best.uf}", f"{100 * best.p3:.1f}% (IC95% {100 * best.lo:.1f}–{100 * best.hi:.1f}; n={sup(best.n)})"),
    ("p0 reinternação IC 12 m, c75 (observada)", f"{100 * p0_obs:.1f}%"),
    ("p0 reinternação IC 12 m, c75 subgrupo robusto", f"{100 * p0_rob:.1f}%"),
    ("p0 referência BREATHE 2024 (reinternação 12 m, causa não restrita a IC; comparação)", "44,4%"),
    ("q0 óbito HOSPITALAR 12 m, c75 (observado)", f"{100 * q0_obs:.1f}%"),
    ("q0 óbito HOSPITALAR 12 m, c75 subgrupo robusto", f"{100 * q0_rob:.1f}%"),
    ("AIHs de reinternação por IC (12 m pós-landmark, coorte landmark)", sup(len(aih))),
    ("  das quais transplante ou CDI", sup(int(aih.excl.sum()))),
    *[(f"C_AIH {k}", f"R$ {v:,.2f}") for k, v in C.items()],
    ("pacientes b75 com APAC sacubitril em 12 m pós-landmark", sup(len(tb))),
    *[(f"C_farm {k} (R$/paciente/ano)", f"R$ {v:,.2f}") for k, v in FARM.items()],
], columns=["parametro", "valor"])
print(par.to_string(index=False))
salva_csv(par, "agente1_10_parametros.csv")

# ---------------- efeitos da literatura (Agente 2, tabela "Parâmetros para os cenários econômicos")
EFEITOS = {
    "ARNI PARADIGM-HF (principal)": {"hosp": {"pessimista": 0.87, "central": 0.79, "otimista": 0.73},
                                     "morte": {"pessimista": 0.93, "central": 0.84, "otimista": 0.76}, "farm": True},
    "ARNI mundo real Rahhal 2023 (teto)": {"hosp": {"pessimista": 0.80, "central": 0.62, "otimista": 0.48},
                                           "morte": {"pessimista": 0.93, "central": 0.84, "otimista": 0.76}, "farm": True},
    "SGLT2i DAPA-HF (alternativa)": {"hosp": {"pessimista": 0.83, "central": 0.70, "otimista": 0.59},
                                     "morte": {"pessimista": 0.98, "central": 0.87, "otimista": 0.77}, "farm": False},
}
F = {"32% (Petersen 2021)": 0.32, "45,35% (ponto médio — suposição nossa)": (0.32 + 0.587) / 2, "58,7% (BREATHE 2015)": 0.587}
P0 = {"observada c75": (p0_obs, q0_obs), "subgrupo robusto c75": (p0_rob, q0_rob), "BREATHE 44,4% (comparação)": (0.444, q0_obs)}
COB = ["(i) melhor UF", "(ii) 50% dos elegíveis", "(iii) 100% dos elegíveis"]


def calc(efe, nivel, fk, pk, ck, fmk, cob):
    f, (p0, q0) = F[fk], P0[pk]
    alvo = len(c75) * f
    if cob.startswith("(i)"):
        extra = min(alvo, max(0.0, best.p3 - cob_obs) * len(np75))
    else:
        extra = alvo * (0.5 if cob.startswith("(ii)") else 1.0)
    hr, hrm = EFEITOS[efe]["hosp"][nivel], EFEITOS[efe]["morte"][nivel]
    evit = extra * (p0 - (1 - (1 - p0) ** hr))
    econ = evit * C[ck]
    cf = extra * FARM[fmk] if EFEITOS[efe]["farm"] else np.nan
    ob = extra * (q0 - (1 - (1 - q0) ** hrm))
    return {"efeito": efe, "nivel_efeito": nivel, "HR_hosp_IC": hr, "HR_morte": hrm, "prop_FEVEr": fk, "taxa_basal": pk,
            "p0": round(p0, 4), "q0_obito_hosp": round(q0, 4), "custo_AIH": ck, "C_AIH": round(C[ck], 2),
            "custo_farmaco": fmk, "C_farm": round(FARM[fmk], 2) if EFEITOS[efe]["farm"] else "NÃO ENCONTRADO (vl_apres=0)",
            "cobertura_alvo": cob, "populacao_alvo": round(alvo), "tratados_a_mais": round(extra),
            "reinternacoes_IC_evitadas_12m": round(evit, 1), "economia_internacoes_R$": round(econ, 2),
            "custo_adicional_farmaco_R$": round(cf, 2) if not np.isnan(cf) else "NÃO ENCONTRADO",
            "saldo_liquido_R$": round(econ - cf, 2) if not np.isnan(cf) else "NÃO ENCONTRADO",
            "obitos_hosp_evitados_12m (subestimado; não monetizado)": round(ob, 1)}


grid = pd.DataFrame([calc(*k) for k in itertools.product(EFEITOS, ["pessimista", "central", "otimista"], F, P0, C, FARM, COB)])
salva_csv(grid, "agente1_10_cenarios_todas_combinacoes.csv")
print(f"\nCombinações: {len(grid)}")

# ---------------- três faixas (efeito principal ARNI)
p0_lo = min(P0, key=lambda k: P0[k][0] if "BREATHE" not in k else 9)
p0_hi = max([k for k in P0 if "BREATHE" not in k], key=lambda k: P0[k][0])
FAIXA = {"pessimista": ("pessimista", "32% (Petersen 2021)", p0_lo, "mediana observada", "p75 observado"),
         "central": ("central", "45,35% (ponto médio — suposição nossa)", "observada c75", "média observada sem transplante/CDI", "média observada"),
         "otimista": ("otimista", "58,7% (BREATHE 2015)", p0_hi, "média observada (todas as AIHs IC)", "média observada")}
fx = []
for cob in COB:
    for nome, (niv, fk, pk, ck, fmk) in FAIXA.items():
        r = calc("ARNI PARADIGM-HF (principal)", niv, fk, pk, ck, fmk, cob)
        r["faixa"] = nome
        fx.append(r)
fx = pd.DataFrame(fx)
cols = ["cobertura_alvo", "faixa", "HR_hosp_IC", "prop_FEVEr", "taxa_basal", "C_AIH", "C_farm", "tratados_a_mais",
        "reinternacoes_IC_evitadas_12m", "economia_internacoes_R$", "custo_adicional_farmaco_R$", "saldo_liquido_R$",
        "obitos_hosp_evitados_12m (subestimado; não monetizado)"]
print(fx[cols].to_string(index=False))
salva_csv(fx[cols], "agente1_10_cenarios_faixas.csv")

# sensibilidades resumidas: central de cada conjunto de efeito, cobertura (iii)
sens = grid[(grid.nivel_efeito == "central") & (grid.prop_FEVEr.str.startswith("45")) & (grid.custo_farmaco == "média observada")
            & (grid.cobertura_alvo.str.startswith("(iii)"))]
salva_csv(sens, "agente1_10_sensibilidade_central_100pct.csv")
print("\nSensibilidade (central, 100% dos elegíveis):")
print(sens[["efeito", "taxa_basal", "custo_AIH", "reinternacoes_IC_evitadas_12m", "economia_internacoes_R$",
            "saldo_liquido_R$"]].to_string(index=False))

# ---------------- gráfico
fig, axs = plt.subplots(1, 3, figsize=(13, 5))
x = np.arange(len(COB))
for ax, col, tit in [(axs[0], "tratados_a_mais", "Pacientes tratados a mais"),
                     (axs[1], "reinternacoes_IC_evitadas_12m", "Reinternações por IC evitadas em 12 m"),
                     (axs[2], "saldo_liquido_R$", "Saldo líquido (R$ mil)\n(economia SIH − custo do fármaco)")]:
    c = fx[fx.faixa == "central"].set_index("cobertura_alvo").loc[COB, col].astype(float).values
    lo = fx[fx.faixa == "pessimista"].set_index("cobertura_alvo").loc[COB, col].astype(float).values
    hi = fx[fx.faixa == "otimista"].set_index("cobertura_alvo").loc[COB, col].astype(float).values
    k = 1000 if "saldo" in col else 1
    c, lo, hi = c / k, lo / k, hi / k
    ax.bar(x, c, color=["#9aa5b1", "#3a86ff", "#1f3b6f"])
    # faixa pessimista–otimista (nem sempre contém o central: no saldo, o otimista trata mais gente e paga mais fármaco)
    ax.vlines(x, np.minimum(lo, hi), np.maximum(lo, hi), color="#e4572e", lw=2)
    ax.scatter(x, lo, marker="v", color="#e4572e", s=18, zorder=3, label="pessimista")
    ax.scatter(x, hi, marker="^", color="#e4572e", s=18, zorder=3, label="otimista")
    for i, v in enumerate(c):
        ax.text(i, v, f"{v:,.0f}".replace(",", "."), ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" dos ", "\ndos ").replace(" UF", "\nUF") for s in COB], fontsize=8)
    ax.set_title(tit, fontsize=10)
axs[0].set_ylabel("Pacientes (coorte Nexus, altas 07/2022–09/2024)")
axs[0].legend(fontsize=7, loc="upper left")
axs[1].set_ylabel("Reinternações (1º evento) evitadas")
axs[2].set_ylabel("R$ mil (nominais)")
fig.suptitle("Cenário ilustrativo: ampliar sacubitril-valsartana em até 3 meses após a alta por IC (≤75 anos, FEVE reduzida estimada)\n"
             "Barra = central; ▼ pessimista, ▲ otimista. Efeito da literatura (PARADIGM-HF), não da Nexus.", fontsize=10)
rodape(fig, "Cenário, não previsão. HR central 0,79 (redução de 21% na hospitalização por IC, PARADIGM-HF); faixas 0,87–0,73 = IC do composto "
       "(proxy). FEVEr 32%–58,7% (central = ponto médio, suposição). Valores nominais, sem inflação.")
fig.tight_layout(rect=(0, 0.07, 1, 0.92))
fig.savefig(OUT / "agente1_10_cenarios.png", dpi=150)
plt.close(fig)
