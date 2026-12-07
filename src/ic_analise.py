"""Investigação 002 — pedidos 2 (exposição), 3 (cobertura/tempo), 5 (desfechos) e 6 (custos).
Lê dados/nexus/derivados/ic_coorte.parquet (gerado por src/ic_coorte.py).
Console e arquivos: SÓ agregados, células <10 suprimidas, atribuição Nexus em toda saída.

Uso: python src/ic_analise.py
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

from ic_comum import DER, OUT, carrega, grupo, pct, prop_ci, rodape, salva_csv, sup, wilson

df = carrega()
df["g3"] = grupo(df, 3)
df["g6"] = grupo(df, 6)
NTOT = len(df)
print(f"Coorte: {sup(NTOT)}")

# data do 1º óbito hospitalar após a alta do índice (para riscos competitivos no pedido 3)
con = duckdb.connect()
ob = con.execute(f"""
SELECT c.patient_id, min(e.dt_out) dt_ob
FROM read_parquet('{(DER / 'ic_coorte.parquet').as_posix()}') c
JOIN read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}') e
  ON e.patient_id = c.patient_id AND e.obito AND e.dt_out > c.ep_out
GROUP BY 1""").df()
df = df.merge(ob, on="patient_id", how="left")
df["m_ob"] = ((pd.to_datetime(df.dt_ob).dt.year - pd.to_datetime(df.mes_alta).dt.year) * 12
              + pd.to_datetime(df.dt_ob).dt.month - pd.to_datetime(df.mes_alta).dt.month)

# ============================================================ PEDIDO 2 — exposição
print("\n== PEDIDO 2: categorias de exposição (janela 3 meses)")
rows = []
for g, lab in [("a_previo", "(a) usuário prévio (6 meses antes do índice)"),
               ("b_iniciou", "(b) iniciou em até 3 meses (mês da alta a alta+3)"),
               ("c_nao_recebeu", "(c) não recebeu em 3 meses")]:
    k = int((df.g3 == g).sum())
    rows.append({"recorte": "qualquer dos 2 fármacos", "categoria": lab, "n": sup(k), "pct_coorte": pct(k, NTOT)})
for f, lab in [("sac", "sacubitril-valsartana"), ("dapa", "dapagliflozina (APAC com CID I50)")]:
    prev = df[f"prev_{f}"]
    ini = (~prev) & df[f"m_{f}"].notna() & (df[f"m_{f}"] <= 3)
    for nm, k in [("prévio", prev.sum()), ("iniciou em até 3 meses", ini.sum()), ("não recebeu em 3 meses", ((~prev) & ~ini).sum())]:
        rows.append({"recorte": lab, "categoria": nm, "n": sup(k), "pct_coorte": pct(k, NTOT)})
# combinação entre não usuários prévios (de qualquer um)
np_ = df[~df.prev_any]
s3 = np_.m_sac.notna() & (np_.m_sac <= 3)
d3 = np_.m_dapa.notna() & (np_.m_dapa <= 3)
for nm, k in [("ambos em até 3 meses", (s3 & d3).sum()), ("só sacubitril-valsartana", (s3 & ~d3).sum()),
              ("só dapagliflozina", (~s3 & d3).sum()), ("nenhum", (~s3 & ~d3).sum())]:
    rows.append({"recorte": "combinação (entre não usuários prévios de qualquer um)", "categoria": nm, "n": sup(k),
                 "pct_coorte": pct(k, len(np_))})
t2 = pd.DataFrame(rows)
print(t2.to_string(index=False))
salva_csv(t2, "agente1_2_exposicao.csv")

# ============================================================ PEDIDO 3 — cobertura
print("\n== PEDIDO 3: cobertura entre não usuários prévios")
nprev = df[~df.prev_any].copy()
NN = len(nprev)
print(f"Não usuários prévios: {sup(NN)}")
for k in (3, 6, 12):
    for f in ("any", "sac", "dapa"):
        x = int((nprev[f"m_{f}"].notna() & (nprev[f"m_{f}"] <= k)).sum())
        print(f"  até {k:>2} meses [{f}]: {sup(x)} = {prop_ci(x, NN)}")
    x = int((nprev.m_ob.notna() & (nprev.m_ob <= k)).sum())
    print(f"  óbito hospitalar até {k} meses (competitivo): {sup(x)} = {prop_ci(x, NN)}")

ini12 = nprev[nprev.m_any.notna() & (nprev.m_any <= 12)]
q = ini12.m_any.quantile([0.25, 0.5, 0.75])
print(f"  tempo até 1ª dispensação (iniciaram em <=12m, n={sup(len(ini12))}): mediana={q[0.5]:.0f} meses, IQR {q[0.25]:.0f}–{q[0.75]:.0f}")
dist = ini12.m_any.value_counts().sort_index()
tdist = pd.DataFrame({"meses_apos_mes_da_alta": dist.index.astype(int), "n_iniciaram": [sup(v) for v in dist.values],
                      "pct_dos_iniciadores_12m": [pct(v, len(ini12)) for v in dist.values]})
resumo = pd.DataFrame([{"meses_apos_mes_da_alta": "mediana (IQR)", "n_iniciaram": sup(len(ini12)),
                        "pct_dos_iniciadores_12m": f"{q[0.5]:.0f} ({q[0.25]:.0f}–{q[0.75]:.0f})"}])
salva_csv(pd.concat([tdist, resumo]), "agente1_3_tempo_distribuicao.csv")


def cobertura(d, col):
    out = []
    for v, gg in d.groupby(col, observed=True, dropna=False):
        n = len(gg)
        r = {"variavel": col, "categoria": "ausente" if pd.isna(v) else str(v), "n_nao_previos": sup(n)}
        for k in (3, 6, 12):
            x = int((gg.m_any.notna() & (gg.m_any <= k)).sum())
            r[f"cob_{k}m"] = prop_ci(x, n)
        x3 = int((gg.m_any.notna() & (gg.m_any <= 3)).sum())
        lo, hi = wilson(x3, n) if n else (np.nan, np.nan)
        r["_n"], r["_x3"], r["_p3"], r["_lo"], r["_hi"] = n, x3, x3 / n if n else np.nan, lo, hi
        out.append(r)
    return pd.DataFrame(out)


print("\n  categorias de raça/cor na coorte (todas):",
      {k: sup(v) for k, v in df.raca_cor.fillna("ausente").value_counts().items()})
print("  categorias de sexo na coorte:", {k: sup(v) for k, v in df.sexo.value_counts().items()})
sub = pd.concat([cobertura(nprev.assign(total="todos"), "total")] +
                [cobertura(nprev, c) for c in ["sexo", "faixa", "raca_cor", "ano_alta", "regiao"]])
salva_csv(sub.drop(columns=[c for c in sub if c.startswith("_")]), "agente1_3_cobertura_subgrupos.csv")
print(sub.drop(columns=[c for c in sub if c.startswith("_")]).to_string(index=False))

uf = cobertura(nprev, "uf_idx")
uf_csv = uf.rename(columns={"categoria": "uf"}).drop(columns=["variavel"])
uf_csv["pct_3m"] = [np.nan if (n < 10 or 0 < x < 10) else round(100 * p, 1) for n, x, p in zip(uf._n, uf._x3, uf._p3)]
uf_csv["ic95_inf_3m"] = [np.nan if (n < 10 or 0 < x < 10) else round(100 * l, 1) for n, x, l in zip(uf._n, uf._x3, uf._lo)]
uf_csv["ic95_sup_3m"] = [np.nan if (n < 10 or 0 < x < 10) else round(100 * h, 1) for n, x, h in zip(uf._n, uf._x3, uf._hi)]
salva_csv(uf_csv.drop(columns=[c for c in uf_csv if c.startswith("_")]).sort_values("uf"), "agente1_3_cobertura_uf.csv")
print("\n  Cobertura em 3 meses por UF:")
print(uf_csv[["uf", "n_nao_previos", "cob_3m"]].sort_values("uf").to_string(index=False))

# gráfico barras UF (apenas UFs com n>=10 e numerador fora de supressão; UFs com n<30 sinalizadas)
pu = uf[(uf._n >= 10) & ~((uf._x3 > 0) & (uf._x3 < 10))].sort_values("_p3")
fig, ax = plt.subplots(figsize=(9, 8))
cols = ["#9aa5b1" if n < 30 else "#1f3b6f" for n in pu._n]
ax.barh(pu.categoria, 100 * pu._p3, xerr=[100 * (pu._p3 - pu._lo), 100 * (pu._hi - pu._p3)], color=cols,
        ecolor="#e4572e", capsize=2)
nac = (nprev.m_any.notna() & (nprev.m_any <= 3)).mean() * 100
ax.axvline(nac, ls="--", color="#e4572e", lw=1)
ax.text(nac + 0.3, -0.9, f"Brasil (Nexus): {nac:.1f}%".replace(".", ","), color="#e4572e", fontsize=8)
for i, (p, n) in enumerate(zip(pu._p3, pu._n)):
    ax.text(100 * pu._hi.iloc[i] + 0.5, i, f"n={sup(n)}", va="center", fontsize=7)
ax.set_xlabel("% que iniciou sacubitril-valsartana ou dapagliflozina (APAC) em até 3 meses após a alta (IC 95% Wilson)")
ax.set_ylabel("UF de residência (AIH índice)")
ax.set_title("Cobertura de terapia em até 3 meses após a 1ª internação por IC, por UF\n"
             "Não usuários prévios; alta 07/2022–09/2024", fontsize=11)
supr = sorted(set(uf.categoria) - set(pu.categoria))
rodape(fig, "Barras cinza: n<30 (estimativa instável)." + (f" UFs suprimidas (n ou numerador <10): {', '.join(supr)}." if supr else ""))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_3_cobertura_uf.png", dpi=150)
plt.close(fig)

# curva de incidência acumulada (sem censura até 12 meses: alta <= 09/2024 e dados até 12/2025)
ks = np.arange(0, 13)
fig, ax = plt.subplots(figsize=(8, 5.5))
for f, lab, c in [("any", "Qualquer dos dois", "#1f3b6f"), ("sac", "Sacubitril-valsartana", "#3a86ff"),
                  ("dapa", "Dapagliflozina (CID I50)", "#8ac926")]:
    y = [100 * (nprev[f"m_{f}"].notna() & (nprev[f"m_{f}"] <= k)).mean() for k in ks]
    ax.step(ks, y, where="post", label=lab, color=c, lw=2)
yob = [100 * (nprev.m_ob.notna() & (nprev.m_ob <= k)).mean() for k in ks]
ax.step(ks, yob, where="post", label="Óbito hospitalar (evento competitivo)", color="#e4572e", lw=1.5, ls="--")
ax.axvline(3, color="grey", ls=":", lw=1)
ax.set_xticks(ks)
ax.set_xlabel("Meses após o mês da alta (competência SIA; 0 = mês da alta)")
ax.set_ylabel("Incidência acumulada (%)")
ax.set_title(f"Incidência acumulada da 1ª dispensação após a 1ª internação por IC\nNão usuários prévios (n={sup(NN)}); alta 07/2022–09/2024", fontsize=11)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
rodape(fig, "Sem censura em 12 meses (dados até 12/2025). Óbitos fora do hospital não são captados.")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_3_incidencia_acumulada.png", dpi=150)
plt.close(fig)

# ============================================================ PEDIDO 5 — desfechos
print("\n== PEDIDO 5: reinternação sem landmark (coorte toda)")
r = []
for c, lab in [("r30_any", "reinternação qualquer causa 30 d"), ("r90_any", "reinternação qualquer causa 90 d"),
               ("r30_ic", "reinternação por IC 30 d"), ("r90_ic", "reinternação por IC 90 d"),
               ("ob30", "óbito hospitalar 30 d"), ("ob90", "óbito hospitalar 90 d")]:
    k = int(df[c].sum())
    r.append({"desfecho": lab, "n_eventos": sup(k), "n_coorte": sup(NTOT), "pct_ic95": prop_ci(k, NTOT)})
t30 = pd.DataFrame(r)
print(t30.to_string(index=False))
salva_csv(t30, "agente1_5_reinternacao_30_90d.csv")


def desf_tab(d, W, gcol, rot):
    d = d.copy()
    L, fim = pd.to_datetime(d[f"L{W}"]), pd.to_datetime(d[f"fim{W}"])
    d["ev_ic"] = d[f"t_ic{W}"].notna()
    d["ev_any"] = d[f"t_any{W}"].notna()
    d["ev_ob"] = d[f"t_ob{W}"].notna()
    tc = pd.concat([pd.to_datetime(d[f"t_ic{W}"]), pd.to_datetime(d[f"t_ob{W}"])], axis=1).min(axis=1)
    d["ev_comp"] = tc.notna()
    d["t_comp"] = np.where(d.ev_comp, (tc - L).dt.days, (fim - L).dt.days)
    out = []
    for g, gg in d.groupby(gcol):
        n = len(gg)
        row = {"analise": rot, "grupo": g, "n": sup(n)}
        for c, lab in [("ev_ic", "reint_IC"), ("ev_any", "reint_qualquer"), ("ev_ob", "obito_hosp"), ("ev_comp", "composto")]:
            row[lab] = prop_ci(int(gg[c].sum()), n)
        u = gg[f"uti{W}"]
        row["pct_com_UTI_reint"] = prop_ci(int((u > 0).sum()), n)
        row["diarias_UTI_reint_total"] = int(u.sum()) if n >= 10 else "supr."
        row["diarias_UTI_reint_media"] = round(u.mean(), 2) if n >= 10 else "supr."
        out.append(row)
    # RR composto b vs c
    b, c = d[d[gcol] == "b_iniciou"], d[d[gcol] == "c_nao_recebeu"]
    rr_txt = ""
    if len(b) >= 10 and len(c) >= 10:
        pb, pc = b.ev_comp.mean(), c.ev_comp.mean()
        se = np.sqrt((1 - pb) / b.ev_comp.sum() + (1 - pc) / c.ev_comp.sum())
        rr = pb / pc
        lr = logrank_test(b.t_comp, c.t_comp, b.ev_comp, c.ev_comp)
        rr_txt = (f"RR composto b/c = {rr:.2f} (IC95% {np.exp(np.log(rr) - 1.96 * se):.2f}–{np.exp(np.log(rr) + 1.96 * se):.2f}); "
                  f"dif. risco = {100 * (pb - pc):.1f} p.p.; log-rank p = {lr.p_value:.3g}")
    return pd.DataFrame(out), d, rr_txt


print("\n== PEDIDO 5: landmark")
tabs, rrs = [], []
for W in (3, 6):
    pre = df[f"ob_pre{W}"].notna()
    for g, gg in df.groupby(f"g{W}"):
        rrs.append({"analise": f"saídas antes do landmark (janela {W}m)", "grupo": g,
                    "texto": f"óbito hospitalar antes do landmark: {sup(int(gg[f'ob_pre{W}'].notna().sum()))} de {sup(len(gg))}"})
    lm = df[~pre]
    print(f"  janela {W}m: excluídos por óbito hospitalar antes do landmark = {sup(int(pre.sum()))}; "
          f"permanecem {sup(len(lm))}; internados no landmark = {sup(int(lm[f'internado_L{W}'].sum()))}; "
          f"com reinternação entre alta e landmark = {sup(int(lm[f'reint_pre{W}'].sum()))}")
    t, dd, rr = desf_tab(lm, W, f"g{W}", f"landmark janela {W}m")
    tabs.append(t)
    rrs.append({"analise": f"landmark janela {W}m", "grupo": "b vs c", "texto": rr})
    print(t.to_string(index=False)); print("   ", rr)
    if W == 3:
        dd3 = dd
        lm_pp = lm[lm.incl_pelo_passado]
        t, _, rr = desf_tab(lm_pp, W, f"g{W}", "landmark 3m — só quem cumpria o critério Nexus antes do índice")
        tabs.append(t)
        rrs.append({"analise": "sensibilidade incl_pelo_passado (janela 3m)", "grupo": "b vs c", "texto": rr})
        print(f"  [sens.] só incl_pelo_passado (n={sup(len(lm_pp))}):"); print(t.to_string(index=False)); print("   ", rr)
salva_csv(pd.concat(tabs), "agente1_5_desfechos_landmark.csv")
salva_csv(pd.DataFrame(rrs), "agente1_5_comparacoes.csv")

# Kaplan-Meier (1 - S) do composto, janela 3m
fig, ax = plt.subplots(figsize=(8, 5.5))
lab = {"a_previo": "(a) usuário prévio", "b_iniciou": "(b) iniciou em até 3 meses", "c_nao_recebeu": "(c) não recebeu em 3 meses"}
cor = {"a_previo": "#9aa5b1", "b_iniciou": "#1f3b6f", "c_nao_recebeu": "#e4572e"}
atrisk = []
for g in ["b_iniciou", "c_nao_recebeu", "a_previo"]:
    gg = dd3[dd3.g3 == g]
    km = KaplanMeierFitter().fit(gg.t_comp / 30.4375, gg.ev_comp, label=f"{lab[g]} (n={sup(len(gg))})")
    sf = km.survival_function_
    ci = km.confidence_interval_
    ax.step(sf.index, 100 * (1 - sf.iloc[:, 0]), where="post", color=cor[g], lw=2, label=km._label)
    ax.fill_between(ci.index, 100 * (1 - ci.iloc[:, 0]), 100 * (1 - ci.iloc[:, 1]), step="post", color=cor[g], alpha=.15)
    atrisk.append([g] + [sup(int((gg.t_comp / 30.4375 >= m).sum())) for m in (0, 3, 6, 9, 11.9)])
ax.set_xlim(0, 12)
ax.set_xlabel("Meses após o landmark (1º dia do 4º mês após o mês da alta)")
ax.set_ylabel("Incidência acumulada do composto (%)\n(reinternação por IC ou óbito hospitalar)")
ax.set_title("Reinternação por IC ou óbito hospitalar após o landmark, por exposição\n(Kaplan-Meier, 1−S; IC 95%)", fontsize=11)
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=.3)
txt = "Em risco (0/3/6/9/12 m): " + " | ".join(f"{a[0][0]}: " + "/".join(a[1:]) for a in atrisk)
rodape(fig, txt + ". Censura em 2025-12-31. Associação, não causalidade.")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "agente1_5_km_composto.png", dpi=150)
plt.close(fig)

# ============================================================ PEDIDO 6 — custos (janela 3m, 12 meses pós-landmark)
print("\n== PEDIDO 6: custo observado (12 meses após landmark, janela 3m)")
lm = df[df.ob_pre3.isna()].copy()


def resumo(x, n_min=10):
    if len(x) < n_min:
        return {"n": sup(len(x)), "media": "supr.", "mediana": "supr.", "p25": "supr.", "p75": "supr.", "total": "supr."}
    return {"n": sup(len(x)), "media": round(x.mean(), 2), "mediana": round(x.median(), 2), "p25": round(x.quantile(.25), 2),
            "p75": round(x.quantile(.75), 2), "total": round(x.sum(), 2)}


rows = []
for g, gg in lm.groupby("g3"):
    for c, lab_ in [("val_ic3", "SIH reinternações por IC (R$/paciente)"), ("val_any3", "SIH reinternações todas as causas (R$/paciente)"),
                    ("uti3", "diárias de UTI em reinternações (dias/paciente)"), ("n_any3", "nº de AIHs de reinternação/paciente")]:
        rows.append({"grupo": g, "medida": lab_, "base": "todos do grupo", **resumo(gg[c])})
    for c, lab_ in [("val_any3", "SIH todas as causas entre quem reinternou (R$/paciente)")]:
        rows.append({"grupo": g, "medida": lab_, "base": "só com reinternação", **resumo(gg.loc[gg.n_any3 > 0, c])})
    for f, lab_ in [("sac", "APAC sacubitril-valsartana (vl_apres R$/paciente tratado)"), ("dapa", "APAC dapagliflozina CID I50 (vl_apres R$/paciente tratado)")]:
        t = gg[gg[f"apac_{f}_n3"] > 0]
        rows.append({"grupo": g, "medida": lab_, "base": "pacientes com >=1 APAC no período", **resumo(t[f"apac_{f}_vl3"])})
        rows.append({"grupo": g, "medida": lab_.replace("vl_apres R$", "nº de competências") , "base": "pacientes com >=1 APAC no período",
                     **resumo(t[f"apac_{f}_n3"].astype(float))})
t6 = pd.DataFrame(rows)
print(t6.to_string(index=False))
salva_csv(t6, "agente1_6_custos.csv")
print("\nArquivos gravados em", OUT)
