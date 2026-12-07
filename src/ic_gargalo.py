"""Investigação 002 — pedido 4: proxies de gargalo nos 3 meses após a alta (b iniciou vs c não iniciou,
entre não usuários prévios). Só agregados; células <10 suprimidas; atribuição Nexus.

Janela pós-alta: SIA = competências do mês da alta até alta+3; SIH = dt_atend em (alta, alta + 3 meses].
Uso: python src/ic_gargalo.py
"""
import unicodedata

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from ic_comum import DER, OUT, ROOT, carrega, grupo, prop_ci, rodape, salva_csv, sup, wilson

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
df = carrega()
df["g3"] = grupo(df, 3)
coh = df[["patient_id", "dt_in", "ep_out", "mes_alta", "g3", "first_any"]].copy()
con.register("coh", coh)
con.execute("CREATE TABLE c AS SELECT * FROM coh")

print("== Categorias de CBO com 'CARDIOL' nos registros ambulatoriais (SIA) da coorte, janela pós-alta")
for r in con.execute("""
SELECT e.nm_cboprof, e.base, count(DISTINCT e.patient_id) FROM c JOIN ev e ON e.patient_id=c.patient_id
WHERE e.base LIKE 'sia%' AND upper(e.nm_cboprof) LIKE '%CARDIOL%'
  AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH GROUP BY 1,2 ORDER BY 3 DESC""").fetchall():
    print(f"  {r[0]} | {r[1]} | pacientes={sup(r[2])}")
print("== Procedimentos 'ECOCARDIOGRAF' na coorte (internação índice ou 3 meses pós-alta)")
for r in con.execute("""
SELECT e.proc_id, e.nm_proc_id, e.base, count(DISTINCT e.patient_id) FROM c JOIN ev e ON e.patient_id=c.patient_id
WHERE upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%'
  AND ((e.base='sih_sp' AND e.dt_atend >= c.dt_in AND e.dt_atend <= c.ep_out + INTERVAL 3 MONTH)
    OR (e.base LIKE 'sia%' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH))
GROUP BY 1,2,3 ORDER BY 4 DESC""").fetchall():
    print(f"  {r[0]} | {r[1]} | {r[2]} | pacientes={sup(r[3])}")

flags = con.execute("""
SELECT c.patient_id,
  bool_or(e.base LIKE 'sia%' AND upper(e.nm_cboprof) LIKE '%CARDIOL%' AND e.dt_atend >= c.mes_alta
          AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH) cardio_pos,
  bool_or(e.base='sia_bi' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH) bpa_pos,
  bool_or(upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND e.base='sih_sp' AND e.dt_atend >= c.dt_in AND e.dt_atend <= c.ep_out) eco_int,
  bool_or(upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND (
          (e.base='sih_sp' AND e.dt_atend > c.ep_out AND e.dt_atend <= c.ep_out + INTERVAL 3 MONTH) OR
          (e.base LIKE 'sia%' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH))) eco_pos,
  bool_or(upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND e.dt_atend < c.dt_in AND e.dt_atend >= c.dt_in - INTERVAL 12 MONTH) eco_pre12
FROM c LEFT JOIN ev e ON e.patient_id=c.patient_id
 AND e.dt_atend >= c.dt_in - INTERVAL 12 MONTH AND e.dt_atend <= c.mes_alta + INTERVAL 4 MONTH
GROUP BY 1""").df()
d = coh.merge(flags, on="patient_id", how="left").fillna({k: False for k in ["cardio_pos", "bpa_pos", "eco_int", "eco_pos", "eco_pre12"]})
d["eco_int_ou_pos"] = d.eco_int | d.eco_pos
d = d[d.g3 != "a_previo"]

rows = []
lab = {"bpa_pos": "(iii) qualquer registro ambulatorial BPA-I (sia_bi) pós-alta",
       "cardio_pos": "(i) atendimento ambulatorial com CBO de cardiologia pós-alta",
       "eco_int": "(ii-a) ecocardiograma durante a internação índice (episódio)",
       "eco_pos": "(ii-b) ecocardiograma nos 3 meses pós-alta",
       "eco_int_ou_pos": "(ii-c) ecocardiograma na internação índice OU pós-alta",
       "eco_pre12": "(extra) ecocardiograma nos 12 meses antes do índice"}
for k, nm in lab.items():
    r = {"proxy": nm}
    tab = []
    for g in ["b_iniciou", "c_nao_recebeu", "todos_nao_previos"]:
        gg = d if g == "todos_nao_previos" else d[d.g3 == g]
        x, n = int(gg[k].sum()), len(gg)
        r[f"{g}_n"] = sup(n)
        r[f"{g}_pct_ic95"] = prop_ci(x, n)
        if g != "todos_nao_previos":
            tab.append([x, n - x])
    r["p_qui2_b_vs_c"] = f"{chi2_contingency(tab)[1]:.3g}" if min(min(t) for t in tab) >= 10 else "supr."
    rows.append(r)
t4 = pd.DataFrame(rows)
print(t4.to_string(index=False))
salva_csv(t4, "agente1_4_proxies_gargalo.csv")

# funil entre quem NÃO iniciou (c): proporção sem cada contato
c_ = d[d.g3 == "c_nao_recebeu"]
fun = [("Não usuários prévios que não iniciaram em 3 m", len(c_)),
       ("… com algum BPA-I pós-alta", int(c_.bpa_pos.sum())),
       ("… com atendimento de cardiologista pós-alta", int(c_.cardio_pos.sum())),
       ("… com eco na internação ou pós-alta", int(c_.eco_int_ou_pos.sum())),
       ("… com cardiologista E eco", int((c_.cardio_pos & c_.eco_int_ou_pos).sum()))]
salva_csv(pd.DataFrame([{"etapa": a, "n": sup(b), "pct": prop_ci(b, len(c_))} for a, b in fun]), "agente1_4_funil_nao_iniciou.csv")
for a, b in fun:
    print(f"  {a}: {sup(b)} ({prop_ci(b, len(c_))})")

# gráfico
fig, ax = plt.subplots(figsize=(9, 5.5))
ks = ["bpa_pos", "cardio_pos", "eco_int", "eco_pos", "eco_int_ou_pos"]
y = np.arange(len(ks))
for j, (g, cor, nm) in enumerate([("b_iniciou", "#1f3b6f", "(b) iniciou em até 3 meses"), ("c_nao_recebeu", "#e4572e", "(c) não recebeu em 3 meses")]):
    gg = d[d.g3 == g]
    p = np.array([gg[k].mean() for k in ks]) * 100
    ci = np.array([wilson(int(gg[k].sum()), len(gg)) for k in ks]) * 100
    ax.barh(y + (0.2 if j == 0 else -0.2), p, height=0.38, color=cor, label=f"{nm} (n={sup(len(gg))})",
            xerr=[p - ci[:, 0], ci[:, 1] - p], ecolor="black", capsize=2)
ax.set_yticks(y)
ax.set_yticklabels([lab[k].split(") ", 1)[1] for k in ks], fontsize=8)
ax.set_xlabel("% de pacientes (IC 95% Wilson)")
ax.set_title("Contatos com o sistema após a 1ª internação por IC,\npor início de terapia — não usuários prévios; alta 07/2022–09/2024", fontsize=10)
ax.set_xlim(0, 100)
ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.6))
ax.grid(axis="x", alpha=.3)
rodape(fig, "Janela: SIA = competências do mês da alta até alta+3; SIH = até 3 meses após a alta.")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_4_proxies_gargalo.png", dpi=150)
plt.close(fig)

# (iv) município da 1ª dispensação vs residência (entre quem iniciou em até 3 meses)
UF_NOME = {"AC": "ACRE", "AL": "ALAGOAS", "AP": "AMAPA", "AM": "AMAZONAS", "BA": "BAHIA", "CE": "CEARA", "DF": "DISTRITO FEDERAL",
           "ES": "ESPIRITO SANTO", "GO": "GOIAS", "MA": "MARANHAO", "MT": "MATO GROSSO", "MS": "MATO GROSSO DO SUL",
           "MG": "MINAS GERAIS", "PA": "PARA", "PB": "PARAIBA", "PR": "PARANA", "PE": "PERNAMBUCO", "PI": "PIAUI",
           "RJ": "RIO DE JANEIRO", "RN": "RIO GRANDE DO NORTE", "RS": "RIO GRANDE DO SUL", "RO": "RONDONIA", "RR": "RORAIMA",
           "SC": "SANTA CATARINA", "SP": "SAO PAULO", "SE": "SERGIPE", "TO": "TOCANTINS"}


def norm(x):
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == "":
        return None
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().upper()
    return "".join(ch for ch in x if ch.isalnum())


ap = pd.read_parquet(DER / "ic_apac.parquet", columns=["patient_id", "dt_atend", "nm_munpac", "uf_residencia",
                                                       "nm_municipio_instituicao", "nm_estado_instituicao"])
b = df[df.g3 == "b_iniciou"][["patient_id", "first_any"]]
f1 = ap.merge(b, on="patient_id")
f1 = f1[pd.to_datetime(f1.dt_atend) == pd.to_datetime(f1.first_any)]
f1["res"] = [None if (norm(m) is None or u is None) else norm(m) + "|" + norm(UF_NOME.get(u, u)) for m, u in zip(f1.nm_munpac, f1.uf_residencia)]
f1["inst"] = [None if (norm(m) is None or norm(e) is None) else norm(m) + "|" + norm(e) for m, e in zip(f1.nm_municipio_instituicao, f1.nm_estado_instituicao)]
f1["uf_inst"] = [norm(e) for e in f1.nm_estado_instituicao]
f1["uf_res"] = [norm(UF_NOME.get(u, u)) if u else None for u in f1.uf_residencia]
g = f1.groupby("patient_id")
pp = pd.DataFrame({
    "algum_faltante": g.apply(lambda x: x.res.isna().all() or x.inst.isna().all()),
    "algum_igual": g.apply(lambda x: (x.res.notna() & (x.res == x.inst)).any()),
    "uf_diferente": g.apply(lambda x: (x.uf_inst.notna() & x.uf_res.notna() & (x.uf_inst != x.uf_res)).all()),
})
nb = len(b)
valid = pp[~pp.algum_faltante]
x_dif = int((~valid.algum_igual).sum())
x_ufd = int(valid.uf_diferente.sum())
print(f"\n== (iv) 1ª dispensação (iniciou em até 3 m, n={sup(nb)}): avaliáveis={sup(len(valid))}; "
      f"faltante={sup(int(pp.algum_faltante.sum()))}; município diferente do de residência={sup(x_dif)} ({prop_ci(x_dif, len(valid))}); "
      f"UF diferente={sup(x_ufd)} ({prop_ci(x_ufd, len(valid))})")
salva_csv(pd.DataFrame([
    {"medida": "iniciaram em até 3 meses", "n": sup(nb), "pct_ic95": ""},
    {"medida": "avaliáveis (município e UF preenchidos nos dois lados)", "n": sup(len(valid)), "pct_ic95": prop_ci(len(valid), nb)},
    {"medida": "1ª APAC em município diferente do de residência", "n": sup(x_dif), "pct_ic95": prop_ci(x_dif, len(valid))},
    {"medida": "1ª APAC em UF diferente da de residência", "n": sup(x_ufd), "pct_ic95": prop_ci(x_ufd, len(valid))},
]), "agente1_4_municipio_dispensacao.csv")

# janela para a 1ª APAC I50 de dapagliflozina na base (mês) — agregado
r = con.execute("""SELECT min(dt_atend), count(DISTINCT patient_id) FILTER (WHERE dt_atend < DATE '2025-01-01')
                   FROM ev WHERE base='sia_am' AND proc_id='0604820011' AND cidpri LIKE 'I50%'""").fetchone()
print(f"\n== 1ª competência com APAC de dapagliflozina CID I50 na base: {r[0]} (pacientes distintos em 2024: {sup(r[1])})")
