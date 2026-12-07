"""Investigação 002 — pedidos 11 e 12.
 11: coorte "era PCDT 2024" (1ª AIH I50 desde 2022-07, washout 6 m, transferências fundidas, alta viva, idade 18-110),
     alta 2024-10-01 a 2025-09-30 (competência sia_am máxima = 2025-12 => 3 m de janela até alta 09/2025; 6 m até 06/2025).
     Dispensação de dapagliflozina CID I50 / dapagliflozina qualquer CID / sacubitril-valsartana / qualquer um (sac ou dapa I50),
     excluindo usuários prévios de cada fármaco do denominador correspondente. Estratos: diabetes, idade, sexo, região/UF, mês da alta.
 12: dispensação por "investigação completa" (cardiologista E eco até 3 m após a alta, definições do pedido 4),
     coorte original (alta 07/2022-09/2024, sacubitril) e coorte do pedido 11 (dapagliflozina I50).
Intermediário individual: dados/nexus/derivados/ic_coorte_pcdt.parquet (NUNCA compartilhar).
Console e arquivos: só agregados, células <10 suprimidas, atribuição Nexus.

Uso: python src/ic_pcdt.py
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic_comum import DER, OUT, REGIAO, ROOT, carrega, grupo, prop_ci, rodape, salva_csv, sup, wilson

N = ROOT / "dados" / "nexus"
ALTA_INI, ALTA_FIM, FIM_SIA = "2024-10-01", "2025-09-30", "2025-12-01"
SAC = "('0604830017','0604830025','0604830033')"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")
con.execute(f"CREATE TABLE inter AS SELECT * FROM read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}')")

# ======================================================== coorte do pedido 11 (mesma lógica de src/ic_coorte.py)
flux = []


def add(etapa, n):
    flux.append({"etapa": etapa, "n": sup(n)})
    print(f"  {etapa}: {sup(n)}")


print("== PEDIDO 11: fluxograma")
con.execute("""
CREATE TABLE idx0 AS
WITH ic AS (SELECT * FROM inter WHERE cid LIKE 'I50%'),
cand AS (SELECT *, row_number() OVER (PARTITION BY patient_id ORDER BY dt_in, dt_out, atendimento_id) rn
         FROM ic WHERE dt_in >= DATE '2022-07-01')
SELECT c.* EXCLUDE (rn), EXISTS (SELECT 1 FROM ic WHERE ic.patient_id=c.patient_id AND ic.dt_in < c.dt_in
       AND ic.dt_in >= c.dt_in - INTERVAL 6 MONTH) washout_falha
FROM cand c WHERE rn = 1""")
con.execute("""
CREATE TABLE idx1 AS
SELECT i.patient_id, i.dt_in, i.idade, i.uf, max(e.dt_out) ep_out, bool_or(e.obito) ep_obito, min(i.ep) ep
FROM idx0 i JOIN inter e ON e.patient_id=i.patient_id AND e.ep=i.ep AND e.dt_in >= i.dt_in
WHERE NOT i.washout_falha GROUP BY ALL""")
add("Pacientes com 1ª AIH I50 desde 2022-07 e washout de 6 m (todas as altas)", con.execute("SELECT count(*) FROM idx1").fetchone()[0])
add(f"  com alta do episódio entre {ALTA_INI} e {ALTA_FIM}",
    con.execute(f"SELECT count(*) FROM idx1 WHERE ep_out BETWEEN DATE '{ALTA_INI}' AND DATE '{ALTA_FIM}'").fetchone()[0])
con.execute(f"DELETE FROM idx1 WHERE NOT (ep_out BETWEEN DATE '{ALTA_INI}' AND DATE '{ALTA_FIM}')")
add("  excluídos: óbito no episódio índice", con.execute("SELECT count(*) FROM idx1 WHERE ep_obito").fetchone()[0])
con.execute("DELETE FROM idx1 WHERE ep_obito")
add("  excluídos: idade inválida (999, >110, nula) ou <18",
    con.execute("SELECT count(*) FROM idx1 WHERE idade IS NULL OR idade=999 OR idade>110 OR idade<18").fetchone()[0])
con.execute("DELETE FROM idx1 WHERE idade IS NULL OR idade=999 OR idade>110 OR idade<18")
NCO = con.execute("SELECT count(*) FROM idx1").fetchone()[0]
add("COORTE PCDT (alta viva 10/2024–09/2025)", NCO)

# dispensações (todos os fármacos, qualquer CID) dos pacientes da coorte, deduplicadas
con.execute(f"""
CREATE TABLE ap AS SELECT patient_id, dt_atend,
  CASE WHEN proc_id IN {SAC} THEN 'SAC' WHEN cidpri LIKE 'I50%' THEN 'DAPA_I50' ELSE 'DAPA_OUTRO' END tipo
FROM ev SEMI JOIN idx1 USING (patient_id)
WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id='0604820011')
QUALIFY row_number() OVER (PARTITION BY atendimento_id, dt_atend, proc_id ORDER BY dt_atend)=1""")
con.execute(f"""
CREATE TABLE c AS
SELECT i.*, date_trunc('month', i.dt_in)::DATE mes_in, date_trunc('month', i.ep_out)::DATE mes_alta,
  p.sexo, p.raca_cor, p.uf_residencia uf_pac, p.teve_e10_e14,
  EXISTS (SELECT 1 FROM ev e WHERE e.patient_id=i.patient_id AND e.cidpri BETWEEN 'E10' AND 'E14ZZ'
          AND e.dt_atend <= i.ep_out) dm_hist
FROM idx1 i JOIN pac p USING (patient_id)""")


def prev_first(tipos, nome):
    t = "(" + ",".join(f"'{x}'" for x in tipos) + ")"
    con.execute(f"""
    CREATE TABLE x_{nome} AS SELECT c.patient_id,
      coalesce(bool_or(a.dt_atend >= c.mes_in - INTERVAL 6 MONTH AND a.dt_atend < c.mes_alta), false) prev_{nome},
      datediff('month', c.mes_alta, min(a.dt_atend) FILTER (WHERE a.dt_atend >= c.mes_alta)) m_{nome}
    FROM c LEFT JOIN ap a ON a.patient_id=c.patient_id AND a.tipo IN {t} GROUP BY c.patient_id, c.mes_alta""")

for tipos, nome in [(["DAPA_I50"], "dapa_i50"), (["DAPA_I50", "DAPA_OUTRO"], "dapa_qq"), (["SAC"], "sac"),
                    (["SAC", "DAPA_I50"], "qualquer")]:
    prev_first(tipos, nome)
d = con.execute("""SELECT c.*, x1.* EXCLUDE (patient_id), x2.* EXCLUDE (patient_id), x3.* EXCLUDE (patient_id),
                   x4.* EXCLUDE (patient_id) FROM c JOIN x_dapa_i50 x1 USING (patient_id) JOIN x_dapa_qq x2 USING (patient_id)
                   JOIN x_sac x3 USING (patient_id) JOIN x_qualquer x4 USING (patient_id)""").df()
d["uf_idx"] = d.uf.fillna(d.uf_pac)
d["regiao"] = d.uf_idx.map(REGIAO)
d["idade75"] = np.where(d.idade <= 75, "≤75", ">75")
d["diabetes"] = np.where(d.dm_hist, "com diabetes (CID E10–E14 até a alta)", "sem diabetes (CID E10–E14 até a alta)")
d["diabetes_flag"] = np.where(d.teve_e10_e14, "teve_e10_e14 = sim", "teve_e10_e14 = não")
d["mes_alta_txt"] = pd.to_datetime(d.mes_alta).dt.strftime("%Y-%m")
d["seg6"] = pd.to_datetime(d.mes_alta) <= pd.Timestamp("2025-06-01")  # 6 meses de janela até competência 2025-12
d["alta_ate_2025_06"] = d.seg6
d.to_parquet(DER / "ic_coorte_pcdt.parquet", index=False)
salva_csv(pd.DataFrame(flux), "agente1_11_fluxograma.csv")
print(f"  com diabetes (histórico CID até a alta): {sup(int(d.dm_hist.sum()))}; teve_e10_e14: {sup(int(d.teve_e10_e14.sum()))}")

FARM = {"dapa_i50": "dapagliflozina CID I50", "dapa_qq": "dapagliflozina qualquer CID", "sac": "sacubitril-valsartana",
        "qualquer": "qualquer um (sacubitril ou dapagliflozina I50)"}


def cob(dd, f, k):
    base = dd[~dd[f"prev_{f}"]]
    if k == 6:
        base = base[base.seg6]
    x = int((base[f"m_{f}"].notna() & (base[f"m_{f}"] <= k)).sum())
    return x, len(base)


rows = []
estratos = [("total", None), ("diabetes", "diabetes"), ("diabetes_flag", "diabetes_flag"), ("idade", "idade75"),
            ("sexo", "sexo"), ("regiao", "regiao")]
for f in FARM:
    for nome, col in estratos:
        grupos = [("todos", d)] if col is None else list(d.groupby(col))
        for g, gg in grupos:
            r = {"farmaco": FARM[f], "estrato": nome, "categoria": g, "usuarios_previos_excluidos": sup(int(gg[f"prev_{f}"].sum()))}
            for k in (3, 6):
                x, n = cob(gg, f, k)
                r[f"n_denominador_{k}m"] = sup(n)
                r[f"n_dispensou_{k}m"] = sup(x)
                r[f"pct_{k}m_ic95"] = prop_ci(x, n)
            rows.append(r)
    # sem diabetes x idade
    for g, gg in d[~d.dm_hist].groupby("idade75"):
        r = {"farmaco": FARM[f], "estrato": "sem diabetes × idade", "categoria": g, "usuarios_previos_excluidos": sup(int(gg[f"prev_{f}"].sum()))}
        for k in (3, 6):
            x, n = cob(gg, f, k)
            r[f"n_denominador_{k}m"], r[f"n_dispensou_{k}m"], r[f"pct_{k}m_ic95"] = sup(n), sup(x), prop_ci(x, n)
        rows.append(r)
    # sensibilidade: altas até 2025-06 (afasta os últimos meses, possivelmente incompletos)
    x, n = cob(d[d.seg6], f, 3)
    rows.append({"farmaco": FARM[f], "estrato": "sensibilidade", "categoria": "alta 10/2024–06/2025",
                 "n_denominador_3m": sup(n), "n_dispensou_3m": sup(x), "pct_3m_ic95": prop_ci(x, n)})
t11 = pd.DataFrame(rows)
salva_csv(t11, "agente1_11_dispensacao_estratos.csv")
print(t11.to_string(index=False))

# UF (n>=30 no denominador de dapa I50, 3 m)
uf_rows = []
for u, gg in d.groupby("uf_idx"):
    r = {"uf": u, "regiao": REGIAO.get(u)}
    for f in ["dapa_i50", "sac", "qualquer"]:
        x, n = cob(gg, f, 3)
        r[f"n_{f}"] = sup(n)
        r[f"pct3m_{f}"] = prop_ci(x, n) if n >= 30 else "n<30 (ver região)"
    uf_rows.append(r)
salva_csv(pd.DataFrame(uf_rows).sort_values("uf"), "agente1_11_dispensacao_uf.csv")

# mês da alta (tendência)
mm = []
for m, gg in d.groupby("mes_alta_txt"):
    r = {"mes_alta": m}
    for f in ["dapa_i50", "dapa_qq", "sac", "qualquer"]:
        x, n = cob(gg, f, 3)
        r[f"n_{f}"], r[f"x_{f}"], r[f"pct3m_{f}"] = sup(n), sup(x), prop_ci(x, n)
        r[f"_n_{f}"], r[f"_x_{f}"] = n, x
    xs, ns = cob(gg[~gg.dm_hist], "dapa_i50", 3)
    r["n_dapa_i50_sem_dm"], r["pct3m_dapa_i50_sem_dm"] = sup(ns), prop_ci(xs, ns)
    r["_n_sdm"], r["_x_sdm"] = ns, xs
    mm.append(r)
mm = pd.DataFrame(mm)
salva_csv(mm[[c for c in mm if not c.startswith("_")]], "agente1_11_dispensacao_mes_alta.csv")
print(mm[["mes_alta", "n_dapa_i50", "pct3m_dapa_i50", "pct3m_dapa_i50_sem_dm", "pct3m_sac", "pct3m_qualquer"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 5.5))
xx = np.arange(len(mm))
for (nk, xk, lab, cor) in [("_n_dapa_i50", "_x_dapa_i50", "Dapagliflozina CID I50 (todos)", "#8ac926"),
                           ("_n_sdm", "_x_sdm", "Dapagliflozina CID I50 (sem diabetes)", "#2a9d8f"),
                           ("_n_sac", "_x_sac", "Sacubitril-valsartana", "#3a86ff"),
                           ("_n_qualquer", "_x_qualquer", "Qualquer um dos dois", "#1f3b6f")]:
    p, lo, hi = [], [], []
    for n, x in zip(mm[nk], mm[xk]):
        ok = n >= 10 and not (0 < x < 10)
        a, b = wilson(x, n) if n else (np.nan, np.nan)
        p.append(100 * x / n if ok else np.nan); lo.append(100 * a if ok else np.nan); hi.append(100 * b if ok else np.nan)
    ax.plot(xx, p, marker="o", color=cor, label=lab, lw=2)
    ax.fill_between(xx, lo, hi, color=cor, alpha=.12)
ax.set_xticks(xx)
ax.set_xticklabels(mm.mes_alta, rotation=45, fontsize=8)
ax.set_xlabel("Mês da alta da 1ª internação por IC")
ax.set_ylabel("% com 1ª dispensação (APAC) em até 3 meses\n(não usuários prévios do fármaco; IC 95% Wilson)")
ax.set_title("Dispensação após a alta por IC na era do PCDT 2024, por mês da alta", fontsize=11)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
rodape(fig, "Pontos ausentes = célula suprimida (<10). 1ª APAC de dapagliflozina com CID I50 na base: 11/2024. "
            "Competências de 2025-10 a 2025-12 podem estar incompletas.")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_11_dispensacao_mes_alta.png", dpi=150)
plt.close(fig)


# ======================================================== PEDIDO 12 — investigação completa
def inv_flags(coh):
    con.register("coh_df", coh[["patient_id", "dt_in", "ep_out", "mes_alta"]])
    con.execute("CREATE OR REPLACE TABLE ch AS SELECT * FROM coh_df")
    return con.execute("""
    SELECT ch.patient_id,
      min(e.dt_atend) FILTER (WHERE e.base LIKE 'sia%' AND upper(e.nm_cboprof) LIKE '%CARDIOL%'
          AND e.dt_atend >= ch.mes_alta AND e.dt_atend <= ch.mes_alta + INTERVAL 3 MONTH) mes_cardio,
      min(date_trunc('month', e.dt_atend)) FILTER (WHERE upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND (
          (e.base='sih_sp' AND e.dt_atend >= ch.dt_in AND e.dt_atend <= ch.ep_out + INTERVAL 3 MONTH) OR
          (e.base LIKE 'sia%' AND e.dt_atend >= ch.mes_alta AND e.dt_atend <= ch.mes_alta + INTERVAL 3 MONTH))) mes_eco,
      bool_or(upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND (
          (e.base='sih_sp' AND e.dt_atend > ch.ep_out AND e.dt_atend <= ch.ep_out + INTERVAL 3 MONTH) OR
          (e.base LIKE 'sia%' AND e.dt_atend >= ch.mes_alta AND e.dt_atend <= ch.mes_alta + INTERVAL 3 MONTH))) eco_pos
    -- SIA tem data no dia 1 do mês: o limite inferior precisa ser o 1º dia do mês da internação
    FROM ch LEFT JOIN ev e ON e.patient_id=ch.patient_id AND e.dt_atend >= date_trunc('month', ch.dt_in)
         AND e.dt_atend <= ch.mes_alta + INTERVAL 4 MONTH
    GROUP BY 1""").df()


def tab12(dd, mcol, ks, rot):
    """dd: não usuários prévios com mes_cardio/mes_eco; mcol: meses até a 1ª dispensação após o mês da alta."""
    dd = dd.copy()
    dd["inv_mes"] = pd.concat([pd.to_datetime(dd.mes_cardio), pd.to_datetime(dd.mes_eco)], axis=1).max(axis=1, skipna=False)
    dd["completa"] = dd.inv_mes.notna()
    ma = pd.to_datetime(dd.mes_alta)
    dd["m_inv"] = (dd.inv_mes.dt.year - ma.dt.year) * 12 + dd.inv_mes.dt.month - ma.dt.month
    out = []
    for sub, s in [("todos", dd), ("≤75", dd[dd.idade <= 75])]:
        for g, gg in [("investigação completa", s[s.completa]), ("sem investigação completa", s[~s.completa])]:
            r = {"coorte": rot, "idade": sub, "grupo": g, "n": sup(len(gg))}
            for k in ks:
                x = int((gg[mcol].notna() & (gg[mcol] <= k)).sum())
                r[f"pct_{k}m_ic95"] = prop_ci(x, len(gg))
                if g == "investigação completa":
                    # só dispensações no mesmo mês ou depois do mês em que a investigação ficou completa
                    y = int((gg[mcol].notna() & (gg[mcol] <= k) & (gg[mcol] >= gg.m_inv)).sum())
                    r[f"pct_{k}m_disp_mesmo_mes_ou_apos_inv"] = prop_ci(y, len(gg))
                    z = int((gg[mcol].notna() & (gg[mcol] <= k) & (gg[mcol] == gg.m_inv)).sum())
                    r[f"n_{k}m_disp_no_mesmo_mes_da_inv"] = sup(z)
            out.append(r)
    # sensibilidade: eco só pós-alta (sem contar o eco da internação)
    dd2 = dd[dd.eco_pos.fillna(False) & dd.mes_cardio.notna()]
    r = {"coorte": rot, "idade": "todos", "grupo": "sens.: cardiologista E eco só pós-alta", "n": sup(len(dd2))}
    for k in ks:
        x = int((dd2[mcol].notna() & (dd2[mcol] <= k)).sum())
        r[f"pct_{k}m_ic95"] = prop_ci(x, len(dd2))
    out.append(r)
    return pd.DataFrame(out)


print("\n== PEDIDO 12")
orig = carrega()
orig["g3"] = grupo(orig, 3)
o_np = orig[~orig.prev_sac][["patient_id", "dt_in", "ep_out", "mes_alta", "idade", "m_sac"]]
fo = inv_flags(o_np)
t12a = tab12(o_np.merge(fo, on="patient_id"), "m_sac", (3, 6, 12), "original 07/2022–09/2024: sacubitril-valsartana")
p_np = d[~d.prev_dapa_i50][["patient_id", "dt_in", "ep_out", "mes_alta", "idade", "m_dapa_i50", "dm_hist"]]
fp = inv_flags(p_np)
pm = p_np.merge(fp, on="patient_id")
t12b = tab12(pm, "m_dapa_i50", (3,), "PCDT 10/2024–09/2025: dapagliflozina CID I50")
t12c = tab12(pm[~pm.dm_hist], "m_dapa_i50", (3,), "PCDT 10/2024–09/2025: dapagliflozina CID I50, sem diabetes")
t12 = pd.concat([t12a, t12b, t12c])
salva_csv(t12, "agente1_12_dispensacao_por_investigacao.csv")
print(t12.to_string(index=False))
