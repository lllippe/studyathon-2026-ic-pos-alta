"""Investigação 002 — pedido 14: eco, BNP/NT-proBNP e cardiologista por janela temporal, na coorte PCDT
(altas 10/2024–09/2025, sem uso prévio de sacubitril nem dapagliflozina I50; n = 7.484, a mesma do pedido 13).
Janelas:
  (a)  durante a internação índice: linhas SIH (cada linha = ato/procedimento da AIH) com dt_atend em [dt_in, ep_out]
  (a') SIA nas competências da internação que antecedem o mês da alta: [mes_in, mes_alta)
  (b)  12 meses antes: SIA competência em [mes_in − 12, mes_in); SIH dt_atend em [dt_in − 12 m, dt_in)
  (c)  até 3 meses após a alta: SIA [mes_alta, mes_alta + 3]; SIH (ep_out, ep_out + 3 m]
  (d)  qualquer uma
Só agregados; células <10 suprimidas; atribuição Nexus.
Uso: python src/ic_janelas.py
"""
import duckdb
import pandas as pd

from ic_comum import DER, ROOT, prop_ci, salva_csv, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
pc = pd.read_parquet(DER / "ic_coorte_pcdt.parquet")
pc = pc[~pc.prev_qualquer][["patient_id", "dt_in", "ep_out", "mes_in", "mes_alta", "m_qualquer", "m_dapa_i50", "m_sac", "dm_hist", "idade"]]
print("Base (sem uso prévio):", sup(len(pc)))
con.register("cc", pc)
con.execute("CREATE TABLE c AS SELECT * FROM cc")

ECO = "upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%'"
BNP = "e.proc_id = '0202010791'"
CAR = "upper(e.nm_cboprof) LIKE '%CARDIOL%'"
JAN = {
    "a": "e.base='sih_sp' AND e.dt_atend >= c.dt_in AND e.dt_atend <= c.ep_out",
    "a2": "e.base LIKE 'sia%' AND e.dt_atend >= c.mes_in AND e.dt_atend < c.mes_alta",
    "b": "((e.base LIKE 'sia%' AND e.dt_atend >= c.mes_in - INTERVAL 12 MONTH AND e.dt_atend < c.mes_in) OR "
         "(e.base='sih_sp' AND e.dt_atend >= c.dt_in - INTERVAL 12 MONTH AND e.dt_atend < c.dt_in))",
    "c": "((e.base LIKE 'sia%' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH) OR "
         "(e.base='sih_sp' AND e.dt_atend > c.ep_out AND e.dt_atend <= c.ep_out + INTERVAL 3 MONTH))",
}
sel = ",\n".join(f"bool_or({X} AND {w}) {nm}_{j}" for nm, X in [("eco", ECO), ("bnp", BNP), ("car", CAR)] for j, w in JAN.items())
f = con.execute(f"""SELECT c.patient_id, {sel} FROM c LEFT JOIN ev e ON e.patient_id = c.patient_id
                    AND e.dt_atend >= least(c.mes_in, c.dt_in) - INTERVAL 12 MONTH
                    AND e.dt_atend <= c.mes_alta + INTERVAL 4 MONTH GROUP BY 1""").df()
d = pc.merge(f, on="patient_id")
for col in f.columns.drop("patient_id"):
    d[col] = d[col].fillna(False).astype(bool)
for nm in ("eco", "bnp", "car"):
    d[f"{nm}_d"] = d[[f"{nm}_{j}" for j in JAN]].any(axis=1)

# checagem estrutural: BNP / eco / CBO cardiologia existem em linhas SIH? (base inteira)
r = con.execute("""SELECT count(*) FILTER (WHERE proc_id='0202010791'),
                          count(*) FILTER (WHERE upper(nm_proc_id) LIKE '%ECOCARDIOGRAF%'),
                          count(*) FILTER (WHERE upper(nm_cboprof) LIKE '%CARDIOL%')
                   FROM ev WHERE base='sih_sp'""").fetchone()
print(f"Linhas SIH (base inteira): BNP={r[0]}, eco={sup(r[1])}, CBO cardiologia={sup(r[2])}")

n = len(d)
rows = []
lab = {"a": "(a) durante a internação índice (SIH)", "a2": "(a') SIA nas competências da internação antes do mês da alta",
       "b": "(b) 12 meses antes da internação (SIA ou SIH)", "c": "(c) até 3 meses após a alta (SIA ou SIH)", "d": "(d) qualquer janela"}
for j in ["a", "a2", "b", "c", "d"]:
    r_ = {"janela": lab[j]}
    for nm, l in [("eco", "ecocardiograma"), ("bnp", "BNP/NT-proBNP"), ("car", "cardiologista (CBO)")]:
        x = int(d[f"{nm}_{j}"].sum())
        r_[f"{l}_n"], r_[f"{l}_pct_ic95"] = sup(x), prop_ci(x, n)
    rows.append(r_)
t1 = pd.DataFrame(rows)
t1.insert(1, "n_base", sup(n))
salva_csv(t1, "agente1_14_exames_por_janela.csv")
print(t1.to_string(index=False))

# 2. dispensação × investigação (qualquer janela)
d["disp"] = d.m_qualquer.notna() & (d.m_qualquer <= 3)
d["inv_d"] = d.car_d & d.eco_d
rows = []
for sub, s in [("todos", d), ("sem diabetes e ≤75", d[(~d.dm_hist) & (d.idade <= 75)])]:
    for g, gg in [("cardiologista E eco (qualquer janela)", s[s.inv_d]), ("sem cardiologista E eco", s[~s.inv_d]),
                  ("cardiologista E eco E BNP (qualquer janela)", s[s.inv_d & s.bnp_d])]:
        x = int(gg.disp.sum())
        rows.append({"subgrupo": sub, "grupo": g, "n": sup(len(gg)), "dispensou_3m_n": sup(x), "dispensou_3m_pct_ic95": prop_ci(x, len(gg))})
t2 = pd.DataFrame(rows)
salva_csv(t2, "agente1_14_dispensacao_por_investigacao_qualquer_janela.csv")
print(t2.to_string(index=False))

dd = d[d.disp]
nd = len(dd)
rows = [{"entre_os_que_dispensaram_em_3m": "total", "n": sup(nd), "pct": "100%"}]
for c_, l in [("~eco_d", "sem eco em janela nenhuma"), ("~bnp_d", "sem BNP em janela nenhuma"),
              ("~car_d", "sem cardiologista em janela nenhuma"), ("~inv_d", "sem cardiologista E eco (qualquer janela)"),
              ("~(eco_d|bnp_d|car_d)", "sem nenhum dos três em janela nenhuma"),
              ("eco_a & ~eco_c", "eco só na internação (não no pós-alta)"), ("~(eco_c & car_c)", "sem cardiologista E eco, ambos só na janela (c) pós-alta")]:
    m ={"~eco_d": ~dd.eco_d, "~bnp_d": ~dd.bnp_d, "~car_d": ~dd.car_d, "~inv_d": ~dd.inv_d,
         "~(eco_d|bnp_d|car_d)": ~(dd.eco_d | dd.bnp_d | dd.car_d), "eco_a & ~eco_c": dd.eco_a & ~dd.eco_c,
         "~(eco_c & car_c)": ~(dd.eco_c & dd.car_c)}[c_]
    x = int(m.sum())
    rows.append({"entre_os_que_dispensaram_em_3m": l, "n": sup(x), "pct": prop_ci(x, nd)})
t3 = pd.DataFrame(rows)
salva_csv(t3, "agente1_14_dispensadores_sem_registro.csv")
print(t3.to_string(index=False))
