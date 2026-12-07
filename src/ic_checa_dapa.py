"""Investigação 002 — checagem agregada: série temporal das APACs de dapagliflozina com CID I50 (base inteira)
e dispensação de dapagliflozina por qualquer CID na coorte de IC. Só agregados; células <10 suprimidas.
Uso: python src/ic_checa_dapa.py
"""
import duckdb

from ic_comum import DER, ROOT, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")

print("== APAC dapagliflozina (0604820011) por semestre de competência: CID I50 x outros (base inteira)")
for r in con.execute("""
SELECT year(dt_atend) || '-S' || (CASE WHEN month(dt_atend)<=6 THEN 1 ELSE 2 END) sem,
       count(DISTINCT patient_id) FILTER (WHERE cidpri LIKE 'I50%') pac_i50,
       count(DISTINCT patient_id) FILTER (WHERE cidpri NOT LIKE 'I50%' OR cidpri IS NULL) pac_outros
FROM ev WHERE base='sia_am' AND proc_id='0604820011' GROUP BY 1 ORDER BY 1""").fetchall():
    print(f"  {r[0]}: pacientes CID I50={sup(r[1])} | outros CIDs={sup(r[2])}")

print("\n== Sacubitril-valsartana por semestre (pacientes distintos, base inteira)")
for r in con.execute("""
SELECT year(dt_atend) || '-S' || (CASE WHEN month(dt_atend)<=6 THEN 1 ELSE 2 END) sem, count(DISTINCT patient_id)
FROM ev WHERE base='sia_am' AND proc_id IN ('0604830017','0604830025','0604830033') GROUP BY 1 ORDER BY 1""").fetchall():
    print(f"  {r[0]}: {sup(r[1])}")

c = f"read_parquet('{(DER / 'ic_coorte.parquet').as_posix()}')"
print("\n== Coorte: dapagliflozina com QUALQUER CID entre o mês da alta e alta+3 (não usuários prévios dos 2 fármacos-alvo)")
r = con.execute(f"""
WITH c AS (SELECT patient_id, mes_alta FROM {c} WHERE NOT prev_any)
SELECT count(DISTINCT c.patient_id),
       count(DISTINCT c.patient_id) FILTER (WHERE e.cidpri LIKE 'E1%'),
       (SELECT count(*) FROM c)
FROM c JOIN ev e ON e.patient_id=c.patient_id AND e.base='sia_am' AND e.proc_id='0604820011'
 AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH""").fetchone()
print(f"  com dapagliflozina (qualquer CID): {sup(r[0])} de {sup(r[2])}; com CID E10-E14: {sup(r[1])}")
