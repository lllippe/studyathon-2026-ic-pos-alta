"""Investigação 002 — checagem agregada da completude dos últimos meses (2024-07 a 2025-12):
pacientes distintos por competência em sia_am (dapagliflozina I50, dapagliflozina qualquer CID, sacubitril)
e AIHs distintas por mês de internação/saída no SIH. Só agregados.
Uso: python src/ic_checa_fim_dados.py
"""
import duckdb

from ic_comum import ROOT, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
rows = con.execute("""
SELECT strftime(dt_atend, '%Y-%m') mes,
  count(DISTINCT patient_id) FILTER (WHERE base='sia_am' AND proc_id='0604820011' AND cidpri LIKE 'I50%') dapa_i50,
  count(DISTINCT patient_id) FILTER (WHERE base='sia_am' AND proc_id='0604820011') dapa_qq,
  count(DISTINCT patient_id) FILTER (WHERE base='sia_am' AND proc_id IN ('0604830017','0604830025','0604830033')) sac,
  count(DISTINCT patient_id) FILTER (WHERE base='sia_bi') bpa,
  count(DISTINCT atendimento_id) FILTER (WHERE base='sih_sp') aih_in
FROM ev WHERE dt_atend >= DATE '2024-07-01' GROUP BY 1 ORDER BY 1""").fetchall()
print("mes | pac dapa I50 | pac dapa qq CID | pac sacubitril | pac BPA-I | AIHs (mês de internação)")
for r in rows:
    print(" | ".join([r[0]] + [sup(v) for v in r[1:]]))
r = con.execute("SELECT max(dt_saida_inter), max(dt_atend) FILTER (WHERE base='sia_am') FROM ev").fetchone()
print("máx dt_saida_inter:", r[0], "| máx competência sia_am:", r[1])
