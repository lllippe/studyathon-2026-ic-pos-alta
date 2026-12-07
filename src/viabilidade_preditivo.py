"""Viabilidade de modelos preditivos (IC) na Nexus — só contagens agregadas (células <10 suprimidas).

Modelo A: 1ª internação por IC. Preditores em 2022; desfecho = 1ª internação I50 em 2023-2024,
          entre pacientes SEM internação I50 em 2022.
Modelo B: após 1ª internação por IC (alta viva 07/2022-12/2024, sem I50 nos 6 meses anteriores),
          desfecho = reinternação por IC (I50) ou óbito hospitalar (qualquer causa) em 12 meses;
          também reinternação por qualquer causa em 30 dias.
Uso: python src/viabilidade_preditivo.py
"""
from pathlib import Path

import duckdb

N = Path(__file__).resolve().parents[1] / "dados" / "nexus"
con = duckdb.connect()
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")


def s(x):
    return "<10" if x is not None and x < 10 else f"{x:,}"


# internações distintas (1 linha por AIH)
con.execute("""
CREATE TEMP TABLE inter AS
SELECT patient_id, atendimento_id, min(dt_atend) dt_in, max(dt_saida_inter) dt_out,
       any_value(cidpri) cid, max(morte='Com óbito') obito
FROM ev WHERE base='sih_sp' GROUP BY 1,2""")

print("== Base geral")
print("  pacientes na coorte:", s(con.execute("SELECT count(*) FROM pac").fetchone()[0]))
print("  internações distintas (todas as causas):", s(con.execute("SELECT count(*) FROM inter").fetchone()[0]))

# ---------------- Modelo A
a = con.execute("""
WITH ic22 AS (SELECT DISTINCT patient_id FROM inter WHERE cid LIKE 'I50%' AND year(dt_in)=2022),
     ativos22 AS (SELECT DISTINCT patient_id FROM ev WHERE year(dt_atend)=2022),
     elig AS (SELECT patient_id FROM ativos22 WHERE patient_id NOT IN (SELECT patient_id FROM ic22)),
     y AS (SELECT DISTINCT patient_id FROM inter WHERE cid LIKE 'I50%' AND year(dt_in) IN (2023,2024))
SELECT count(*), count(y.patient_id) FROM elig LEFT JOIN y USING(patient_id)""").fetchone()
print(f"\n== Modelo A (1ª internação por IC)\n  elegíveis (com registro em 2022, sem internação I50 em 2022): {s(a[0])}"
      f"\n  eventos (internação I50 em 2023-2024): {s(a[1])} ({a[1]/a[0]:.1%})")

# ---------------- Modelo B
con.execute("""
CREATE TEMP TABLE idx AS
WITH ic AS (SELECT * FROM inter WHERE cid LIKE 'I50%'),
     prim AS (SELECT *, row_number() OVER (PARTITION BY patient_id ORDER BY dt_in) rn FROM ic
              WHERE dt_in >= DATE '2022-07-01')
SELECT p.* FROM prim p WHERE rn=1 AND NOT obito AND dt_out <= DATE '2024-12-31'
  AND NOT EXISTS (SELECT 1 FROM ic WHERE ic.patient_id=p.patient_id
                  AND ic.dt_in < p.dt_in AND ic.dt_in >= p.dt_in - INTERVAL 6 MONTH)""")
b = con.execute("""
SELECT count(*),
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM inter j WHERE j.patient_id=i.patient_id AND j.dt_in>i.dt_out
        AND j.dt_in<=i.dt_out+INTERVAL 12 MONTH AND (j.cid LIKE 'I50%' OR j.obito))),
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM inter j WHERE j.patient_id=i.patient_id AND j.dt_in>i.dt_out
        AND j.dt_in<=i.dt_out+INTERVAL 30 DAY)),
  count(*) FILTER (WHERE EXISTS (SELECT 1 FROM inter j WHERE j.patient_id=i.patient_id AND j.dt_in>i.dt_out
        AND j.dt_in<=i.dt_out+INTERVAL 12 MONTH AND j.obito))
FROM idx i""").fetchone()
print(f"\n== Modelo B (após 1ª internação por IC; alta viva 07/2022–12/2024)\n  internações índice: {s(b[0])}"
      f"\n  reinternação IC ou óbito hospitalar em 12m: {s(b[1])} ({b[1]/b[0]:.1%})"
      f"\n  reinternação qualquer causa em 30d: {s(b[2])} ({b[2]/b[0]:.1%})"
      f"\n  óbito hospitalar em 12m: {s(b[3])} ({b[3]/b[0]:.1%})")

# ---------------- Disponibilidade de preditores (entre pacientes índice do Modelo B)
print("\n== Preditores disponíveis (pacientes índice do Modelo B)")
q = {
    "com peso/altura (SIA-AM) antes da internação": """SELECT count(DISTINCT i.patient_id) FROM idx i JOIN read_parquet('{n}/peso_altura.parquet') w
         ON w.patient_id=i.patient_id AND w.competencia<=i.dt_in""",
    "com diálise (sia_at) antes da internação": "SELECT count(DISTINCT i.patient_id) FROM idx i JOIN ev e ON e.patient_id=i.patient_id AND e.base='sia_at' AND e.dt_atend<=i.dt_in",
    "com APAC sacubitril/dapagliflozina antes da internação": """SELECT count(DISTINCT i.patient_id) FROM idx i JOIN ev e ON e.patient_id=i.patient_id AND e.base='sia_am'
         AND e.dt_atend<=i.dt_in AND e.proc_id IN ('0604830017','0604830025','0604830033','0604820011')""",
    "com algum BPA-I (sia_bi) nos 12m antes": "SELECT count(DISTINCT i.patient_id) FROM idx i JOIN ev e ON e.patient_id=i.patient_id AND e.base='sia_bi' AND e.dt_atend BETWEEN i.dt_in-INTERVAL 12 MONTH AND i.dt_in",
    "com diária de UTI na internação índice": "SELECT count(DISTINCT i.patient_id) FROM idx i JOIN ev e ON e.atendimento_id=i.atendimento_id AND e.qt_diarias_uti>0",
}
tot = b[0]
for k, sql in q.items():
    n = con.execute(sql.format(n=N.as_posix())).fetchone()[0]
    print(f"  {k}: {s(n)} ({n/tot:.1%})")
r = con.execute("""SELECT count(*) FILTER (WHERE p.raca_cor IS NULL OR upper(p.raca_cor) LIKE '%IGNOR%' OR upper(p.raca_cor) LIKE '%SEM INFO%'), count(*)
                   FROM idx i JOIN pac p USING(patient_id)""").fetchone()
print(f"  raça/cor ausente ou ignorada: {s(r[0])} ({r[0]/r[1]:.1%})")
