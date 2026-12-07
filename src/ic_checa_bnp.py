"""Investigação 002 — pedido 13.1: procura procedimentos SIGTAP de BNP/NT-proBNP na Nexus (nome contendo
'NATRIUR' ou 'BNP'), em proc_id e sp_procrea, com contagens por base e ano. Só agregados; células <10 suprimidas.
Uso: python src/ic_checa_bnp.py
"""
import duckdb

from ic_comum import ROOT, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
print("== proc_id com nome contendo NATRIUR ou BNP")
rows = con.execute("""
SELECT proc_id, nm_proc_id, base, year(dt_atend) ano, count(*) reg, count(DISTINCT patient_id) pac FROM ev
WHERE upper(nm_proc_id) LIKE '%NATRIUR%' OR regexp_matches(upper(nm_proc_id), '(^|[^A-Z])(NT-?PRO-?)?BNP([^A-Z]|$)')
GROUP BY ALL ORDER BY 1,3,4""").fetchall()
print("  NÃO ENCONTRADO" if not rows else "")
for r in rows:
    print(f"  {r[0]} | {r[1]} | {r[2]} | {r[3]} | registros={sup(r[4])} pacientes={sup(r[5])}")
print("== sp_procrea (procedimento principal da AIH) com NATRIUR ou BNP")
rows = con.execute("""SELECT sp_procrea, nm_sp_procrea, count(DISTINCT atendimento_id) FROM ev
WHERE upper(nm_sp_procrea) LIKE '%NATRIUR%' OR upper(nm_sp_procrea) LIKE '%BNP%' GROUP BY ALL""").fetchall()
print("  NÃO ENCONTRADO" if not rows else "")
for r in rows:
    print(f"  {r[0]} | {r[1]} | AIHs={sup(r[2])}")
print("== Código SIGTAP 0202010791 (consulta por código, se existir)")
for r in con.execute("SELECT proc_id, any_value(nm_proc_id), count(*) FROM ev WHERE proc_id LIKE '02020107%' GROUP BY 1 ORDER BY 1").fetchall():
    print(f"  {r[0]} | {r[1]} | registros={sup(r[2])}")
