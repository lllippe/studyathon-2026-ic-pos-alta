"""Checagem de viabilidade do candidato G1 (IC: reinternação + terapia pós-alta) na base Nexus.
Só contagens agregadas; células <10 suprimidas.

Uso: python src/viabilidade_g1.py
"""
from pathlib import Path

import duckdb

N = Path(__file__).resolve().parents[1] / "dados" / "nexus"
ev = f"read_parquet('{N.as_posix()}/eventos_*.parquet')"
con = duckdb.connect()


def sup(x):
    return "<10" if x is not None and x < 10 else f"{x:,}"


print("== Internações (SIH) com CID principal I50 (IC), por ano de internação")
for ano, n_int, n_pac in con.execute(f"""
    SELECT year(dt_atend) ano, count(DISTINCT atendimento_id), count(DISTINCT patient_id)
    FROM {ev} WHERE base='sih_sp' AND cidpri LIKE 'I50%' GROUP BY 1 ORDER BY 1""").fetchall():
    print(f"  {ano}: internações={sup(n_int)} pacientes={sup(n_pac)}")

print("\n== Procedimentos de APAC-medicamentos (sia_am) cujo nome contém os fármacos-alvo")
for termo in ["SACUBITRIL", "DAPAGLIFLOZINA", "ATORVASTATINA", "EMPAGLIFLOZINA"]:
    rows = con.execute(f"""
        SELECT proc_id, nm_proc_id, count(*) reg, count(DISTINCT patient_id) pac
        FROM {ev} WHERE base='sia_am' AND upper(nm_proc_id) LIKE '%{termo}%'
        GROUP BY 1,2 ORDER BY reg DESC""").fetchall()
    print(f"  [{termo}] {'NÃO ENCONTRADO' if not rows else ''}")
    for p, nm, reg, pac in rows:
        print(f"    {p} | {nm} | registros={sup(reg)} pacientes={sup(pac)}")

print("\n== CID principal das APACs de sacubitril e dapagliflozina (top 8)")
for termo in ["SACUBITRIL", "DAPAGLIFLOZINA"]:
    rows = con.execute(f"""
        SELECT cidpri, count(DISTINCT patient_id) pac FROM {ev}
        WHERE base='sia_am' AND upper(nm_proc_id) LIKE '%{termo}%'
        GROUP BY 1 ORDER BY pac DESC LIMIT 8""").fetchall()
    print(f"  [{termo}] " + ", ".join(f"{c}:{sup(p)}" for c, p in rows))

print("\n== Pacientes com internação por I50 que tiveram APAC de sacubitril OU dapagliflozina em algum momento")
r = con.execute(f"""
    WITH ic AS (SELECT DISTINCT patient_id FROM {ev} WHERE base='sih_sp' AND cidpri LIKE 'I50%'),
         med AS (SELECT DISTINCT patient_id FROM {ev} WHERE base='sia_am'
                 AND (upper(nm_proc_id) LIKE '%SACUBITRIL%' OR upper(nm_proc_id) LIKE '%DAPAGLIFLOZINA%'))
    SELECT (SELECT count(*) FROM ic), (SELECT count(*) FROM ic JOIN med USING(patient_id))""").fetchone()
print(f"  internados por IC: {sup(r[0])} | destes com APAC dos fármacos: {sup(r[1])}")
