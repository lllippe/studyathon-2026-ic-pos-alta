"""Investigação 003 — checagens agregadas antes da modelagem (só contagens; nada individual).
 - completude do SIH/SIA no fim da série (AIHs distintas e linhas SIA por mês de 2024-2025);
 - códigos SIGTAP candidatos a 'consulta' (0301...) e 'diálise' (sia_at / 0305...).
Uso: python src/ic003_explora.py
"""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")

print("== AIHs distintas por mês de internação (dt_in) e por mês de saída, 2024-01..2025-12")
print(con.execute("""
WITH a AS (SELECT atendimento_id, min(dt_atend) dt_in, max(dt_saida_inter) dt_out FROM ev WHERE base='sih_sp' GROUP BY 1)
SELECT strftime(m, '%Y-%m') mes,
       (SELECT count(*) FROM a WHERE date_trunc('month', dt_in) = m) aih_por_dt_in,
       (SELECT count(*) FROM a WHERE date_trunc('month', dt_out) = m) aih_por_dt_out
FROM (SELECT unnest(generate_series(DATE '2024-01-01', DATE '2025-12-01', INTERVAL 1 MONTH))::DATE m) ORDER BY 1""").df().to_string(index=False))

print("\n== Linhas SIA por competência e base, 2024-07..2025-12")
print(con.execute("""
SELECT strftime(dt_atend, '%Y-%m') mes, count(*) FILTER (WHERE base='sia_bi') n_bi, count(*) FILTER (WHERE base='sia_am') n_am,
       count(*) FILTER (WHERE base='sia_at') n_at, count(*) FILTER (WHERE base='sia_ad') n_ad
FROM ev WHERE base LIKE 'sia%' AND dt_atend >= DATE '2024-07-01' GROUP BY 1 ORDER BY 1""").df().to_string(index=False))

print("\n== Procedimentos 0301* (consultas/atendimentos) por base: top 15 por nº de linhas")
print(con.execute("""
SELECT base, proc_id, any_value(nm_proc_id) nome, count(*) linhas FROM ev WHERE proc_id LIKE '0301%' GROUP BY 1,2
ORDER BY linhas DESC LIMIT 15""").df().to_string(index=False))

print("\n== Subgrupos de procedimento em sia_at (diálise): top 10")
print(con.execute("""
SELECT substr(proc_id,1,6) sub, any_value(nm_subgrupo_proc_id) nome, count(*) linhas FROM ev WHERE base='sia_at' GROUP BY 1
ORDER BY linhas DESC LIMIT 10""").df().to_string(index=False))
print("\n== Linhas com proc 0305* por base")
print(con.execute("SELECT base, count(*) FROM ev WHERE proc_id LIKE '0305%' GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False))
print("\n== Bases e nº de linhas")
print(con.execute("SELECT base, count(*) FROM ev GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False))
