"""Investigação 002 — checagens estruturais da Nexus antes de montar a coorte de IC.
SÓ AGREGADOS (contagens/categorias); células <10 suprimidas. Nunca imprime linhas individuais.

Uso: python src/ic_explora.py
"""
from pathlib import Path

import duckdb

N = Path(__file__).resolve().parents[1] / "dados" / "nexus"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")
SAC = "('0604830017','0604830025','0604830033')"
DAPA = "'0604820011'"


def s(x):
    if x is None:
        return "NA"
    if x == 0:
        return "0"
    return "<10" if x < 10 else f"{x:,}"


def show(title, sql, minn_col=None):
    print(f"\n== {title}")
    rows = con.execute(sql).fetchall()
    cols = [d[0] for d in con.description]
    print("   " + " | ".join(cols))
    for r in rows:
        print("   " + " | ".join(s(v) if isinstance(v, int) else str(v) for v in r))


print("Colunas pacientes:", [c[0] for c in con.execute("DESCRIBE pac").fetchall()])

show("Valores de morte (SIH)", "SELECT morte, count(*) n FROM ev WHERE base='sih_sp' GROUP BY 1 ORDER BY 2 DESC")

con.execute("""CREATE TEMP TABLE aih AS
SELECT atendimento_id, count(DISTINCT patient_id) npat, count(DISTINCT cidpri) ncid,
       count(DISTINCT dt_atend) ndtin, count(DISTINCT dt_saida_inter) ndtout,
       count(DISTINCT val_tot_internacao) nval, count(DISTINCT qt_diarias_uti) nuti,
       count(DISTINCT morte) nmorte, count(DISTINCT nu_idade) nidade,
       max(dt_saida_inter IS NULL)::INT outnull,
       max(CASE WHEN cidpri LIKE 'I50%' THEN 1 ELSE 0 END) anyi50,
       min(CASE WHEN cidpri LIKE 'I50%' THEN 1 ELSE 0 END) alli50
FROM ev WHERE base='sih_sp' GROUP BY 1""")
show("Constância dentro da AIH (nº de AIHs por nº de valores distintos)", """
SELECT count(*) aihs, sum((npat>1)::INT) pac_mult, sum((ncid>1)::INT) cid_mult, sum((ndtin>1)::INT) dtin_mult,
       sum((ndtout>1)::INT) dtout_mult, sum((nval>1)::INT) val_mult, sum((nuti>1)::INT) uti_mult,
       sum((nmorte>1)::INT) morte_mult, sum((nidade>1)::INT) idade_mult, sum(outnull) dtout_nulo,
       sum((anyi50=1 AND alli50=0)::INT) i50_parcial
FROM aih""")

show("nu_idade nas linhas SIH com cidpri I50", """
SELECT CASE WHEN nu_idade=999 THEN '999' WHEN nu_idade>110 THEN '>110' WHEN nu_idade<18 THEN '<18'
            WHEN nu_idade IS NULL THEN 'nulo' ELSE '18-110' END faixa, count(DISTINCT atendimento_id) aihs
FROM ev WHERE base='sih_sp' AND cidpri LIKE 'I50%' GROUP BY 1 ORDER BY 1""")

show("raca_cor (tabela pacientes)", "SELECT raca_cor, count(*) n FROM pac GROUP BY 1 ORDER BY 2 DESC")
show("sexo (tabela pacientes)", "SELECT sexo, count(*) n FROM pac GROUP BY 1 ORDER BY 2 DESC")
show("uf_residencia (pacientes) - nº de categorias", "SELECT count(DISTINCT uf_residencia) n, sum((uf_residencia IS NULL)::INT) nulos FROM pac")

# APAC dos fármacos
show("APAC fármacos: estrutura por atendimento_id", f"""
WITH a AS (SELECT atendimento_id, count(*) nl, count(DISTINCT dt_atend) ndt, count(DISTINCT proc_id) nproc,
           count(DISTINCT vl_apres) nvl, count(DISTINCT patient_id) np
           FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA}) GROUP BY 1)
SELECT count(*) apacs, sum(nl) linhas, sum((nl>1)::INT) apac_multilinha, sum((ndt>1)::INT) apac_multicompetencia,
       sum((nproc>1)::INT) apac_multiproc, sum((nvl>1)::INT) apac_multivalor, sum((np>1)::INT) apac_multipac FROM a""")
show("APAC fármacos: linhas duplicadas exatas em (atendimento_id, dt_atend, proc_id, qt_apres, vl_apres)", f"""
WITH d AS (SELECT atendimento_id, dt_atend, proc_id, qt_apres, vl_apres, count(*) c
           FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA}) GROUP BY ALL)
SELECT count(*) chaves, sum((c>1)::INT) chaves_dup, sum(c-1) linhas_excedentes FROM d""")
show("APAC fármacos: nº de linhas por (atendimento_id, dt_atend, proc_id)", f"""
WITH d AS (SELECT atendimento_id, dt_atend, proc_id, count(*) c, count(DISTINCT vl_apres) nv
           FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA}) GROUP BY ALL)
SELECT 'linhas=' || c linhas_por_chave, count(*) chaves, sum((nv>1)::INT) com_valor_diferente FROM d GROUP BY 1 ORDER BY 1 LIMIT 8""")
show("APAC fármacos: vl_apres convertido (resumo por proc)", f"""
SELECT proc_id, count(*) linhas, sum((TRY_CAST(vl_apres AS DOUBLE) IS NULL)::INT) nao_convertido,
       round(median(TRY_CAST(vl_apres AS DOUBLE)),2) mediana, round(min(TRY_CAST(vl_apres AS DOUBLE)),2) minimo,
       round(quantile_cont(TRY_CAST(vl_apres AS DOUBLE),0.99),2) p99,
       round(median(TRY_CAST(qt_apres AS DOUBLE)),1) qt_mediana
FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA}) GROUP BY 1 ORDER BY 1""")

show("CBO com 'CARDIOL' (todas as bases)", """
SELECT nm_cboprof, base, count(*) registros, count(DISTINCT patient_id) pacientes FROM ev
WHERE upper(nm_cboprof) LIKE '%CARDIOL%' GROUP BY 1,2 ORDER BY 3 DESC""")
show("Procedimentos com 'ECOCARDIOGRAF'", """
SELECT proc_id, nm_proc_id, base, count(*) registros, count(DISTINCT patient_id) pacientes FROM ev
WHERE upper(nm_proc_id) LIKE '%ECOCARDIOGRAF%' GROUP BY 1,2,3 ORDER BY 4 DESC""")
show("nm_estado_instituicao (sia_am fármacos)", f"""
SELECT nm_estado_instituicao, count(*) n FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA})
GROUP BY 1 ORDER BY 2 DESC""")
show("uf_residencia nos eventos (sia_am fármacos)", f"""
SELECT uf_residencia, count(*) n FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA})
GROUP BY 1 ORDER BY 2 DESC""")
show("Preenchimento de municípios (sia_am fármacos)", f"""
SELECT count(*) linhas, sum((nm_municipio_instituicao IS NULL OR nm_municipio_instituicao='')::INT) mun_inst_vazio,
       sum((nm_munpac IS NULL OR nm_munpac='')::INT) munpac_vazio, sum((munpac IS NULL OR munpac='')::INT) cod_munpac_vazio,
       sum((upper(strip_accents(nm_municipio_instituicao))=upper(strip_accents(nm_munpac)))::INT) nome_igual
FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA})""")
show("Datas SIA no dia 1? (sia_am fármacos)", f"""
SELECT 'dia=' || day(dt_atend) dia, count(*) n FROM ev WHERE base='sia_am' AND (proc_id IN {SAC} OR proc_id={DAPA}) GROUP BY 1""")
show("Faixa de datas por base", "SELECT base, min(dt_atend) mn, max(dt_atend) mx, count(*) n FROM ev GROUP BY 1 ORDER BY 1")
