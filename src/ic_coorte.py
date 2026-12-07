"""Investigação 002 — constrói a coorte de 1ª internação por IC (I50) na Nexus, a exposição
(APAC de sacubitril-valsartana / dapagliflozina) e os desfechos pós-landmark.

Saídas INTERMEDIÁRIAS de nível individual (NUNCA compartilhar; ficam em dados/nexus/derivados/):
  ic_internacoes.parquet  1 linha por AIH (todas as causas) com id de episódio (transferências encadeadas)
  ic_apac.parquet         dispensações dos fármacos-alvo dos pacientes da coorte (deduplicadas)
  ic_coorte.parquet       1 linha por paciente índice: covariáveis, exposição (janela 3 e 6 meses), desfechos
Saída agregada (pasta da investigação): agente1_1_fluxograma.csv (células <10 suprimidas).
O console mostra SÓ contagens agregadas.

Uso: python src/ic_coorte.py
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N = ROOT / "dados" / "nexus"
DER = N / "derivados"
DER.mkdir(exist_ok=True)
OUT = ROOT / "dados" / "2026-12-05_002_ic-lacuna-acesso-pos-alta"

SAC = "('0604830017','0604830025','0604830033')"
DAPA = "'0604820011'"
ALTA_INI, ALTA_FIM = "2022-07-01", "2024-09-30"
FIM_DADOS = "2025-12-31"

con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")


def s(x):
    return "0" if x == 0 else ("<10" if x < 10 else f"{x:,}")


def q1(sql):
    return con.execute(sql).fetchone()


# ---------------------------------------------------------------- internações distintas + episódios
con.execute("""
CREATE TABLE inter0 AS
SELECT atendimento_id, any_value(patient_id) patient_id, min(dt_atend) dt_in, max(dt_saida_inter) dt_out,
       any_value(cidpri) cid, bool_or(morte = 'Com óbito') obito, any_value(nu_idade) idade,
       max(qt_diarias) diarias, max(qt_diarias_uti) uti, max(val_tot_internacao) val,
       any_value(uf_residencia) uf, any_value(munpac) munpac
FROM ev WHERE base = 'sih_sp' GROUP BY atendimento_id""")
# episódio: nova internação que começa <= 1 dia após a maior dt_out anterior do paciente = mesmo episódio
con.execute("""
CREATE TABLE inter AS
WITH o AS (
  SELECT *, max(dt_out) OVER (PARTITION BY patient_id ORDER BY dt_in, dt_out, atendimento_id
                              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) prev_out
  FROM inter0),
f AS (SELECT *, CASE WHEN prev_out IS NULL OR dt_in > prev_out + 1 THEN 1 ELSE 0 END newep FROM o)
SELECT * EXCLUDE (prev_out, newep),
       sum(newep) OVER (PARTITION BY patient_id ORDER BY dt_in, dt_out, atendimento_id ROWS UNBOUNDED PRECEDING) ep
FROM f""")
con.execute(f"COPY inter TO '{(DER / 'ic_internacoes.parquet').as_posix()}' (FORMAT parquet)")

flux = []


def add(etapa, n, nota=""):
    flux.append({"etapa": etapa, "n": n, "nota": nota})
    print(f"  {etapa}: {s(n)} {nota}")


print("== Fluxograma")
r = q1("SELECT count(*), count(DISTINCT patient_id) FROM inter")
add("AIHs distintas (todas as causas, 2022-2025)", r[0], f"pacientes={s(r[1])}")
r = q1("SELECT count(*), count(DISTINCT patient_id) FROM inter WHERE cid LIKE 'I50%'")
add("AIHs com cidpri I50* (2022-2025)", r[0], f"pacientes={s(r[1])}")

con.execute("""
CREATE TABLE idx0 AS
WITH ic AS (SELECT * FROM inter WHERE cid LIKE 'I50%'),
cand AS (SELECT *, row_number() OVER (PARTITION BY patient_id ORDER BY dt_in, dt_out, atendimento_id) rn
         FROM ic WHERE dt_in >= DATE '2022-07-01')
SELECT c.* EXCLUDE (rn),
       EXISTS (SELECT 1 FROM ic WHERE ic.patient_id = c.patient_id AND ic.dt_in < c.dt_in
               AND ic.dt_in >= c.dt_in - INTERVAL 6 MONTH) washout_falha
FROM cand c WHERE rn = 1""")
add("Pacientes com 1ª AIH I50 com dt_in >= 2022-07-01 (candidata a índice)", q1("SELECT count(*) FROM idx0")[0])
add("  excluídos: AIH I50 nos 6 meses anteriores", q1("SELECT count(*) FROM idx0 WHERE washout_falha")[0])

# episódio do índice (a partir da AIH índice)
con.execute("""
CREATE TABLE idx1 AS
SELECT i.patient_id, i.atendimento_id, i.dt_in, i.dt_out dt_out_aih, i.cid, i.obito obito_aih, i.idade, i.uf, i.munpac,
       max(e.dt_out) ep_out, bool_or(e.obito) ep_obito, count(*) n_aih_ep,
       sum(e.diarias) ep_diarias, sum(e.uti) ep_uti, sum(e.val) ep_val, min(i.ep) ep
FROM idx0 i JOIN inter e ON e.patient_id = i.patient_id AND e.ep = i.ep AND e.dt_in >= i.dt_in
WHERE NOT i.washout_falha
GROUP BY ALL""")
r = q1("""SELECT count(*), sum(obito_aih::INT), sum((ep_obito AND NOT obito_aih)::INT),
          sum((n_aih_ep > 1)::INT), sum((ep_out > dt_out_aih)::INT) FROM idx1""")
add("Após washout", r[0])
add("  episódios índice com transferência/continuação encadeada (<=1 dia)", r[3],
    f"(alta do episódio posterior à da AIH índice: {s(r[4])})")
add("  excluídos: óbito na AIH índice", r[1])
add("  excluídos: óbito em AIH encadeada ao índice (transferência)", r[2])
con.execute("DELETE FROM idx1 WHERE ep_obito")
add("Alta viva", q1("SELECT count(*) FROM idx1")[0])
r = q1(f"SELECT sum((ep_out < DATE '{ALTA_INI}')::INT), sum((ep_out > DATE '{ALTA_FIM}')::INT) FROM idx1")
add(f"  excluídos: alta após {ALTA_FIM}", r[1], f"(antes de {ALTA_INI}: {s(r[0])})")
con.execute(f"DELETE FROM idx1 WHERE ep_out < DATE '{ALTA_INI}' OR ep_out > DATE '{ALTA_FIM}'")
add("Alta no período principal", q1("SELECT count(*) FROM idx1")[0])
r = q1("""SELECT sum((idade IS NULL OR idade = 999 OR idade > 110)::INT), sum((idade < 18)::INT) FROM idx1""")
add("  excluídos: idade inválida (nula, 999 ou >110)", r[0])
add("  excluídos: idade < 18", r[1])
con.execute("DELETE FROM idx1 WHERE idade IS NULL OR idade = 999 OR idade > 110 OR idade < 18")
NCOORTE = q1("SELECT count(*) FROM idx1")[0]
add("COORTE FINAL (pacientes = internações índice)", NCOORTE)

# ---------------------------------------------------------------- APAC dos fármacos (pacientes da coorte)
con.execute(f"""
CREATE TABLE apac_raw AS
SELECT e.patient_id, e.atendimento_id, e.dt_atend, e.proc_id,
       CASE WHEN e.proc_id IN {SAC} THEN 'SAC' ELSE 'DAPA' END farm,
       round(TRY_CAST(e.vl_apres AS DOUBLE), 2) vl, TRY_CAST(e.qt_apres AS DOUBLE) qt, e.cidpri,
       e.munpac, e.nm_munpac, e.uf_residencia, e.coduni, e.nm_municipio_instituicao, e.nm_estado_instituicao
FROM ev e SEMI JOIN idx1 USING (patient_id)
WHERE e.base = 'sia_am' AND (e.proc_id IN {SAC} OR (e.proc_id = {DAPA} AND e.cidpri LIKE 'I50%'))""")
con.execute("""CREATE TABLE apac AS SELECT * FROM apac_raw
               QUALIFY row_number() OVER (PARTITION BY atendimento_id, dt_atend, proc_id ORDER BY vl) = 1""")
r = q1("SELECT (SELECT count(*) FROM apac_raw), (SELECT count(*) FROM apac)")
print(f"\n== APAC fármacos (coorte): linhas={s(r[0])}, após remover duplicatas exatas (atendimento_id, competência, proc)={s(r[1])}")
con.execute(f"COPY apac TO '{(DER / 'ic_apac.parquet').as_posix()}' (FORMAT parquet)")

# ---------------------------------------------------------------- tabela da coorte
con.execute("""
CREATE TABLE c0 AS
SELECT i.*, date_trunc('month', i.dt_in)::DATE mes_in, date_trunc('month', i.ep_out)::DATE mes_alta,
       p.sexo, p.raca_cor, p.uf_residencia uf_pac,
       -- critério de entrada da Nexus (>=2 registros cardiometabólicos separados por >=3 meses) já satisfeito
       -- por registro anterior ao índice => inclusão não depende de sobreviver/ter contato depois
       (p.dt_primeiro_evento_cardiometabolico <= i.dt_in - INTERVAL 3 MONTH) incl_pelo_passado, p.n_grupos_cardiometabolicos_distintos_antes_2022 n_grupos_antes22,
       p.teve_e10_e14, p.teve_e65_e68, p.teve_k760, p.teve_k758, p.teve_e282, p.teve_i00_i02, p.teve_i05_i09,
       p.teve_i10_i15, p.teve_i20_i25, p.teve_i30_i52, p.teve_i60_i69, p.teve_i70_i79, p.teve_i80_i89, p.teve_i95_i99
FROM idx1 i JOIN pac p USING (patient_id)""")

# exposição: prévio = competência em [mês(dt_in)-6, mês(alta)-1]; pós = 1ª competência >= mês(alta)
con.execute("""
CREATE TABLE expo AS
SELECT c.patient_id,
  bool_or(a.dt_atend >= c.mes_in - INTERVAL 6 MONTH AND a.dt_atend < c.mes_alta) prev_any,
  bool_or(a.farm='SAC'  AND a.dt_atend >= c.mes_in - INTERVAL 6 MONTH AND a.dt_atend < c.mes_alta) prev_sac,
  bool_or(a.farm='DAPA' AND a.dt_atend >= c.mes_in - INTERVAL 6 MONTH AND a.dt_atend < c.mes_alta) prev_dapa,
  min(a.dt_atend) FILTER (WHERE a.dt_atend >= c.mes_alta) first_any,
  min(a.dt_atend) FILTER (WHERE a.farm='SAC'  AND a.dt_atend >= c.mes_alta) first_sac,
  min(a.dt_atend) FILTER (WHERE a.farm='DAPA' AND a.dt_atend >= c.mes_alta) first_dapa
FROM c0 c LEFT JOIN apac a USING (patient_id) GROUP BY 1""")
con.execute("""
CREATE TABLE c1 AS
SELECT c.*, coalesce(x.prev_any,false) prev_any, coalesce(x.prev_sac,false) prev_sac, coalesce(x.prev_dapa,false) prev_dapa,
       x.first_any, x.first_sac, x.first_dapa,
       datediff('month', c.mes_alta, x.first_any) m_any, datediff('month', c.mes_alta, x.first_sac) m_sac,
       datediff('month', c.mes_alta, x.first_dapa) m_dapa
FROM c0 c LEFT JOIN expo x USING (patient_id)""")

# covariáveis de histórico: AIHs nos 12 meses anteriores ao início do índice (fora do episódio índice)
con.execute("""
CREATE TABLE c2 AS
SELECT c.*,
  (SELECT count(*) FROM inter e WHERE e.patient_id=c.patient_id AND e.dt_in < c.dt_in AND e.ep <> c.ep
          AND e.dt_in >= c.dt_in - INTERVAL 12 MONTH) n_int_12m_prev,
  (c.dt_in - INTERVAL 12 MONTH >= DATE '2022-01-01') lookback12_completo,
  -- reinternação sem landmark (após a alta do episódio índice; transferências já encadeadas)
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.dt_in > c.ep_out AND e.dt_in <= c.ep_out + 30) r30_any,
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.dt_in > c.ep_out AND e.dt_in <= c.ep_out + 90) r90_any,
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.cid LIKE 'I50%' AND e.dt_in > c.ep_out AND e.dt_in <= c.ep_out + 30) r30_ic,
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.cid LIKE 'I50%' AND e.dt_in > c.ep_out AND e.dt_in <= c.ep_out + 90) r90_ic,
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.obito AND e.dt_out > c.ep_out AND e.dt_out <= c.ep_out + 30) ob30,
  EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=c.patient_id AND e.obito AND e.dt_out > c.ep_out AND e.dt_out <= c.ep_out + 90) ob90
FROM c1 c""")


def desfechos(W):
    """Landmark = 1º dia do mês (alta + W + 1): fim da janela de exposição de W meses."""
    con.execute(f"""
    CREATE TABLE d{W} AS
    WITH b AS (SELECT patient_id, ep_out, mes_alta, (mes_alta + INTERVAL {W + 1} MONTH)::DATE L FROM c2),
    w AS (SELECT b.*, (L + INTERVAL 12 MONTH)::DATE L12,
                 least((L + INTERVAL 12 MONTH)::DATE - 1, DATE '{FIM_DADOS}') fim FROM b)
    SELECT w.patient_id, w.L L{W}, w.fim fim{W},
      (SELECT min(e.dt_out) FROM inter e WHERE e.patient_id=w.patient_id AND e.obito AND e.dt_out < w.L) ob_pre{W},
      EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in < w.L AND e.dt_out >= w.L) internado_L{W},
      EXISTS (SELECT 1 FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in > w.ep_out AND e.dt_in < w.L) reint_pre{W},
      (SELECT min(e.dt_in) FROM inter e WHERE e.patient_id=w.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= w.L AND e.dt_in <= w.fim) t_ic{W},
      (SELECT min(e.dt_in) FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in >= w.L AND e.dt_in <= w.fim) t_any{W},
      (SELECT min(e.dt_out) FROM inter e WHERE e.patient_id=w.patient_id AND e.obito AND e.dt_out >= w.L AND e.dt_out <= w.fim) t_ob{W},
      (SELECT count(*) FROM inter e WHERE e.patient_id=w.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= w.L AND e.dt_in < w.L12) n_ic{W},
      (SELECT count(*) FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in >= w.L AND e.dt_in < w.L12) n_any{W},
      (SELECT coalesce(sum(e.uti),0) FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in >= w.L AND e.dt_in < w.L12) uti{W},
      (SELECT coalesce(sum(e.uti),0) FROM inter e WHERE e.patient_id=w.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= w.L AND e.dt_in < w.L12) uti_ic{W},
      (SELECT coalesce(sum(e.val),0) FROM inter e WHERE e.patient_id=w.patient_id AND e.cid LIKE 'I50%' AND e.dt_in >= w.L AND e.dt_in < w.L12) val_ic{W},
      (SELECT coalesce(sum(e.val),0) FROM inter e WHERE e.patient_id=w.patient_id AND e.dt_in >= w.L AND e.dt_in < w.L12) val_any{W},
      (SELECT coalesce(sum(a.vl),0) FROM apac a WHERE a.patient_id=w.patient_id AND a.farm='SAC' AND a.dt_atend >= w.L AND a.dt_atend < w.L12) apac_sac_vl{W},
      (SELECT coalesce(sum(a.vl),0) FROM apac a WHERE a.patient_id=w.patient_id AND a.farm='DAPA' AND a.dt_atend >= w.L AND a.dt_atend < w.L12) apac_dapa_vl{W},
      (SELECT count(*) FROM apac a WHERE a.patient_id=w.patient_id AND a.farm='SAC' AND a.dt_atend >= w.L AND a.dt_atend < w.L12) apac_sac_n{W},
      (SELECT count(*) FROM apac a WHERE a.patient_id=w.patient_id AND a.farm='DAPA' AND a.dt_atend >= w.L AND a.dt_atend < w.L12) apac_dapa_n{W}
    FROM w""")


for W in (3, 6):
    desfechos(W)

df = con.execute("SELECT * FROM c2 JOIN d3 USING (patient_id) JOIN d6 USING (patient_id)").df()
assert len(df) == NCOORTE and df.patient_id.is_unique
df.to_parquet(DER / "ic_coorte.parquet", index=False)
print(f"\n== ic_coorte.parquet gravado: {s(len(df))} pacientes; colunas={len(df.columns)}")

fx = pd.DataFrame(flux)
fx["n"] = fx["n"].map(s)
from ic_comum import salva_csv  # noqa: E402

salva_csv(fx, "agente1_1_fluxograma.csv")
print("Fluxograma gravado em", OUT / "agente1_1_fluxograma.csv")
