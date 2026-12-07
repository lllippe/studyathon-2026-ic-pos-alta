"""Investigação 003 — coorte de predição (1ª internação por IC, alta 07/2022–12/2024), preditores conhecidos
ATÉ A ALTA (sem vazamento), desfechos a partir da alta (sem landmark) e variáveis de "censura silenciosa".

Mesma definição de índice da 002 (src/ic_coorte.py): 1ª AIH I50* com dt_in >= 2022-07-01, washout de 6 meses
sem AIH I50, transferências encadeadas (<=1 dia) fundidas em episódio, alta viva do episódio, idade 18–110.
Única diferença: alta até 2024-12-31 (na 002, até 2024-09-30). Reaproveita dados/nexus/derivados/ic_internacoes.parquet.

Janela de preditores (fixa, completa para todos porque dt_in >= 2022-07-01 e a base começa em 2022-01):
  SIH: AIHs com dt_in em [dt_in_idx − 6 m, dt_in_idx) fora do episódio índice, + o próprio episódio índice
  SIA: competências em [mês(dt_in_idx) − 6 m, mês(alta) − 1 m]  (estritamente antes do mês da alta)
Versão 12 m (lookback truncado em 2022-01 para índices de 2022) gravada para sensibilidade.

Saída INDIVIDUAL (NUNCA compartilhar): dados/nexus/derivados/ic003_coorte.parquet
Saída agregada: dados/2026-12-05_003_ic-modelo-priorizacao/agente1_2_fluxograma.csv
Console: só contagens agregadas.
Uso: python src/ic003_coorte.py
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N = ROOT / "dados" / "nexus"
DER = N / "derivados"
OUT = ROOT / "dados" / "2026-12-05_003_ic-modelo-priorizacao"
SAC = "('0604830017','0604830025','0604830033')"
DAPA = "'0604820011'"
ALTA_INI, ALTA_FIM, FIM_DADOS = "2022-07-01", "2024-12-31", "2025-12-31"
GRUPOS = {"E10-E14": "dm", "E65-E68": "obes", "I10-I15": "has", "I20-I25": "dic", "I60-I69": "avc", "I70-I79": "art",
          "I80-I89": "ven", "I05-I09": "reum", "I95-I99": "outcv", "I00-I02": "febre_reum", "K76.0": "k760",
          "K75.8": "k758", "E28.2": "e282", "I30-I52": "i30_i52"}

con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")
con.execute(f"CREATE TABLE inter AS SELECT * FROM read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}')")


def s(x):
    return "0" if x == 0 else ("<10" if x < 10 else f"{x:,}".replace(",", "."))


def q1(sql):
    return con.execute(sql).fetchone()


flux = []


def add(etapa, n, nota=""):
    flux.append({"etapa": etapa, "n": s(n), "nota": nota})
    print(f"  {etapa}: {s(n)} {nota}")


# ------------------------------------------------------------ índice (idêntico à 002, alta até 2024-12-31)
con.execute("""
CREATE TABLE idx0 AS
WITH ic AS (SELECT * FROM inter WHERE cid LIKE 'I50%'),
cand AS (SELECT *, row_number() OVER (PARTITION BY patient_id ORDER BY dt_in, dt_out, atendimento_id) rn
         FROM ic WHERE dt_in >= DATE '2022-07-01')
SELECT c.* EXCLUDE (rn),
       EXISTS (SELECT 1 FROM ic WHERE ic.patient_id = c.patient_id AND ic.dt_in < c.dt_in
               AND ic.dt_in >= c.dt_in - INTERVAL 6 MONTH) washout_falha
FROM cand c WHERE rn = 1""")
print("== Fluxograma 003")
add("Pacientes com 1ª AIH I50 com dt_in >= 2022-07-01", q1("SELECT count(*) FROM idx0")[0])
add("  excluídos: AIH I50 nos 6 meses anteriores (washout)", q1("SELECT count(*) FROM idx0 WHERE washout_falha")[0])
con.execute("""
CREATE TABLE idx1 AS
SELECT i.patient_id, i.atendimento_id, i.dt_in, i.dt_out dt_out_aih, i.cid, i.obito obito_aih, i.idade, i.uf,
       max(e.dt_out) ep_out, bool_or(e.obito) ep_obito, count(*) n_aih_ep,
       sum(e.diarias) ep_diarias, sum(e.uti) ep_uti, sum(e.val) ep_val, min(i.ep) ep
FROM idx0 i JOIN inter e ON e.patient_id = i.patient_id AND e.ep = i.ep AND e.dt_in >= i.dt_in
WHERE NOT i.washout_falha GROUP BY ALL""")
r = q1("SELECT count(*), sum(obito_aih::INT), sum((ep_obito AND NOT obito_aih)::INT) FROM idx1")
add("Após washout", r[0])
add("  excluídos: óbito na AIH índice", r[1])
add("  excluídos: óbito em AIH encadeada (transferência)", r[2])
con.execute("DELETE FROM idx1 WHERE ep_obito")
add("Alta viva", q1("SELECT count(*) FROM idx1")[0])
add(f"  excluídos: alta após {ALTA_FIM}", q1(f"SELECT count(*) FROM idx1 WHERE ep_out > DATE '{ALTA_FIM}'")[0])
con.execute(f"DELETE FROM idx1 WHERE ep_out < DATE '{ALTA_INI}' OR ep_out > DATE '{ALTA_FIM}'")
add("  excluídos: idade inválida/ <18", q1("SELECT count(*) FROM idx1 WHERE idade IS NULL OR idade=999 OR idade>110 OR idade<18")[0])
con.execute("DELETE FROM idx1 WHERE idade IS NULL OR idade = 999 OR idade > 110 OR idade < 18")
NC = q1("SELECT count(*) FROM idx1")[0]
add("COORTE 003 (alta 07/2022–12/2024)", NC)
r = q1("""SELECT sum((ep_out <= DATE '2023-12-31')::INT), sum((ep_out >= DATE '2024-01-01')::INT) FROM idx1""")
add("  treino: alta 07/2022–12/2023", r[0])
add("  teste temporal: alta 01–12/2024", r[1])

con.execute("""ALTER TABLE idx1 ADD COLUMN mes_in DATE; ALTER TABLE idx1 ADD COLUMN mes_alta DATE;
UPDATE idx1 SET mes_in = date_trunc('month', dt_in)::DATE, mes_alta = date_trunc('month', ep_out)::DATE""")

# AIHs do episódio índice
con.execute("""CREATE TABLE ep_aih AS SELECT e.atendimento_id, i.patient_id FROM idx1 i JOIN inter e
               ON e.patient_id = i.patient_id AND e.ep = i.ep AND e.dt_in >= i.dt_in""")

# ------------------------------------------------------------ eventos dos pacientes da coorte (colunas mínimas)
con.execute("""
CREATE TABLE evc AS SELECT e.patient_id, e.atendimento_id, e.base, e.dt_atend, e.proc_id, e.cidpri,
       e.grupo_cardiometabolico grp, e.nm_sexo, e.nm_racacor
FROM ev e SEMI JOIN idx1 USING (patient_id)""")
print(f"\n  linhas de eventos dos pacientes da coorte: {s(q1('SELECT count(*) FROM evc')[0])}")

# sexo e raça/cor do registro da AIH índice (conhecidos na alta)
con.execute("""CREATE TABLE demo AS SELECT i.patient_id, mode(e.nm_sexo) sexo_aih, mode(e.nm_racacor) raca_aih
FROM idx1 i JOIN evc e ON e.atendimento_id = i.atendimento_id GROUP BY 1""")


def janela(meses, nome):
    """Indicadores pré-alta com lookback de `meses` (SIA por competência; SIH por dt_in, + episódio índice)."""
    grp_cols = ",\n".join(
        f"bool_or(grp = '{g}') hx{nome}_{v}" for g, v in GRUPOS.items())
    con.execute(f"""
    CREATE TABLE pre{nome} AS
    WITH w AS (
      SELECT e.*, i.dt_in idx_in, i.mes_in, i.mes_alta,
             (e.atendimento_id IN (SELECT atendimento_id FROM ep_aih)) no_ep
      FROM evc e JOIN idx1 i USING (patient_id)
      WHERE (e.base LIKE 'sia%' AND e.dt_atend >= i.mes_in - INTERVAL {meses} MONTH AND e.dt_atend < i.mes_alta)
         OR (e.base = 'sih_sp' AND e.dt_atend >= i.dt_in - INTERVAL {meses} MONTH AND e.dt_atend <= i.ep_out))
    SELECT patient_id,
      {grp_cols},
      bool_or(cidpri LIKE 'N18%' OR cidpri LIKE 'N19%') hx{nome}_drc,
      bool_or(cidpri LIKE 'I48%') hx{nome}_fa,
      bool_or(cidpri LIKE 'J44%') hx{nome}_dpoc,
      bool_or(proc_id LIKE '030501%') hx{nome}_dialise,
      count(DISTINCT dt_atend) FILTER (WHERE base='sia_bi') n{nome}_meses_bpai,
      count(*) FILTER (WHERE base LIKE 'sia%' AND proc_id = '0301010072') n{nome}_consultas,
      bool_or(base='sia_am' AND proc_id IN {SAC}) hx{nome}_sac,
      bool_or(base='sia_am' AND proc_id = {DAPA}) hx{nome}_dapa,
      count(DISTINCT dt_atend) FILTER (WHERE base='sia_am') n{nome}_meses_apac_med,
      bool_or(no_ep AND proc_id LIKE '02050100%') eco_idx
    FROM w GROUP BY 1""")


janela(6, "6")
janela(12, "12")

# AIHs prévias (fora do episódio índice)
con.execute("""
CREATE TABLE aihprev AS
SELECT i.patient_id,
  count(e.atendimento_id) FILTER (WHERE e.dt_in >= i.dt_in - INTERVAL 6 MONTH) n_aih_6m,
  coalesce(sum(e.diarias) FILTER (WHERE e.dt_in >= i.dt_in - INTERVAL 6 MONTH), 0) diarias_aih_6m,
  count(e.atendimento_id) FILTER (WHERE e.dt_in >= i.dt_in - INTERVAL 12 MONTH) n_aih_12m,
  count(e.atendimento_id) FILTER (WHERE e.dt_in >= i.dt_in - INTERVAL 12 MONTH AND e.cid LIKE 'I50%') n_aih_ic_12m
FROM idx1 i LEFT JOIN inter e ON e.patient_id = i.patient_id AND e.dt_in < i.dt_in AND e.ep <> i.ep
GROUP BY 1""")

# exposição (mesma regra da 002): prévio em [mes_in-6, mes_alta-1]; 1ª dispensação >= mes_alta
con.execute(f"""
CREATE TABLE expo AS
SELECT i.patient_id,
  coalesce(bool_or(e.dt_atend >= i.mes_in - INTERVAL 6 MONTH AND e.dt_atend < i.mes_alta), false) prev_any,
  min(e.dt_atend) FILTER (WHERE e.dt_atend >= i.mes_alta) first_any
FROM idx1 i LEFT JOIN evc e ON e.patient_id = i.patient_id AND e.base = 'sia_am'
     AND (e.proc_id IN {SAC} OR (e.proc_id = {DAPA} AND e.cidpri LIKE 'I50%'))
GROUP BY 1""")

# registros após a alta (censura silenciosa): SIH dt_in > alta; SIA competência > mês da alta (estrito)
con.execute(f"""
CREATE TABLE pos AS
SELECT i.patient_id,
  min(e.dt_atend) FILTER (WHERE (e.base='sih_sp' AND e.dt_atend > i.ep_out) OR (e.base LIKE 'sia%' AND e.dt_atend > i.mes_alta)) first_pos,
  min(e.dt_atend) FILTER (WHERE e.base <> 'sia_am' AND ((e.base='sih_sp' AND e.dt_atend > i.ep_out) OR (e.base LIKE 'sia%' AND e.dt_atend > i.mes_alta))) first_pos_sem_am,
  min(e.dt_atend) FILTER (WHERE (e.base='sih_sp' AND e.dt_atend > i.ep_out) OR (e.base LIKE 'sia%' AND e.dt_atend >= i.mes_alta)) first_pos_incl_mes,
  max(e.dt_atend) last_any
FROM idx1 i LEFT JOIN evc e USING (patient_id) GROUP BY 1""")

# desfechos a partir da alta (sem landmark)
con.execute("""
CREATE TABLE desf AS
SELECT i.patient_id,
  min(e.dt_in) FILTER (WHERE e.cid LIKE 'I50%' AND e.dt_in > i.ep_out) t_reint_ic,
  min(e.dt_in) FILTER (WHERE e.dt_in > i.ep_out) t_reint_any,
  min(e.dt_out) FILTER (WHERE e.obito AND e.dt_out > i.ep_out) t_obito_hosp
FROM idx1 i LEFT JOIN inter e ON e.patient_id = i.patient_id GROUP BY 1""")

df = con.execute("""
SELECT i.*, d.sexo_aih, d.raca_aih, p.sexo sexo_pac, p.raca_cor raca_pac,
       p.n_grupos_cardiometabolicos_distintos_antes_2022 n_grupos_antes22,
       p.n_cid_cardiometabolicos_distintos_antes_2022 n_cid_antes22,
       p.n_datas_evento_cardiometabolico_antes_2022 n_datas_antes22,
       p.ano_primeiro_registro_nexus,
       (p.dt_primeiro_evento_cardiometabolico <= i.dt_in - INTERVAL 3 MONTH) incl_pelo_passado,
       p6.* EXCLUDE (patient_id), p12.* EXCLUDE (patient_id, eco_idx), a.* EXCLUDE (patient_id),
       x.prev_any, x.first_any, datediff('month', i.mes_alta, x.first_any) m_any,
       po.* EXCLUDE (patient_id), de.* EXCLUDE (patient_id)
FROM idx1 i JOIN pac p USING (patient_id) LEFT JOIN demo d USING (patient_id)
LEFT JOIN pre6 p6 USING (patient_id) LEFT JOIN pre12 p12 USING (patient_id)
LEFT JOIN aihprev a USING (patient_id) LEFT JOIN expo x USING (patient_id)
LEFT JOIN pos po USING (patient_id) LEFT JOIN desf de USING (patient_id)""").df()
assert len(df) == NC and df.patient_id.is_unique
for c in df.columns:
    if c.startswith("hx") or c == "eco_idx":
        df[c] = df[c].fillna(False).astype(bool)
    elif c.startswith(("n6_", "n12_")):
        df[c] = df[c].fillna(0).astype(int)
for c in ["dt_in", "ep_out", "mes_in", "mes_alta", "first_any", "first_pos", "first_pos_sem_am", "first_pos_incl_mes",
          "last_any", "t_reint_ic", "t_reint_any", "t_obito_hosp"]:
    df[c] = pd.to_datetime(df[c])
alta = df.ep_out
for k, dias in [("90", pd.DateOffset(days=90)), ("12m", pd.DateOffset(months=12))]:
    lim = alta + dias
    ic = df.t_reint_ic.notna() & (df.t_reint_ic <= lim)
    ob = df.t_obito_hosp.notna() & (df.t_obito_hosp <= lim)
    df[f"y_reint_ic_{k}"], df[f"y_obito_{k}"], df[f"y_{k}"] = ic, ob, ic | ob
df["treino"] = df.ep_out <= "2023-12-31"
df.to_parquet(DER / "ic003_coorte.parquet", index=False)
print(f"\n== ic003_coorte.parquet gravado: {s(len(df))} pacientes, {len(df.columns)} colunas")
print(f"  desfecho 12 m: {s(int(df.y_12m.sum()))} ; 90 d: {s(int(df.y_90.sum()))}")
print(f"  lookback de 12 m incompleto (dt_in < 2023-01-01): {s(int((df.dt_in < '2023-01-01').sum()))}")
OUT.mkdir(exist_ok=True)
fx = pd.DataFrame(flux)
from ic003_comum import salva_csv  # noqa: E402

salva_csv(fx, "agente1_2_fluxograma.csv")
