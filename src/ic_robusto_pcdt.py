"""Investigação 002 — pedido 15.
 1: dispensação em 3 meses na coorte PCDT (sem uso prévio de nenhum dos 2 fármacos; n = 7.484) no subgrupo que já
    cumpria o critério de entrada da Nexus antes do índice (dt_primeiro_evento_cardiometabolico <= dt_in − 3 meses),
    x restante; todos e sem diabetes e <=75.
 2: código antigo de BNP SIGTAP 0202031284 na base (contagem por ano); se existir, recalcula "BNP em qualquer janela"
    (janelas do pedido 14) somando 0202010791 + 0202031284.
Só agregados; células <10 suprimidas; atribuição Nexus.
Uso: python src/ic_robusto_pcdt.py
"""
import duckdb
import pandas as pd

from ic_comum import DER, OUT, ROOT, prop_ci, salva_csv, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
pc = pd.read_parquet(DER / "ic_coorte_pcdt.parquet")
pc = pc[~pc.prev_qualquer]
pac = con.execute(f"SELECT patient_id, dt_primeiro_evento_cardiometabolico dtp FROM read_parquet('{N.as_posix()}/pacientes.parquet')").df()
d = pc.merge(pac, on="patient_id", how="left")
d["robusto"] = pd.to_datetime(d.dtp) <= pd.to_datetime(d.dt_in) - pd.DateOffset(months=3)
d["alvo"] = (~d.dm_hist) & (d.idade <= 75)
print("Base:", sup(len(d)), "| robusto:", sup(int(d.robusto.sum())))

rows = []
for sub, s in [("todos", d), ("sem diabetes e ≤75", d[d.alvo])]:
    for g, gg in [("critério cumprido antes do índice (robusto)", s[s.robusto]), ("restante", s[~s.robusto]), ("total", s)]:
        r = {"subgrupo": sub, "grupo": g, "n": sup(len(gg))}
        for f, lab in [("dapa_i50", "dapagliflozina_I50"), ("sac", "sacubitril"), ("qualquer", "qualquer_um")]:
            x = int((gg[f"m_{f}"].notna() & (gg[f"m_{f}"] <= 3)).sum())
            r[f"{lab}_3m_n"], r[f"{lab}_3m_pct_ic95"] = sup(x), prop_ci(x, len(gg))
        rows.append(r)
t = pd.DataFrame(rows)
salva_csv(t, "agente1_15_dispensacao_robusto_pcdt.csv")
print(t.to_string(index=False))

print("\n== SIGTAP 0202031284 (código antigo de BNP) e 0202010791, por ano e base")
rows = con.execute("""SELECT proc_id, any_value(nm_proc_id), base, year(dt_atend) ano, count(*), count(DISTINCT patient_id)
                      FROM ev WHERE proc_id IN ('0202031284', '0202010791') GROUP BY proc_id, base, ano ORDER BY 1, 3, 4""").fetchall()
t2 = pd.DataFrame([{"proc_id": r[0], "nome": r[1], "base": r[2], "ano": r[3], "registros": sup(r[4]), "pacientes": sup(r[5])} for r in rows])
print(t2.to_string(index=False))
existe = (t2.proc_id == "0202031284").any() if len(t2) else False
# só é BNP se o nome registrado na base for de peptídeo natriurético
antigo = existe and t2[t2.proc_id == "0202031284"].nome.str.upper().str.contains("NATRIUR|BNP").all()
(OUT / "agente1_15_bnp_qualquer_janela_2codigos.csv").unlink(missing_ok=True)
if existe and not antigo:
    print("0202031284 existe na base, mas com nome de outro exame (não BNP): NÃO somado ao BNP.")
if not existe:
    t2 = pd.concat([t2, pd.DataFrame([{"proc_id": "0202031284", "nome": "NÃO ENCONTRADO na base", "base": "todas",
                                       "ano": "2022–2025", "registros": "0", "pacientes": "0"}])])
salva_csv(t2, "agente1_15_bnp_codigos.csv")

if antigo:
    con.register("cc", d[["patient_id", "dt_in", "ep_out", "mes_in", "mes_alta"]])
    con.execute("CREATE TABLE c AS SELECT * FROM cc")
    x = con.execute("""
    SELECT count(DISTINCT c.patient_id) FROM c JOIN ev e ON e.patient_id=c.patient_id
     AND e.proc_id IN ('0202010791','0202031284') AND (
      (e.base='sih_sp' AND e.dt_atend >= c.dt_in - INTERVAL 12 MONTH AND e.dt_atend <= c.ep_out + INTERVAL 3 MONTH) OR
      (e.base LIKE 'sia%' AND e.dt_atend >= c.mes_in - INTERVAL 12 MONTH AND e.dt_atend <= c.mes_alta + INTERVAL 3 MONTH))""").fetchone()[0]
    print(f"BNP qualquer janela (2 códigos): {sup(x)} = {prop_ci(x, len(d))}")
    salva_csv(pd.DataFrame([{"medida": "BNP/NT-proBNP em qualquer janela (0202010791 + 0202031284)", "n_base": sup(len(d)),
                             "n": sup(x), "pct_ic95": prop_ci(x, len(d))}]), "agente1_15_bnp_qualquer_janela_2codigos.csv")
else:
    print("Código antigo de BNP 0202031284: NÃO ENCONTRADO como BNP — o BNP em qualquer janela do pedido 14 (8,8%) não muda.")
