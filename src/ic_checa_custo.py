"""Investigação 002 — checagem agregada do custo das reinternações por IC (12 m pós-landmark, janela 3m):
valor por AIH e procedimentos principais (sp_procrea) por grupo. Só agregados; células <10 suprimidas.
Uso: python src/ic_checa_custo.py
"""
import duckdb

from ic_comum import DER, ROOT, carrega, grupo, sup

N = ROOT / "dados" / "nexus"
df = carrega()
df["g3"] = grupo(df, 3)
lm = df[df.ob_pre3.isna()][["patient_id", "g3", "L3"]]
con = duckdb.connect()
con.register("lm", lm)
con.execute(f"CREATE VIEW inter AS SELECT * FROM read_parquet('{(DER / 'ic_internacoes.parquet').as_posix()}')")
con.execute("""CREATE TABLE r AS SELECT lm.g3, e.* FROM lm JOIN inter e ON e.patient_id=lm.patient_id
               AND e.cid LIKE 'I50%' AND e.dt_in >= lm.L3 AND e.dt_in < lm.L3 + INTERVAL 12 MONTH""")
print("== AIHs de reinternação por IC por grupo: nº, pacientes, valor médio/mediano por AIH, % com UTI")
for row in con.execute("""SELECT g3, count(*), count(DISTINCT patient_id), round(avg(val),2), round(median(val),2),
                          round(quantile_cont(val,0.9),2), round(100*avg((uti>0)::INT),1) FROM r GROUP BY 1 ORDER BY 1""").fetchall():
    print(f"  {row[0]}: AIHs={sup(row[1])} pacientes={sup(row[2])} média={row[3]} mediana={row[4]} p90={row[5]} %UTI={row[6]}")
ids = con.execute("SELECT DISTINCT atendimento_id FROM r").df()
con.register("ids", ids)
proc = con.execute(f"""
WITH p AS (SELECT DISTINCT e.atendimento_id, e.nm_sp_procrea FROM read_parquet('{N.as_posix()}/eventos_*.parquet') e
           SEMI JOIN ids USING (atendimento_id) WHERE e.base='sih_sp')
SELECT r.g3, p.nm_sp_procrea, count(*) n, round(sum(r.val),0) total FROM r JOIN p USING (atendimento_id)
GROUP BY 1,2 ORDER BY 1, 4 DESC""").df()
for g, gg in proc.groupby("g3"):
    print(f"\n  [{g}] procedimento principal das reinternações por IC (top 6 por valor total; contagens de AIH)")
    for _, x in gg.head(6).iterrows():
        tot = "supr." if x.n < 10 else f"{x.total:,.0f}"
        print(f"    {x.nm_sp_procrea}: AIHs={sup(x.n)} total R$={tot}")
