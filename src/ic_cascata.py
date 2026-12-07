"""Investigação 002 — pedido 13: cascata pós-alta (figura central do pôster/dashboard).
Coortes: era PCDT (dados/nexus/derivados/ic_coorte_pcdt.parquet; altas 10/2024–09/2025) e original
(ic_coorte.parquet; altas 07/2022–09/2024). Denominador: alta viva SEM uso prévio de sacubitril nem de dapagliflozina I50
(mes_in−6 a mes_alta−1), o mesmo para todas as etapas.

Etapas (janela k = 3 ou 6 meses; SIA = competências mes_alta..mes_alta+k; SIH = internação índice até alta + k meses):
  SIA qualquer      >=1 registro em base sia_* na janela
  Cardiologista     registro SIA com nm_cboprof contendo CARDIOL na janela
  Eco               proc com 'ECOCARDIOGRAF' na internação índice (SIH) ou na janela pós-alta (SIH/SIA)
  BNP/NT-proBNP     SIGTAP 0202010791 (só existe em sia_bi) na janela SIA
  Cardio + eco      as duas
  Dispensação       1ª competência de APAC (dapagliflozina CID I50 / sacubitril / qualquer um) <= mes_alta + k
k = 6 na coorte PCDT só para altas até 06/2025 (competência máxima 2025-12).
Só agregados; células <10 suprimidas; atribuição Nexus.

Uso: python src/ic_cascata.py
"""
import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic_comum import DER, OUT, REGIAO, ROOT, prop_ci, rodape, salva_csv, sup

N = ROOT / "dados" / "nexus"
con = duckdb.connect()
con.execute("SET threads=12")
con.execute(f"CREATE VIEW ev AS SELECT * FROM read_parquet('{N.as_posix()}/eventos_*.parquet')")
con.execute(f"CREATE VIEW pac AS SELECT * FROM read_parquet('{N.as_posix()}/pacientes.parquet')")

# ---------------------------------------------------------------- coortes em formato comum
pc = pd.read_parquet(DER / "ic_coorte_pcdt.parquet")
pc = pd.DataFrame({"patient_id": pc.patient_id, "dt_in": pc.dt_in, "ep_out": pc.ep_out, "mes_alta": pc.mes_alta,
                   "idade": pc.idade, "sexo": pc.sexo, "raca_cor": pc.raca_cor, "uf": pc.uf.fillna(pc.uf_pac),
                   "prev": pc.prev_qualquer, "m_dapa": pc.m_dapa_i50, "m_sac": pc.m_sac, "m_any": pc.m_qualquer,
                   "seg6": pd.to_datetime(pc.mes_alta) <= pd.Timestamp("2025-06-01"), "coorte": "PCDT 10/2024–09/2025"})
og = pd.read_parquet(DER / "ic_coorte.parquet")
og = pd.DataFrame({"patient_id": og.patient_id, "dt_in": og.dt_in, "ep_out": og.ep_out, "mes_alta": og.mes_alta,
                   "idade": og.idade, "sexo": og.sexo, "raca_cor": og.raca_cor, "uf": og.uf.fillna(og.uf_pac),
                   "prev": og.prev_any, "m_dapa": og.m_dapa, "m_sac": og.m_sac, "m_any": og.m_any,
                   "seg6": True, "coorte": "original 07/2022–09/2024"})
allc = pd.concat([pc, og], ignore_index=True)
print("Altas vivas:", {k: sup(v) for k, v in allc.groupby("coorte").size().items()},
      "| usuários prévios excluídos:", {k: sup(int(v)) for k, v in allc.groupby("coorte").prev.sum().items()})
allc = allc[~allc.prev].copy()
con.register("cc", allc[["patient_id", "coorte", "dt_in", "ep_out", "mes_alta"]])
con.execute("CREATE TABLE c AS SELECT * FROM cc")

fl = con.execute("""
SELECT c.patient_id, c.coorte,
  -- diabetes: algum cidpri E10-E14 até a alta
  bool_or(e.cidpri BETWEEN 'E10' AND 'E14ZZ' AND e.dt_atend <= c.ep_out) dm,
""" + ",\n".join(f"""
  bool_or(e.base LIKE 'sia%' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL {k} MONTH) sia{k},
  bool_or(e.base LIKE 'sia%' AND upper(e.nm_cboprof) LIKE '%CARDIOL%' AND e.dt_atend >= c.mes_alta
          AND e.dt_atend <= c.mes_alta + INTERVAL {k} MONTH) cardio{k},
  bool_or(upper(e.nm_proc_id) LIKE '%ECOCARDIOGRAF%' AND (
          (e.base='sih_sp' AND e.dt_atend >= c.dt_in AND e.dt_atend <= c.ep_out + INTERVAL {k} MONTH) OR
          (e.base LIKE 'sia%' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL {k} MONTH))) eco{k},
  bool_or(e.proc_id='0202010791' AND e.dt_atend >= c.mes_alta AND e.dt_atend <= c.mes_alta + INTERVAL {k} MONTH) bnp{k}"""
                       for k in (3, 6)) + """
FROM c LEFT JOIN ev e ON e.patient_id=c.patient_id
GROUP BY 1, 2""").df()
d = allc.merge(fl, on=["patient_id", "coorte"], how="left")
for c_ in [c for c in d.columns if c[:3] in ("sia", "car", "eco", "bnp") or c == "dm"]:
    d[c_] = d[c_].fillna(False).astype(bool)
for k in (3, 6):
    d[f"cardioeco{k}"] = d[f"cardio{k}"] & d[f"eco{k}"]
    for f in ("dapa", "sac", "any"):
        d[f"{f}{k}"] = d[f"m_{f}"].notna() & (d[f"m_{f}"] <= k)
d["regiao"] = d.uf.map(REGIAO)
d["alvo"] = (~d.dm) & (d.idade <= 75)
d["faixa"] = pd.cut(d.idade, [17, 49, 64, 75, 200], labels=["18–49", "50–64", "65–75", "76+"])
d["mes_alta_txt"] = pd.to_datetime(d.mes_alta).dt.strftime("%Y-%m")

ETAPAS = [("alta", "Alta viva (sem uso prévio)"), ("sia", "Qualquer atendimento SIA"), ("cardio", "Consulta com cardiologista"),
          ("eco", "Ecocardiograma"), ("bnp", "BNP/NT-proBNP"), ("cardioeco", "Cardiologista + eco"),
          ("dapa", "Dapagliflozina (CID I50)"), ("sac", "Sacubitril-valsartana"), ("any", "Qualquer um dos dois")]


def cascata(dd, k):
    n0 = len(dd)
    r = {}
    for e, lab in ETAPAS:
        x = n0 if e == "alta" else int(dd[f"{e}{k}"].sum())
        r[f"n_{e}"] = sup(x)
        r[f"pct_{e}"] = prop_ci(x, n0) if e != "alta" else ("100%" if n0 >= 10 else "supr.")
    return r


def base_k(dd, k):
    return dd[dd.seg6] if k == 6 else dd


# ---------------------------------------------------------------- 2. cascata cumulativa (não condicional)
rows, plot = [], {}
for coorte, dc in d.groupby("coorte"):
    for sub, ds in [("todos", dc), ("sem diabetes e ≤75", dc[dc.alvo])]:
        for k in (3, 6):
            dk = base_k(ds, k)
            rr = {"coorte": coorte, "subgrupo": sub, "janela_meses": k, "n_base": sup(len(dk))}
            rows.append({**rr, **{f"{lab} — n": cascata(dk, k)[f"n_{e}"] for e, lab in ETAPAS},
                         **{f"{lab} — %": cascata(dk, k)[f"pct_{e}"] for e, lab in ETAPAS}})
            plot[(coorte, sub, k)] = [len(dk) if e == "alta" else int(dk[f"{e}{k}"].sum()) for e, _ in ETAPAS]
t = pd.DataFrame(rows)
salva_csv(t, "agente1_13_cascata_cumulativa.csv")
for _, r in t.iterrows():
    print(f"\n[{r.coorte} | {r.subgrupo} | {r.janela_meses} m] n={r.n_base}")
    for e, lab in ETAPAS:
        print(f"   {lab}: {r[f'{lab} — n']} ({r[f'{lab} — %']})")

# ---------------------------------------------------------------- 3. versão condicional (cadeia aninhada)
CADEIA = [("Alta viva → qualquer SIA", None, "sia"), ("SIA → cardiologista", "sia", "cardio"),
          ("Cardiologista → eco", "cardio", "eco"), ("Cardiologista + eco → BNP", "cardioeco", "bnp"),
          ("Cardiologista + eco → qualquer dispensação", "cardioeco", "any"),
          ("Cardiologista + eco + BNP → qualquer dispensação", "cardioecobnp", "any"),
          ("Cardiologista + eco + BNP → dapagliflozina I50", "cardioecobnp", "dapa"),
          ("SEM cardiologista + eco → qualquer dispensação (contraste)", "sem_cardioeco", "any")]
rows = []
for coorte, dc in d.groupby("coorte"):
    for sub, ds in [("todos", dc), ("sem diabetes e ≤75", dc[dc.alvo])]:
        for k in (3, 6):
            dk = base_k(ds, k).copy()
            dk[f"cardioecobnp{k}"] = dk[f"cardioeco{k}"] & dk[f"bnp{k}"]
            dk[f"sem_cardioeco{k}"] = ~dk[f"cardioeco{k}"]
            for lab, de, para in CADEIA:
                den = dk if de is None else dk[dk[f"{de}{k}"]]
                if de is None:
                    den = dk
                if de is not None and de.startswith("sia"):
                    den = dk[dk[f"sia{k}"]]
                x = int(den[f"{para}{k}"].sum())
                rows.append({"coorte": coorte, "subgrupo": sub, "janela_meses": k, "transicao": lab,
                             "n_etapa_anterior": sup(len(den)), "n_avancou": sup(x), "pct_avancou_ic95": prop_ci(x, len(den))})
tc = pd.DataFrame(rows)
salva_csv(tc, "agente1_13_cascata_condicional.csv")
print("\n== Condicional (3 m)")
print(tc[tc.janela_meses == 3].to_string(index=False))

# ---------------------------------------------------------------- 4. CSVs para o dashboard
def casc_por(col, k=3):
    out = []
    for (coorte, v), gg in d.groupby(["coorte", col], observed=True):
        gk = base_k(gg, k)
        out.append({"coorte": coorte, col: v, "janela_meses": k, "n_base": sup(len(gk)), **cascata(gk, k)})
    return pd.DataFrame(out)


salva_csv(pd.concat([casc_por("uf", 3), casc_por("uf", 6)]), "agente1_13_cascata_uf.csv")
salva_csv(pd.concat([casc_por("regiao", 3), casc_por("regiao", 6)]), "agente1_13_cascata_regiao.csv")


def disp(gg, k=3):
    n = len(gg)
    r = {"n_base": sup(n)}
    for f, lab in [("dapa", "dapa_I50"), ("sac", "sacubitril"), ("any", "qualquer")]:
        x = int(gg[f"{f}{k}"].sum())
        r[f"n_{lab}"], r[f"pct_{lab}"] = sup(x), prop_ci(x, n)
    return r


ufm, rgm = [], []
for (coorte, u, m), gg in d.groupby(["coorte", "uf", "mes_alta_txt"]):
    if len(gg) >= 10:
        ufm.append({"coorte": coorte, "uf": u, "mes_alta": m, **disp(gg)})
for (coorte, rg, m), gg in d.groupby(["coorte", "regiao", "mes_alta_txt"]):
    rgm.append({"coorte": coorte, "regiao": rg, "mes_alta": m, **disp(gg)})
for (coorte, m), gg in d.groupby(["coorte", "mes_alta_txt"]):
    rgm.append({"coorte": coorte, "regiao": "Brasil (Nexus)", "mes_alta": m, **disp(gg)})
salva_csv(pd.DataFrame(ufm), "agente1_13_dispensacao_uf_mes.csv")
salva_csv(pd.DataFrame(rgm), "agente1_13_dispensacao_regiao_mes.csv")
print(f"\nUF×mês com n>=10: {len(ufm)} células (demais só em região×mês)")

dm_ = []
for col in ["sexo", "faixa", "raca_cor"]:
    for (coorte, v), gg in d.groupby(["coorte", col], observed=True):
        dm_.append({"coorte": coorte, "variavel": col, "categoria": v, **disp(gg)})
        if len(gg[gg.alvo]):
            dm_.append({"coorte": coorte, "variavel": col + " (sem diabetes e ≤75)", "categoria": v, **disp(gg[gg.alvo])})
salva_csv(pd.DataFrame(dm_), "agente1_13_dispensacao_demografia.csv")

# ---------------------------------------------------------------- 5. gráfico
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharex=True)
lab_curto = ["Alta viva\n(sem uso prévio)", "Qualquer\natendimento SIA", "Cardiologista", "Ecocardiograma", "BNP/NT-proBNP",
             "Cardiologista\n+ eco", "Dapagliflozina\n(CID I50)", "Sacubitril-\nvalsartana", "Qualquer um\ndos dois"]
cores = ["#1f3b6f"] + ["#3a86ff"] * 5 + ["#e4572e"] * 3
for ax, sub in zip(axs, ["todos", "sem diabetes e ≤75"]):
    v = plot[("PCDT 10/2024–09/2025", sub, 3)]
    vo = plot[("original 07/2022–09/2024", sub, 3)]
    n0, n0o = v[0], vo[0]
    y = np.arange(len(v))[::-1]
    ax.barh(y, [100 * x / n0 for x in v], color=cores, height=0.65)
    ax.scatter([np.nan if 0 < x < 10 else 100 * x / n0o for x in vo], y, marker="|", s=220, color="black", zorder=3,
               label=f"coorte 07/2022–09/2024 (n={sup(n0o)})")
    for yi, x in zip(y, v):
        txt = f"{100 * x / n0:.1f}%".replace(".", ",") + f"  (n={sup(x)})" if x >= 10 or x == 0 else "<10"
        ax.text(100 * x / n0 + 1, yi, txt, va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(lab_curto, fontsize=8)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% das altas vivas sem uso prévio (cumulativo, até 3 meses após a alta)")
    ax.set_title(f"{'Todos' if sub == 'todos' else 'Sem diabetes e ≤ 75 anos'} — altas 10/2024–09/2025 (n={sup(n0)})", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=.3)
fig.suptitle("Cascata pós-alta da 1ª internação por insuficiência cardíaca: onde o caminho até a terapia se perde", fontsize=12)
rodape(fig, "Azul: contatos/exames; laranja: dispensação (APAC). Etapas cumulativas e não condicionais (cada barra sobre o total). "
            "Traço preto = coorte 07/2022–09/2024 (ausente se <10). Eco inclui o da internação índice; BNP só existe no SIA.\nFalta de APAC ≠ falta de tratamento (Farmácia Popular/privado).")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(OUT / "agente1_13_cascata.png", dpi=150)
plt.close(fig)
