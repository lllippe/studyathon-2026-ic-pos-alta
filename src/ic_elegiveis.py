"""Investigação 002 — pedidos 8 e 9.
 8: cobertura entre não usuários prévios com idade <= 75 no índice (limite do sacubitril-valsartana no SUS,
    critério PARCIAL segundo o Agente 2), por UF, sexo, faixa etária, raça/cor; CSV por UF; comparação sem restrição.
 9: cobertura em 3 e 12 meses no subgrupo que já cumpria o critério de entrada da Nexus antes do índice.
Só agregados; células <10 suprimidas; atribuição Nexus.

Uso: python src/ic_elegiveis.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ic_comum import DER, OUT, carrega, cobertura, prop_ci, rodape, salva_csv, sup

df = carrega()
nprev = df[~df.prev_any].copy()
e75 = nprev[nprev.idade <= 75].copy()
e75["faixa75"] = pd.cut(e75.idade, [17, 49, 64, 75], labels=["18–49", "50–64", "65–75"])
aux = lambda t: t.drop(columns=[c for c in t if c.startswith("_")])

# ============================ PEDIDO 8
print(f"== PEDIDO 8: não usuários prévios {sup(len(nprev))}; com idade <=75: {sup(len(e75))}; >75: {sup(len(nprev) - len(e75))}")
comp = []
for rot, d in [("sem restrição de idade", nprev), ("idade <= 75", e75), ("idade > 75", nprev[nprev.idade > 75])]:
    r = {"populacao": rot, "n_nao_previos": sup(len(d))}
    for k in (3, 6, 12):
        x = int((d.m_any.notna() & (d.m_any <= k)).sum())
        r[f"n_iniciou_{k}m"] = sup(x)
        r[f"cob_{k}m"] = prop_ci(x, len(d))
    ini = d[d.m_any.notna() & (d.m_any <= 12)]
    if len(ini) >= 10:
        q = ini.m_any.quantile([.25, .5, .75])
        r["tempo_meses_mediana_IQR_iniciou_12m"] = f"{q[.5]:.0f} ({q[.25]:.0f}–{q[.75]:.0f})"
    else:
        r["tempo_meses_mediana_IQR_iniciou_12m"] = "supr."
    comp.append(r)
tc = pd.DataFrame(comp)
print(tc.to_string(index=False))
salva_csv(tc, "agente1_8_comparacao_idade.csv")

print("\n  raça/cor (<=75):", {k: sup(v) for k, v in e75.raca_cor.value_counts().items()})
sub = pd.concat([cobertura(e75, c) for c in ["sexo", "faixa75", "raca_cor", "regiao"]])
print(aux(sub).to_string(index=False))
salva_csv(aux(sub), "agente1_8_cobertura_subgrupos_75.csv")

# distribuição do tempo (<=75)
ini = e75[e75.m_any.notna() & (e75.m_any <= 12)]
dist = ini.m_any.value_counts().sort_index()
salva_csv(pd.DataFrame({"meses_apos_mes_da_alta": dist.index.astype(int), "n_iniciaram": [sup(v) for v in dist.values]}),
          "agente1_8_tempo_distribuicao_75.csv")

uf = cobertura(e75, "uf_idx")
uf_all = cobertura(nprev, "uf_idx")[["categoria", "_n", "_x3", "_p3"]].rename(
    columns={"_n": "n_all", "_x3": "x_all", "_p3": "p_all"})
uf = uf.merge(uf_all, on="categoria", how="left")
ok = lambda n, x: n >= 10 and not (0 < x < 10)
uf_csv = pd.DataFrame({
    "uf": uf.categoria, "n_nao_previos_75": uf.n_nao_previos, "cob_3m_75": uf.cob_3m, "cob_6m_75": uf.cob_6m,
    "cob_12m_75": uf.cob_12m,
    "pct_3m_75": [round(100 * p, 1) if ok(n, x) else np.nan for n, x, p in zip(uf._n, uf._x3, uf._p3)],
    "ic95_inf_3m_75": [round(100 * l, 1) if ok(n, x) else np.nan for n, x, l in zip(uf._n, uf._x3, uf._lo)],
    "ic95_sup_3m_75": [round(100 * h, 1) if ok(n, x) else np.nan for n, x, h in zip(uf._n, uf._x3, uf._hi)],
    "pct_3m_sem_restricao": [round(100 * p, 1) if ok(n, x) else np.nan for n, x, p in zip(uf.n_all, uf.x_all, uf.p_all)],
}).sort_values("uf")
salva_csv(uf_csv, "agente1_8_cobertura_uf_75.csv")
print("\n  UF (<=75):")
print(uf_csv[["uf", "n_nao_previos_75", "cob_3m_75", "pct_3m_sem_restricao"]].to_string(index=False))

# melhor UF com n>=30 (para o cenário do pedido 10)
cand = uf[(uf._n >= 30) & ~((uf._x3 > 0) & (uf._x3 < 10))].sort_values("_p3", ascending=False)
best = cand.iloc[0]
print(f"\n  Melhor UF (n>=30, <=75): {best.categoria} {100 * best._p3:.1f}% (n={sup(best._n)}); "
      f"2ª: {cand.iloc[1].categoria} {100 * cand.iloc[1]._p3:.1f}%")
pd.DataFrame([{"uf": best.categoria, "n": int(best._n), "p3": best._p3, "lo": best._lo, "hi": best._hi,
               "uf2": cand.iloc[1].categoria, "p3_2": cand.iloc[1]._p3}]).to_csv(
    DER / "ic_melhor_uf_75.csv", index=False)

# gráfico UF (<=75)
pu = uf[(uf._n >= 10) & ~((uf._x3 > 0) & (uf._x3 < 10))].sort_values("_p3")
fig, ax = plt.subplots(figsize=(9, 8))
ax.barh(pu.categoria, 100 * pu._p3, xerr=[100 * (pu._p3 - pu._lo), 100 * (pu._hi - pu._p3)],
        color=["#9aa5b1" if n < 30 else "#1f3b6f" for n in pu._n], ecolor="#e4572e", capsize=2)
nac = (e75.m_any.notna() & (e75.m_any <= 3)).mean() * 100
ax.axvline(nac, ls="--", color="#e4572e", lw=1)
ax.text(nac + 0.3, -0.9, f"Total ≤75 (Nexus): {nac:.1f}%".replace(".", ","), color="#e4572e", fontsize=8)
for i, n in enumerate(pu._n):
    ax.text(100 * pu._hi.iloc[i] + 0.5, i, f"n={sup(n)}", va="center", fontsize=7)
ax.set_xlabel("% que iniciou sacubitril-valsartana ou dapagliflozina (APAC) em até 3 meses após a alta (IC 95% Wilson)")
ax.set_ylabel("UF de residência (AIH índice)")
ax.set_title("Cobertura em até 3 meses após a 1ª internação por IC, por UF — idade ≤ 75 anos\n"
             "Não usuários prévios; alta 07/2022–09/2024", fontsize=11)
supr = sorted(set(uf.categoria) - set(pu.categoria))
rodape(fig, "Barras cinza: n<30. Limite de 75 anos: critério do PCDT citado (verificação parcial)."
       + (f" UFs suprimidas: {', '.join(supr)}." if supr else ""))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "agente1_8_cobertura_uf_75.png", dpi=150)
plt.close(fig)

# ============================ PEDIDO 9
print("\n== PEDIDO 9: cobertura no subgrupo que já cumpria o critério Nexus antes do índice")
rows = []
for rot, d in [("todos os não usuários prévios", nprev),
               ("critério cumprido antes do índice", nprev[nprev.incl_pelo_passado]),
               ("critério NÃO cumprido antes do índice", nprev[~nprev.incl_pelo_passado]),
               ("<=75 e critério cumprido antes", e75[e75.incl_pelo_passado]),
               ("<=75 e critério NÃO cumprido antes", e75[~e75.incl_pelo_passado])]:
    r = {"subgrupo": rot, "n_nao_previos": sup(len(d))}
    for k in (3, 12):
        x = int((d.m_any.notna() & (d.m_any <= k)).sum())
        r[f"n_iniciou_{k}m"] = sup(x)
        r[f"cob_{k}m"] = prop_ci(x, len(d))
    rows.append(r)
t9 = pd.DataFrame(rows)
print(t9.to_string(index=False))
salva_csv(t9, "agente1_9_cobertura_robustez.csv")
