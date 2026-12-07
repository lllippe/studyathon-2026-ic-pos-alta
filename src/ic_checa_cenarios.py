"""Investigação 002 — checagem da grade de cenários (pedido 10): sinal do saldo e melhor combinação. Só agregados.
Uso: python src/ic_checa_cenarios.py
"""
import pandas as pd

from ic_comum import OUT

g = pd.read_csv(OUT / "agente1_10_cenarios_todas_combinacoes.csv", comment="#")
a = g[g.efeito.str.startswith("ARNI")].copy()
a["s"] = a["saldo_liquido_R$"].astype(float)
print("combinações ARNI:", len(a), "| saldo negativo:", int((a.s < 0).sum()))
cols = ["efeito", "nivel_efeito", "prop_FEVEr", "taxa_basal", "custo_AIH", "custo_farmaco", "cobertura_alvo", "s"]
print("melhor (ARNI, qualquer):", a.loc[a.s.idxmax(), cols].to_dict())
p = a[a.efeito.str.contains("PARADIGM")]
print("melhor (PARADIGM):", p.loc[p.s.idxmax(), cols].to_dict())
a["razao"] = a["economia_internacoes_R$"] / a["custo_adicional_farmaco_R$"].astype(float)
print("economia/custo do fármaco: mín", round(a.razao.min(), 3), "máx", round(a.razao.max(), 3))
