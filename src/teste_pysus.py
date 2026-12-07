"""Teste de sanidade do PySUS: baixa SIM-DO e conta óbitos cardiovasculares (CID-10 I00-I99) por UF de residência.

Atenção: pysus.sim(UF, ANO) pode retornar também o arquivo nacional (DOxxOPEN),
por isso o recorte por UF é feito explicitamente pelo código IBGE de CODMUNRES.

Uso: python src/teste_pysus.py [UF] [ANO]
"""
import sys
from pathlib import Path

import pandas as pd
import pysus

UF_IBGE = {"RO": "11", "AC": "12", "AM": "13", "RR": "14", "PA": "15", "AP": "16", "TO": "17",
           "MA": "21", "PI": "22", "CE": "23", "RN": "24", "PB": "25", "PE": "26", "AL": "27",
           "SE": "28", "BA": "29", "MG": "31", "ES": "32", "RJ": "33", "SP": "35", "PR": "41",
           "SC": "42", "RS": "43", "MS": "50", "MT": "51", "GO": "52", "DF": "53"}

UF = sys.argv[1] if len(sys.argv) > 1 else "AC"
ANO = int(sys.argv[2]) if len(sys.argv) > 2 else 2022
CACHE = Path(__file__).resolve().parents[1] / "dados" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

print(f"pysus {pysus.__version__}")
arquivos = pysus.sim(UF, ANO)  # baixa e retorna caminhos (inclui o nacional DOxxOPEN!)
print("arquivos:", arquivos)
arq_uf = [a for a in arquivos if f"DO{UF}" in Path(a).name]
if not arq_uf:
    sys.exit(f"NÃO ENCONTRADO: arquivo estadual DO{UF}{ANO} não retornado pelo PySUS")
df = pd.read_parquet(arq_uf[0])
df["UF_RES"] = df["CODMUNRES"].astype(str).str[:2]
print(f"arquivo usado: {Path(arq_uf[0]).name} | registros: {len(df)}")

uf_df = df[df["UF_RES"] == UF_IBGE[UF]]
saida = CACHE / f"SIM-DO_{UF}_{ANO}.parquet"
uf_df.to_parquet(saida)
print(f"registros residentes {UF}: {len(uf_df)} -> {saida.name}")

cv = uf_df[uf_df["CAUSABAS"].astype(str).str.startswith("I")]
print(f"óbitos causa básica I00-I99 ({UF}): {len(cv)} ({len(cv)/len(uf_df):.1%})")
print(cv["CAUSABAS"].str[:3].value_counts().head(10).to_string())
