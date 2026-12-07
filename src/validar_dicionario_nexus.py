"""Compara o dicionário raspado (dados/nexus/dicionario_nexus.csv) com o schema real dos parquet da Nexus.
Lê só metadados (schema e nº de linhas), não carrega os dados.

Uso: python src/validar_dicionario_nexus.py
"""
import csv
import re
from pathlib import Path

import pyarrow.parquet as pq

NEXUS = Path(__file__).resolve().parents[1] / "dados" / "nexus"


def expande(col: str) -> list[str]:
    """'a, b, c' -> [a,b,c]; 'AQ_MED01 … AQ_MED10' -> AQ_MED01..10; 'teve_e10_e14 … teve_i95_i99' fica como padrão."""
    partes = [p.strip() for p in col.split(",")]
    out = []
    for p in partes:
        m = re.match(r"([A-Za-z_]+?)(\d+)\s*…\s*[A-Za-z_]+?(\d+)$", p)
        if m and m.group(1).startswith("AQ_MED"):
            out += [f"AQ_MED{i:02d}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
        elif "…" in p:
            out.append(p.split("…")[0].strip().rsplit("_", 2)[0] + "_*")  # padrão, ex.: teve_*
        else:
            out.append(p)
    return out


dic = {}
for l in csv.DictReader(open(NEXUS / "dicionario_nexus.csv", encoding="utf-8")):
    for c in expande(l["coluna"]):
        dic.setdefault(l["tabela"], set()).add(c)

arquivos = {"pacientes": ["pacientes.parquet"],
            "eventos_<ano>": sorted(p.name for p in NEXUS.glob("eventos_*.parquet")),
            "peso_altura": ["peso_altura.parquet"]}

for tabela, nomes in arquivos.items():
    esperadas = dic.get(tabela, set())
    padroes = {e[:-1] for e in esperadas if e.endswith("*")}
    for nome in nomes:
        f = pq.ParquetFile(NEXUS / nome)
        schema = f.schema_arrow
        reais = set(schema.names)
        print(f"\n=== {nome}: {f.metadata.num_rows:,} linhas, {len(reais)} colunas")
        sem_doc = sorted(c for c in reais if c not in esperadas and not any(c.startswith(p) for p in padroes))
        ausentes = sorted(c for c in esperadas if not c.endswith("*") and c not in reais)
        print("  no arquivo e NÃO no dicionário:", sem_doc or "—")
        print("  no dicionário e NÃO no arquivo:", ausentes or "—")
        if nome in ("pacientes.parquet", "eventos_2022.parquet", "peso_altura.parquet"):
            print("  schema:", ", ".join(f"{n}:{t}" for n, t in zip(schema.names, schema.types)))
