"""Web scraping do dicionário de dados Nexus Cardiometabólico (página pública da Precision Data).

Gera em dados/nexus/:
  - dicionario_nexus.md   (texto + tabelas, em Markdown)
  - dicionario_nexus.csv  (tabela, coluna, tipo, descricao — formato longo, para uso programático)

Uso: python src/scrape_nexus_dicionario.py
"""
import csv
import sys
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URL = "https://www.precisiondata.ai/dados/studyathon-dasa-2026.html"
OUT = Path(__file__).resolve().parents[1] / "dados" / "nexus"


def limpa(t: str) -> str:
    return " ".join(t.split())


def tabela_md(tbl) -> tuple[str, list[list[str]], list[str]]:
    linhas = [[limpa(c.get_text(" ")) for c in tr.find_all(["th", "td"])] for tr in tbl.find_all("tr")]
    linhas = [l for l in linhas if l]
    cab, corpo = linhas[0], linhas[1:]
    md = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    md += ["| " + " | ".join(c.replace("|", "\\|") for c in l) + " |" for l in corpo]
    return "\n".join(md), corpo, cab


def main():
    r = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0 (study-a-thon dictionary scraper)"})
    r.raise_for_status()
    r.encoding = "utf-8"
    soup = BeautifulSoup(r.text, "html.parser")

    sec = soup.find(id="dicionario")
    if sec is None:
        sys.exit("NÃO ENCONTRADO: seção #dicionario na página")

    md = [f"# Dicionário de dados — Nexus Cardiometabólico",
          f"Fonte: {URL}#dicionario  ",
          f"Extraído por web scraping em {date.today().isoformat()} (src/scrape_nexus_dicionario.py). "
          "O README.md citado pela página não veio no download; este é o dicionário de referência.\n"]
    linhas_csv = []
    tabela_atual = None

    # percorre a seção em ordem, capturando títulos, parágrafos e tabelas
    # estrutura da página: <details id="dicionario-<tabela>"><summary>tabela · N linhas</summary> ... <table>
    for el in sec.find_all(["summary", "p", "table"]):
        if el.find_parent("table"):
            continue
        if el.name == "summary":
            titulo = limpa(el.get_text(" "))
            md.append(f"\n## {titulo}\n")
            tabela_atual = titulo.split("·")[0].strip()
        elif el.name == "p":
            t = limpa(el.get_text(" "))
            if t:
                md.append(t + "\n")
        elif el.name == "table":
            txt, corpo, cab = tabela_md(el)
            md.append(txt + "\n")
            cab_l = [c.lower() for c in cab]
            for l in corpo:
                d = dict(zip(cab_l, l))
                linhas_csv.append({
                    "tabela": tabela_atual,
                    "coluna": d.get("coluna", l[0]),
                    "tipo": d.get("tipo", ""),
                    "descricao": d.get("descrição", d.get("descricao", l[-1])),
                })

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dicionario_nexus.md").write_text("\n".join(md), encoding="utf-8")
    with open(OUT / "dicionario_nexus.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tabela", "coluna", "tipo", "descricao"])
        w.writeheader()
        w.writerows(linhas_csv)
    print(f"OK: {len(linhas_csv)} colunas descritas -> {OUT/'dicionario_nexus.md'} e .csv")
    from collections import Counter
    print(Counter(l["tabela"] for l in linhas_csv))


if __name__ == "__main__":
    main()
