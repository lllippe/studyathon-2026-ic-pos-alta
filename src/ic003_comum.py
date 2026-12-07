"""Utilidades da investigação 003 (reaproveita ic_comum da 002): pasta de saída, CSV/PNG agregados com atribuição."""
from pathlib import Path

import numpy as np
import pandas as pd

from ic_comum import ATRIB, ATRIB_CURTA, DER, REGIAO, ROOT, pct, prop_ci, sup, wilson  # noqa: F401

OUT = ROOT / "dados" / "2026-12-05_003_ic-modelo-priorizacao"
OUT.mkdir(exist_ok=True)


def salva_csv(df, nome):
    p = OUT / nome
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(f"# {ATRIB}\n")
        df.to_csv(f, index=False)
    return p


def rodape(fig, extra=""):
    fig.text(0.01, 0.005, (extra + "\n" if extra else "") + ATRIB_CURTA, fontsize=6.5, ha="left", va="bottom",
             color="#444444", wrap=True)


def faixa_idade(x):
    return pd.cut(x, [17, 49, 64, 74, 200], labels=["18–49", "50–64", "65–74", "75+"])


def carrega():
    df = pd.read_parquet(DER / "ic003_coorte.parquet")
    df["faixa"] = faixa_idade(df["idade"])
    df["regiao"] = df["uf"].map(REGIAO)
    m = df["m_any"]
    df["grupo_expo"] = np.where(df["prev_any"], "a_previo", np.where(m.notna() & (m <= 3), "b_iniciou_3m", "c_nao_recebeu_3m"))
    return df
