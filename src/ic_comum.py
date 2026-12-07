"""Utilidades comuns da investigação 002 (IC pós-alta, Nexus): caminhos, supressão de células <10,
IC de Wilson, atribuição obrigatória e gravação de CSV/PNG agregados."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "dados" / "nexus" / "derivados"
OUT = ROOT / "dados" / "2026-12-05_002_ic-lacuna-acesso-pos-alta"

ATRIB = ("Dados: Nexus Cardiometabólico — Study a thon Dasa Brasil 2026, Precision Data, versão 2026.11, "
         "sob Termos de Uso de Dados v1.0. Nexus Cardiometabólico (Precision Data), a partir de SIA/SIH-DATASUS; "
         "Oliveira et al., 2026, doi:10.1002/pds.70391")
ATRIB_CURTA = ("Fonte: Nexus Cardiometabólico (Precision Data, v2026.11, Termos de Uso v1.0), a partir de SIA/SIH-DATASUS, "
               "2022–2025; Oliveira et al., 2026, doi:10.1002/pds.70391. Células <10 suprimidas.")

REGIAO = {**{u: "Norte" for u in "AC AP AM PA RO RR TO".split()},
          **{u: "Nordeste" for u in "AL BA CE MA PB PE PI RN SE".split()},
          **{u: "Centro-Oeste" for u in "DF GO MS MT".split()},
          **{u: "Sudeste" for u in "ES MG RJ SP".split()},
          **{u: "Sul" for u in "PR RS SC".split()}}


def sup(n):
    """Contagem de pessoas -> texto com supressão (<10)."""
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "NA"
    n = int(n)
    return "0" if n == 0 else ("<10" if n < 10 else f"{n:,}".replace(",", "."))


def pct(k, n, dec=1):
    """Percentual; suprimido se numerador ou denominador (pessoas) < 10 (exceto 0)."""
    if n is None or n < 10 or (0 < k < 10):
        return "supr."
    return f"{100 * k / n:.{dec}f}".replace(".", ",")


def wilson(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return lo, hi


def prop_ci(k, n):
    """'x,x% (IC95% a–b)' com supressão."""
    if n < 10 or (0 < k < 10):
        return "supr."
    lo, hi = wilson(k, n)
    f = lambda v: f"{100 * v:.1f}".replace(".", ",")
    return f"{f(k / n)}% ({f(lo)}–{f(hi)})"


def faixa_idade(x):
    return pd.cut(x, [17, 49, 64, 74, 200], labels=["18–49", "50–64", "65–74", "75+"])


def salva_csv(df, nome):
    p = OUT / nome
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(f"# {ATRIB}\n")
        df.to_csv(f, index=False)
    return p


def rodape(fig, extra=""):
    fig.text(0.01, 0.005, (extra + "\n" if extra else "") + ATRIB_CURTA, fontsize=6.5, ha="left", va="bottom",
             color="#444444", wrap=True)


def carrega():
    df = pd.read_parquet(DER / "ic_coorte.parquet")
    df["faixa"] = faixa_idade(df["idade"])
    df["ano_alta"] = pd.to_datetime(df["ep_out"]).dt.year
    df["uf_idx"] = df["uf"].fillna(df["uf_pac"])
    df["regiao"] = df["uf_idx"].map(REGIAO)
    return df


def cobertura(d, col, ks=(3, 6, 12)):
    """Cobertura (1ª dispensação em até k meses) por categoria de `col`, com IC de Wilson e supressão.
    Colunas auxiliares _n, _x3, _p3, _lo, _hi (cobertura em 3 meses, numéricas) para gráficos/mapas."""
    out = []
    for v, gg in d.groupby(col, observed=True, dropna=False):
        n = len(gg)
        r = {"variavel": col, "categoria": "ausente" if pd.isna(v) else str(v), "n_nao_previos": sup(n)}
        for k in ks:
            x = int((gg.m_any.notna() & (gg.m_any <= k)).sum())
            r[f"cob_{k}m"] = prop_ci(x, n)
        x3 = int((gg.m_any.notna() & (gg.m_any <= 3)).sum())
        lo, hi = wilson(x3, n) if n else (np.nan, np.nan)
        r["_n"], r["_x3"], r["_p3"], r["_lo"], r["_hi"] = n, x3, x3 / n if n else np.nan, lo, hi
        out.append(r)
    return pd.DataFrame(out)


def grupo(df, W=3):
    m = df["m_any"]
    g = np.where(df["prev_any"], "a_previo", np.where(m.notna() & (m <= W), "b_iniciou", "c_nao_recebeu"))
    return pd.Series(g, index=df.index)
