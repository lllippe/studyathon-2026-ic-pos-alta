"""Gera o pôster científico A0 (Entrega 1) do Time 01 — Study-a-thon DASA 2026.

Lê SOMENTE CSVs agregados (células <10 já suprimidas pelo Agente 1) das
investigações 002 e 003 e escreve `entregas/C_poster/poster.html`, com os
gráficos em SVG inline (vetoriais). O PDF e o PNG de pré-visualização são
gerados depois com o Edge headless (ver entregas/C_poster/README.md).

Nunca lê dados/nexus/. Só biblioteca padrão do Python.

Uso (WSL):
  wsl -d Ubuntu -- bash -lc "cd /mnt/f/Claude/study-athon-dasa && ~/.venvs/dasa/bin/python src/poster_build.py"
"""
from __future__ import annotations

import csv
import html
from html.parser import HTMLParser
import math
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
D2 = RAIZ / "dados" / "2026-12-05_002_ic-lacuna-acesso-pos-alta"
D3 = RAIZ / "dados" / "2026-12-05_003_ic-modelo-priorizacao"
SAIDA = RAIZ / "entregas" / "C_poster" / "poster.html"

# Paleta (validada com a skill dataviz: azul x coral, todas as checagens PASS)
NAVY = "#0A1240"
CORAL = "#E8613C"
CORAL_CLARO = "#F6B9A6"
AZUL = "#257de0"
AZUL_CLARO = "#9dc8f7"
TINTA = "#191919"
TINTA2 = "#566070"
GRADE = "#e3e7ec"
EIXO = "#b4bcc8"
FUNDO = "#EAF4FD"


# ----------------------------------------------------------------- leitura
def ler(caminho: Path) -> list[dict]:
    """Lê CSV agregado ignorando a linha de atribuição que começa com '#'."""
    with open(caminho, encoding="utf-8") as f:
        linhas = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(linhas))


def inteiro(s: str) -> int | None:
    """'7.484' ou '20,480' -> int; '<10' -> None."""
    s = (s or "").strip()
    if not s or s.startswith("<"):
        return None
    return int(s.replace(".", "").replace(",", ""))


RE_PCT = re.compile(r"([\d,\.]+)%\s*\(([\d,\.]+)[–-]([\d,\.]+)\)")


def pct(s: str):
    """'79,2% (78,3–80,1)' -> (79.2, 78.3, 80.1); 'supr.' -> None."""
    m = RE_PCT.search(s or "")
    if not m:
        return None
    return tuple(float(x.replace(",", ".")) for x in m.groups())


def br(x: float, d: int = 1) -> str:
    """Formata número no padrão brasileiro."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def n_br(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def esc(s: str) -> str:
    return html.escape(s, quote=False)


# ----------------------------------------------------------------- dados
def carregar() -> dict:
    D: dict = {}
    # Cascata cumulativa (pedido 13)
    for r in ler(D2 / "agente1_13_cascata_cumulativa.csv"):
        if r["coorte"].startswith("PCDT") and r["subgrupo"] == "todos" and r["janela_meses"] == "3":
            D["n_base"] = inteiro(r["n_base"])
            D["dapa"] = pct(r["Dapagliflozina (CID I50) — %"])
            D["sac"] = pct(r["Sacubitril-valsartana — %"])
            D["qq"] = pct(r["Qualquer um dos dois — %"])
            D["qq_n"] = inteiro(r["Qualquer um dos dois — n"])
            D["cardio3"] = pct(r["Consulta com cardiologista — %"])
        if r["coorte"].startswith("PCDT") and r["subgrupo"] == "todos" and r["janela_meses"] == "6":
            D["qq6"] = pct(r["Qualquer um dos dois — %"])
        if r["coorte"].startswith("PCDT") and r["subgrupo"].startswith("sem diabetes") and r["janela_meses"] == "3":
            D["qq_semdm"] = pct(r["Qualquer um dos dois — %"])
            D["dapa_semdm"] = pct(r["Dapagliflozina (CID I50) — %"])
        if r["coorte"].startswith("original") and r["subgrupo"] == "todos" and r["janela_meses"] == "3":
            D["orig_qq"] = pct(r["Qualquer um dos dois — %"])
    # Exames por janela (pedido 14)
    for r in ler(D2 / "agente1_14_exames_por_janela.csv"):
        if r["janela"].startswith("(d)"):
            D["eco"] = pct(r["ecocardiograma_pct_ic95"])
            D["bnp"] = pct(r["BNP/NT-proBNP_pct_ic95"])
            D["cardio"] = pct(r["cardiologista (CBO)_pct_ic95"])
        if r["janela"].startswith("(a) durante"):
            D["eco_int"] = pct(r["ecocardiograma_pct_ic95"])
    # Fluxograma PCDT (pedido 11) e original (pedido 1)
    fl = {r["etapa"].strip(): inteiro(r["n"]) for r in ler(D2 / "agente1_11_fluxograma.csv")}
    D["fl_washout"] = fl["Pacientes com 1ª AIH I50 desde 2022-07 e washout de 6 m (todas as altas)"]
    D["fl_janela"] = fl["com alta do episódio entre 2024-10-01 e 2025-09-30"]
    D["fl_obito"] = fl["excluídos: óbito no episódio índice"]
    D["fl_pcdt"] = fl["COORTE PCDT (alta viva 10/2024–09/2025)"]
    fo = {r["etapa"].strip(): inteiro(r["n"]) for r in ler(D2 / "agente1_1_fluxograma.csv")}
    D["n_orig"] = fo["COORTE FINAL (pacientes = internações índice)"]
    # UF (pedido 13, PCDT, 3 meses, qualquer um dos dois)
    ufs, supr = [], []
    for r in ler(D2 / "agente1_13_cascata_uf.csv"):
        if r["coorte"].startswith("PCDT") and r["janela_meses"] == "3":
            n = inteiro(r["n_base"])
            p = pct(r["pct_any"])
            if n is None or n < 30:
                continue
            if p is None:
                supr.append(r["uf"])
            else:
                ufs.append((r["uf"], n, p))
    D["uf"] = sorted(ufs, key=lambda x: (-x[2][0], x[0]))
    D["uf_supr"] = sorted(supr)
    # Região (pedido 13) e Norte dapagliflozina
    reg = {}
    for r in ler(D2 / "agente1_13_cascata_regiao.csv"):
        if r["coorte"].startswith("PCDT") and r["janela_meses"] == "3":
            reg[r["regiao"]] = (inteiro(r["n_base"]), pct(r["pct_any"]), r["n_dapa"], inteiro(r["n_dapa"]))
    D["regiao"] = reg
    # Demografia (pedido 13)
    dem = {}
    for r in ler(D2 / "agente1_13_dispensacao_demografia.csv"):
        if r["coorte"].startswith("PCDT") and r["variavel"] in ("sexo", "faixa"):
            dem[(r["variavel"], r["categoria"])] = (inteiro(r["n_base"]), pct(r["pct_qualquer"]))
    D["dem"] = dem
    # Mês da alta (pedido 11)
    D["mes"] = [
        (r["mes_alta"], pct(r["pct3m_qualquer"]), pct(r["pct3m_dapa_i50"]), inteiro(r["n_qualquer"]))
        for r in ler(D2 / "agente1_11_dispensacao_mes_alta.csv")
    ]
    # Robustez (pedido 15)
    for r in ler(D2 / "agente1_15_dispensacao_robusto_pcdt.csv"):
        if r["subgrupo"] == "todos":
            chave = {"critério cumprido antes do índice (robusto)": "rob", "restante": "rest", "total": "tot"}[r["grupo"]]
            D[f"{chave}_n"] = inteiro(r["n"])
            D[f"{chave}_qq"] = pct(r["qualquer_um_3m_pct_ic95"])
        if r["subgrupo"].startswith("sem diabetes") and r["grupo"].startswith("critério"):
            D["rob_semdm_qq"] = pct(r["qualquer_um_3m_pct_ic95"])
    # Desfechos (pedido 5)
    for r in ler(D2 / "agente1_5_reinternacao_30_90d.csv"):
        if r["desfecho"] == "reinternação qualquer causa 90 d":
            D["reint90"] = pct(r["pct_ic95"])
        if r["desfecho"] == "reinternação por IC 90 d":
            D["reint90_ic"] = pct(r["pct_ic95"])
    for r in ler(D2 / "agente1_5_desfechos_landmark.csv"):
        if r["analise"] == "landmark janela 3m" and r["grupo"] == "c_nao_recebeu":
            D["c_n"] = inteiro(r["n"])
            D["c_reint"] = pct(r["reint_qualquer"])
            D["c_obito"] = pct(r["obito_hosp"])
        if r["analise"].startswith("landmark 3m — só") and r["grupo"] == "b_iniciou":
            D["rob_b_reintic"] = pct(r["reint_IC"])
        if r["analise"].startswith("landmark 3m — só") and r["grupo"] == "c_nao_recebeu":
            D["rob_c_reintic"] = pct(r["reint_IC"])
    # Cox (pedidos 7 e 16)
    cox = {}
    for r in ler(D2 / "agente1_7_cox_hr.csv"):
        if r["modelo"] == "ajustado":
            cox[r["analise"]] = (float(r["HR"]), float(r["IC95_inf"]), float(r["IC95_sup"]), inteiro(r["n"]))
    D["cox"] = cox
    cox16 = {}
    for r in ler(D2 / "agente1_16_cox_reinternacao.csv"):
        if r["modelo"] == "ajustado":
            cox16[(r["populacao"], r["desfecho"])] = (float(r["HR_b_vs_c"]), float(r["IC95_inf"]), float(r["IC95_sup"]))
    D["cox16"] = cox16
    smd = {}
    for r in ler(D2 / "agente1_16_covariaveis_robusto.csv"):
        smd[r["covariavel"]] = float(r["diferenca_padronizada_SMD"])
    D["smd_idade"] = smd["idade (anos)"]
    # Cenário econômico (pedido 10): central, 100%
    for r in ler(D2 / "agente1_10_cenarios_faixas.csv"):
        if r["cobertura_alvo"].startswith("(iii)") and r["faixa"] == "central":
            D["cen_econ"] = float(r["economia_internacoes_R$"])
            D["cen_custo"] = float(r["custo_adicional_farmaco_R$"])
    # Modelo (003)
    for r in ler(D3 / "agente1_3_metricas_teste.csv"):
        D.setdefault("modelo", {})[r["modelo"]] = r
    for r in ler(D3 / "agente1_4_concentracao_risco.csv"):
        if r["modelo"].startswith("Logística") and r["top_%_maior_risco"] == "20":
            D["top20"] = float(r["%_dos_eventos"])
    fl3 = ler(D3 / "agente1_2_fluxograma.csv")
    D["fl3"] = {r[list(r.keys())[0]].strip(): r for r in fl3}
    for r in ler(D3 / "agente1_1_censura_silenciosa.csv"):
        if r["grupo"] == "Total":
            D["censura12"] = pct(r["sem_registro_12 meses"])
    return D


# ----------------------------------------------------------------- SVG util
def t(x, y, s, size=26, fill=TINTA, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" {extra}>{esc(s)}</text>')


def svg(w, h, corpo, titulo):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{esc(titulo)}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="Segoe UI, Arial, sans-serif">'
            f'<title>{esc(titulo)}</title>{corpo}</svg>')


def barra_h(x0, y, largura, altura, cor):
    """Barra horizontal com ponta arredondada de 4 px só no fim (ancorada na base)."""
    if largura <= 0:
        return ""
    r = min(4, largura)
    return (f'<path d="M{x0},{y} h{largura - r:.1f} q{r},0 {r},{r} v{altura - 2 * r:.1f} '
            f'q0,{r} {-r},{r} h{-(largura - r):.1f} z" fill="{cor}"/>')


# ----------------------------------------------------------------- gráficos
def g_esperado_observado(D, W=916):
    """Faixa esperada (literatura) x observado (coorte) x subgrupo robusto."""
    x0, x1 = 330, W - 40
    esc_x = lambda v: x0 + (x1 - x0) * v / 60
    linhas = [
        ("Literatura", "perfil p/ a terapia (referência)", None),
        ("Registrado", "coorte (n = " + n_br(D["n_base"]) + ")", D["qq"]),
        ("Registrado", "sensibilidade (n = " + n_br(D["rob_n"]) + ")", D["rob_qq"]),
    ]
    h_l = 80
    topo = 6
    c = []
    for v in range(0, 61, 20 if W < 900 else 10):
        X = esc_x(v)
        c.append(f'<line x1="{X}" x2="{X}" y1="{topo}" y2="{topo + h_l * 3}" stroke="{GRADE}" stroke-width="2"/>')
        c.append(t(X, topo + h_l * 3 + 34, f"{v}%", 24, TINTA2, "middle"))
    for i, (rot, sub, p) in enumerate(linhas):
        y = topo + i * h_l + h_l / 2
        c.append(t(0, y - 4, rot, 26, NAVY, weight=700))
        c.append(t(0, y + 24, sub, 20, TINTA2))
        if p is None:
            a, b = esc_x(32), esc_x(59)
            c.append(f'<rect x="{a}" y="{y - 24}" width="{b - a}" height="48" rx="6" fill="url(#hach)" stroke="{NAVY}" stroke-width="2"/>')
            c.append(t((a + b) / 2, y + 10, "32–59%", 28, NAVY, "middle", 800))
        else:
            v, lo, hi = p
            c.append(barra_h(x0, y - 24, esc_x(v) - x0, 48, CORAL))
            c.append(f'<line x1="{esc_x(lo)}" x2="{esc_x(hi)}" y1="{y}" y2="{y}" stroke="{NAVY}" stroke-width="3"/>')
            c.append(t(esc_x(hi) + 14, y + 10, f"{br(v)}% ({br(lo)}–{br(hi)})", 27, TINTA, weight=700))
    c.append(t(x0, topo + h_l * 3 + 66, "% com a terapia do PCDT em ≤3 meses (IC 95%)", 21, TINTA2))
    defs = (f'<defs><pattern id="hach" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="14" height="14" fill="#dfe3f0"/><line x1="0" y1="0" x2="0" y2="14" stroke="{NAVY}" stroke-width="3" opacity=".35"/></pattern></defs>')
    H = topo + h_l * 3 + 76
    return svg(W, H, defs + "".join(c), "Referência da literatura versus acesso registrado na coorte")


def g_cascata(D, W=916):
    linhas = [
        ("Ecocardiograma", D["eco"], AZUL),
        ("Consulta com cardiologista", D["cardio"], AZUL),
        ("BNP/NT-proBNP registrado", D["bnp"], AZUL),
        ("Dapagliflozina (CID I50)", D["dapa"], CORAL),
        ("Sacubitril-valsartana", D["sac"], CORAL),
        ("Qualquer um dos dois", D["qq"], CORAL),
    ]
    x0, x1 = 360, W - 150
    ex = lambda v: x0 + (x1 - x0) * v / 100
    h_l, topo = 54, 10
    c = []
    for v in range(0, 101, 25):
        X = ex(v)
        c.append(f'<line x1="{X}" x2="{X}" y1="{topo - 6}" y2="{topo + h_l * 6 + 18}" stroke="{GRADE}" stroke-width="2"/>')
        c.append(t(X, topo + h_l * 6 + 52, f"{v}%", 24, TINTA2, "middle"))
    # separador avaliação | dispensação
    ysep = topo + h_l * 3 + 8
    c.append(f'<line x1="0" x2="{W}" y1="{ysep}" y2="{ysep}" stroke="{EIXO}" stroke-width="2" stroke-dasharray="6 6"/>')
    for i, (rot, p, cor) in enumerate(linhas):
        y = topo + i * h_l + (16 if i >= 3 else 0)
        v, lo, hi = p
        negrito = 700 if i in (0, 5) else 400
        c.append(t(x0 - 16, y + 31, rot, 25, NAVY if i < 5 else CORAL, "end", 700 if i == 5 else negrito))
        c.append(barra_h(x0, y + 6, ex(v) - x0, 36, cor))
        c.append(f'<line x1="{ex(lo)}" x2="{ex(hi)}" y1="{y + 24}" y2="{y + 24}" stroke="{NAVY}" stroke-width="3"/>')
        c.append(t(ex(max(v, hi)) + 12, y + 34, f"{br(v)}%", 28, TINTA, weight=800))
    # rótulo do gargalo
    yb = topo + 3 * h_l + 16
    bx = ex(28)
    c.append(f'<rect x="{bx}" y="{yb + 8}" width="{W - bx - 4}" height="132" rx="12" fill="#fff4ef" stroke="{CORAL}" stroke-width="3"/>')
    c.append(t(bx + 18, yb + 48, "GARGALO", 26, CORAL, weight=800))
    c.append(t(bx + 18, yb + 84, f"{br(100 - D['qq'][0])}% sem dispensação", 24, TINTA))
    c.append(t(bx + 18, yb + 116, "e sem registro de justificativa", 24, TINTA, weight=700))
    H = topo + h_l * 6 + 62
    return svg(W, H, "".join(c), "Cascata de cuidado após a alta por IC")


def g_uf(D, W=916):
    ufs = D["uf"]
    x0, x1 = 210, W - 230
    vmax = 40
    ex = lambda v: x0 + (x1 - x0) * min(v, vmax) / vmax
    h_l, topo = 33, 34
    c = []
    n = len(ufs)
    for v in range(0, vmax + 1, 10):
        X = ex(v)
        c.append(f'<line x1="{X}" x2="{X}" y1="{topo}" y2="{topo + h_l * n}" stroke="{GRADE}" stroke-width="2"/>')
        c.append(t(X, topo + h_l * n + 34, f"{v}%", 24, TINTA2, "middle"))
    xb = ex(D["qq"][0])
    c.append(f'<line x1="{xb}" x2="{xb}" y1="{topo - 4}" y2="{topo + h_l * n}" stroke="{NAVY}" stroke-width="3" stroke-dasharray="8 6"/>')
    c.append(t(xb + 8, topo - 12, f"coorte {br(D['qq'][0])}%", 22, NAVY, weight=700))
    for i, (uf, nn, (v, lo, hi)) in enumerate(ufs):
        y = topo + i * h_l + h_l / 2
        c.append(t(0, y + 9, uf, 26, NAVY, weight=700))
        c.append(t(x0 - 14, y + 9, f"n={n_br(nn)}", 21, TINTA2, "end"))
        c.append(f'<line x1="{ex(lo)}" x2="{ex(hi)}" y1="{y}" y2="{y}" stroke="{CORAL_CLARO}" stroke-width="8" stroke-linecap="round"/>')
        c.append(f'<circle cx="{ex(v)}" cy="{y}" r="11" fill="{CORAL}" stroke="#fff" stroke-width="2"/>')
        c.append(t(x1 + 24, y + 9, f"{br(v)}% ({br(lo)}–{br(hi)})", 22, TINTA))
    H = topo + h_l * n + 48
    return svg(W, H, "".join(c), "Terapia do PCDT em 3 meses por UF")


def g_mes(D, W=916):
    meses = D["mes"]
    x0, x1, y0, y1 = 70, W - 230, 30, 240
    vmax = 14
    ex = lambda i: x0 + (x1 - x0) * i / (len(meses) - 1)
    ey = lambda v: y1 - (y1 - y0) * v / vmax
    c = []
    for v in range(0, vmax + 1, 2):
        c.append(f'<line x1="{x0}" x2="{x1}" y1="{ey(v)}" y2="{ey(v)}" stroke="{GRADE}" stroke-width="2"/>')
        c.append(t(x0 - 12, ey(v) + 8, f"{v}%", 22, TINTA2, "end"))
    # mês possivelmente incompleto
    xi = ex(len(meses) - 1)
    c.append(f'<rect x="{xi - 22}" y="{y0}" width="44" height="{y1 - y0}" fill="#eef0f4"/>')
    # banda IC qualquer
    sup = " ".join(f"{ex(i):.1f},{ey(m[1][2]):.1f}" for i, m in enumerate(meses))
    inf = " ".join(f"{ex(i):.1f},{ey(m[1][1]):.1f}" for i, m in reversed(list(enumerate(meses))))
    c.append(f'<polygon points="{sup} {inf}" fill="{CORAL}" opacity=".16"/>')
    pq = " ".join(f"{ex(i):.1f},{ey(m[1][0]):.1f}" for i, m in enumerate(meses))
    pd_ = " ".join(f"{ex(i):.1f},{ey(m[2][0]):.1f}" for i, m in enumerate(meses))
    c.append(f'<polyline points="{pq}" fill="none" stroke="{CORAL}" stroke-width="4"/>')
    c.append(f'<polyline points="{pd_}" fill="none" stroke="{NAVY}" stroke-width="3" stroke-dasharray="10 7"/>')
    for i, m in enumerate(meses):
        c.append(f'<circle cx="{ex(i)}" cy="{ey(m[1][0])}" r="8" fill="{CORAL}" stroke="#fff" stroke-width="2"/>')
        c.append(f'<circle cx="{ex(i)}" cy="{ey(m[2][0])}" r="6" fill="#fff" stroke="{NAVY}" stroke-width="3"/>')
    nomes = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    for i, m in enumerate(meses):
        c.append(t(ex(i), y1 + 30, nomes[int(m[0][5:7]) - 1], 18 if W < 900 else 21, TINTA2, "middle"))
    c.append(t(ex(1), y1 + 60, "2024", 21, TINTA2, "middle", 700))
    c.append(t(ex(7), y1 + 60, "2025", 21, TINTA2, "middle", 700))
    # rótulos diretos
    ult = meses[-2]
    c.append(t(x1 + 30, ey(ult[1][0]) - 2, "Qualquer um", 22, TINTA, weight=700))
    c.append(t(x1 + 30, ey(ult[1][0]) + 24, "dos dois", 22, TINTA, weight=700))
    c.append(t(x1 + 30, ey(ult[2][0]) + 34, "Dapagliflozina", 22, TINTA))
    c.append(t(x1 + 30, ey(ult[2][0]) + 60, "(CID I50), tracejada", 22, TINTA))
    c.append(t(xi, y0 - 8, "incompleto?", 20, TINTA2, "middle"))
    H = y1 + 72
    return svg(W, H, "".join(c), "Dispensação em 3 meses por mês da alta")


def g_desig(D, W=916):
    dem, reg = D["dem"], D["regiao"]
    grupos = [
        ("Sexo", [("Mulheres", dem[("sexo", "FEMININO")][1]), ("Homens", dem[("sexo", "MASCULINO")][1])]),
        ("Idade", [(k, dem[("faixa", k)][1]) for k in ("18–49", "50–64", "65–75", "76+")]),
        ("Região", sorted([(k, reg[k][1]) for k in reg], key=lambda x: -(x[1][0] if x[1] else -1))),
    ]
    x0, x1 = 300, W - 170
    vmax = 25
    ex = lambda v: x0 + (x1 - x0) * v / vmax
    c, y = [], 6
    for g, itens in grupos:
        c.append(t(0, y + 30, g, 25, NAVY, weight=800))
        for rot, p in itens:
            c.append(t(x0 - 14, y + 30, rot, 23, TINTA, "end"))
            if p is None:
                nd = reg["Norte"][3]
                c.append(t(x0 + 6, y + 30, f"supr. (<10); dapagliflozina 0/{n_br(reg['Norte'][0])}" if nd == 0 else "supr. (<10)", 21, TINTA2))
            else:
                v, lo, hi = p
                c.append(barra_h(x0, y + 10, ex(v) - x0, 26, CORAL))
                c.append(f'<line x1="{ex(lo)}" x2="{ex(hi)}" y1="{y + 23}" y2="{y + 23}" stroke="{NAVY}" stroke-width="2.5"/>')
                c.append(t(ex(hi) + 10, y + 32, f"{br(v)}%", 23, TINTA, weight=700))
            y += 33
        y += 8
    return svg(W, y + 4, "".join(c), "Desigualdades na dispensação")


def g_forest(D, W=916):
    cox, c16 = D["cox"], D["cox16"]
    linhas = [
        ("Composto*, coorte toda", cox["principal (janela 3m)"][:3]),
        ("Composto*, sensibilidade", cox["sensibilidade: só critério Nexus cumprido antes do índice (3m)"][:3]),
        ("Reinternação qualquer causa, sensib.", c16[("subgrupo robusto", "reinternação qualquer causa")]),
    ]
    x0, x1 = 430, W - 30
    lo_, hi_ = 0.4, 1.5
    ex = lambda v: x0 + (x1 - x0) * (math.log(v) - math.log(lo_)) / (math.log(hi_) - math.log(lo_))
    h_l, topo = 58, 8
    c = []
    for v in (0.5, 0.7, 1.0, 1.3):
        c.append(f'<line x1="{ex(v)}" x2="{ex(v)}" y1="{topo}" y2="{topo + h_l * 3}" stroke="{NAVY if v == 1 else GRADE}" stroke-width="{3 if v == 1 else 2}"/>')
        c.append(t(ex(v), topo + h_l * 3 + 30, br(v, 1), 22, TINTA2, "middle"))
    for i, (rot, (hr, lo, hi)) in enumerate(linhas):
        y = topo + i * h_l + h_l / 2
        c.append(t(0, y - 2, rot, 22, NAVY, weight=700))
        c.append(t(0, y + 24, f"HR {br(hr, 2)} ({br(lo, 2)}–{br(hi, 2)})", 22, TINTA))
        c.append(f'<line x1="{ex(lo)}" x2="{ex(hi)}" y1="{y}" y2="{y}" stroke="{NAVY}" stroke-width="3"/>')
        c.append(f'<rect x="{ex(hr) - 10}" y="{y - 10}" width="20" height="20" fill="{NAVY}"/>')
    c.append(t(x0, topo + h_l * 3 + 58, "HR ajustado (escala log)", 20, TINTA2))
    return svg(W, topo + h_l * 3 + 66, "".join(c), "Associação terapia e desfechos")


# ----------------------------------------------------------------- HTML
LIMITE_CARACTERES = 3400  # regra oficial: até 3.500; meta da equipe: <= 3.300

CSS = f"""
@page {{ size: 841mm 1189mm; margin: 0 }}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
html, body {{ margin: 0; padding: 0; width: 841mm; height: 1189mm; background: {FUNDO} }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 32pt; line-height: 1.26; color: {TINTA} }}
.pg {{ width: 841mm; height: 1189mm; overflow: hidden; padding: 14mm 16mm 9mm; display: flex; flex-direction: column; gap: 8mm }}
h1, h2, h3 {{ color: {NAVY}; margin: 0 }}
.card {{ background: #fff; border-radius: 7mm; padding: 7mm 9mm; box-shadow: 0 0.6mm 2mm rgba(10,18,64,.08) }}
.col > .card + .card {{ margin-top: 8mm }}
h2 {{ font-size: 56pt; font-weight: 800; display: flex; align-items: center; gap: 4mm; margin-bottom: 3.5mm; line-height: 1.05 }}
h2 .n {{ display: inline-grid; place-items: center; width: 18mm; height: 18mm; border-radius: 50%; background: {NAVY}; color: #fff; font-size: 32pt; flex: none }}
h2 .n.c {{ background: {CORAL} }}
h3 {{ font-size: 36pt; font-weight: 800; margin: 4mm 0 1.5mm }}
p {{ margin: 0 0 2.5mm }}
ul {{ margin: 0 0 2mm; padding-left: 8mm }}
li {{ margin: 0 0 2mm }}
b, strong {{ color: {NAVY} }}
.fonte {{ font-size: 25pt; color: {TINTA2}; margin-top: 1mm }}
.topo .kick {{ font-size: 28pt; font-weight: 800; color: {CORAL}; letter-spacing: .04em }}
.titulo {{ font-size: 86pt; font-weight: 800; line-height: 1.02; color: {NAVY}; margin: 2mm 0 3mm; letter-spacing: -.01em }}
.titulo .st {{ display: block; color: {CORAL}; font-size: 58pt; margin-top: 2mm }}
.autores {{ font-size: 29pt; color: {NAVY} }}
.autores .inst {{ color: {TINTA2}; font-size: 25pt }}
.principal {{ border-left: 6mm solid {CORAL} }}
.principal h2 {{ margin-bottom: 2mm }}
.principal p {{ font-size: 50pt; line-height: 1.2; color: {NAVY}; font-weight: 600; margin: 0 }}
.principal em {{ font-style: normal; color: {CORAL}; font-weight: 800 }}
.excl {{ display: inline-grid; place-items: center; width: 18mm; height: 18mm; border-radius: 50%; background: {CORAL}; color: #fff; font-size: 34pt; font-weight: 900 }}
.story {{ display: grid; grid-template-columns: repeat(6, 1fr) }}
.q {{ position: relative; background: {FUNDO}; border-radius: 5mm; padding: 4.5mm 5mm; margin-right: 9mm }}
.q:last-child {{ margin-right: 0 }}
.q:not(:last-child)::after {{ content: ""; position: absolute; right: -8mm; top: 42%; border: 4mm solid transparent; border-left: 5.5mm solid {NAVY} }}
.q .tt {{ font-size: 34pt; font-weight: 800; color: {NAVY}; line-height: 1.1; display: flex; gap: 3mm; align-items: center }}
.q .tt i {{ font-style: normal; display: inline-grid; place-items: center; width: 10mm; height: 10mm; border-radius: 50%; background: {NAVY}; color: #fff; font-size: 20pt; flex: none }}
.q .big {{ font-size: 94pt; font-weight: 800; color: {AZUL}; line-height: 1.05; margin-top: 2mm }}
.q .big.n {{ color: {NAVY}; font-size: 80pt }}
.q .ds {{ font-size: 29pt; line-height: 1.2; margin-top: 2mm }}
.q.gar {{ background: #fff1eb; outline: 1.8mm solid {CORAL} }}
.q.gar .big, .q.gar .tt {{ color: {CORAL} }}
.q.gar .tt i {{ background: {CORAL} }}
.q.dep {{ background: #fff; outline: 1.2mm dashed {TINTA2}; outline-offset: -1.2mm }}
.q.dep .big {{ color: {NAVY} }}
.q.gar::after {{ display: none }}
.hl {{ padding-left: 8mm; margin: 0 0 2mm }}
.hl li {{ margin-bottom: 2.5mm }}
.hl li::marker {{ color: {CORAL} }}
.selo {{ display: inline-block; background: {CORAL}; color: #fff; font-weight: 800; font-size: 26pt; border-radius: 99px; padding: .8mm 4.5mm; margin-top: 2.5mm }}
.barrinha {{ height: 4.5mm; background: #dbe6f3; border-radius: 2mm; margin-top: 2mm; overflow: hidden }}
.barrinha i {{ display: block; height: 100%; background: {AZUL}; border-radius: 0 2mm 2mm 0 }}
.q.gar .barrinha i {{ background: {CORAL} }}
.g3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8mm; flex: 1; min-height: 0 }}
.col {{ display: flex; flex-direction: column; min-height: 0 }}
.col > .card.grow {{ flex: 1 }}
.picot {{ display: grid; grid-template-columns: 14mm 1fr; gap: 2.5mm 4mm; align-items: start }}
.picot .l {{ background: {NAVY}; color: #fff; font-weight: 900; border-radius: 2.5mm; display: grid; place-items: center; height: 12mm; font-size: 25pt }}
.code {{ font-family: Consolas, monospace; font-size: 28pt }}
.aviso {{ background: #fff1eb; border-left: 3mm solid {CORAL}; padding: 2.5mm 4mm; font-weight: 700; color: {NAVY}; border-radius: 0 3mm 3mm 0; margin: 3mm 0 }}
.ind {{ border: 1.3mm solid {NAVY}; border-radius: 5mm; padding: 4mm 5mm; margin: 2mm 0 3mm }}
.ind .nome {{ font-weight: 800; color: {NAVY} }}
.acoes {{ padding-left: 9mm; margin: 0 }}
.refs {{ font-size: 29pt; line-height: 1.25; padding-left: 9mm; margin: 0 }}
.glos {{ font-size: 27pt; line-height: 1.3 }}
.glos b {{ color: {CORAL} }}
.rodape {{ font-size: 18pt; color: {TINTA2}; line-height: 1.25; display: flex; justify-content: space-between; gap: 10mm }}
.rodape b {{ color: {NAVY} }}
"""


def html_poster(D) -> str:
    qq, rob = D["qq"], D["rob_qq"]
    um_em = round(100 / qq[0])  # "cerca de 1 em cada 13"
    m_log = D["modelo"]["Logística (spline de idade)"]
    auc = br(float(m_log["AUC_12m_teste"]), 3)
    W = 700  # largura dos gráficos de coluna (escala ~1,25 => rótulos maiores)

    def frame(k, tt, big, ds, cls="", barra=None, n_big=False, extra=""):
        b = f'<div class="barrinha"><i style="width:{barra:.1f}%"></i></div>' if barra is not None else ""
        return (f'<div class="q {cls}"><div class="tt"><i>{k}</i>{tt}</div>'
                f'<div class="big{" n" if n_big else ""}">{big}</div>{b}<div class="ds">{ds}</div>{extra}</div>')

    story = "".join([
        frame(1, "Internação", n_br(D["fl_janela"]), "1ª por IC, 10/2024–09/2025", n_big=True),
        frame(2, "Alta", n_br(D["n_base"]), "sem uso prévio da terapia", n_big=True, barra=100),
        frame(3, "Avaliação", f"{br(D['eco'][0])}%", "com ecocardiograma", barra=D["eco"][0]),
        frame(4, "BNP", f"{br(D['bnp'][0])}%", "com BNP registrado", barra=D["bnp"][0]),
        frame(5, "Terapia do PCDT", f"{br(qq[0])}%", "pelo CEAF em ≤3 meses", cls="gar", barra=qq[0],
              extra=f'<div class="selo">{br(100 - qq[0])}% sem dispensação registrada</div>'),
        frame(6, "E depois · outra coorte", f"{br(D['reint90'][0])}%",
              f"<b>2022–24*</b>: reinternam em 90 dias; sem terapia, em 12 m: {br(D['c_reint'][0], 0)}% reinternam, {br(D['c_obito'][0], 0)}% óbito hospitalar", cls="dep"),
    ])

    return f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Pôster — Da alta à farmácia (IC no SUS) · Time 01 · Study-a-thon 2026</title>
<style>{CSS}</style></head>
<body><div class="pg">

<header class="topo">
  <div class="kick">STUDY-A-THON 2026 · TIME 01 · Brisotti Pellizzari</div>
  <h1 class="titulo">Da alta à farmácia: a cascata de cuidado após a internação por insuficiência cardíaca no SUS<span class="st">— uma transição que ninguém monitora</span></h1>
  <div class="autores"><b>Alyne Doriguello Brisotti Pellizzari</b> (médica pediatra) · <b>Felipe Rosseto Pellizzari</b> (Engenharia da Computação)
  <span class="inst">&nbsp;·&nbsp; Time 01 — Study-a-thon RWE Brasil 2026</span></div>
</header>

<section class="card principal" data-sec="Mensagem principal">
  <h2><span class="excl">!</span>Mensagem principal</h2>
  <p>“A literatura indica que cerca de <em>1 em cada 3</em> pacientes com IC (32–59%) tem o perfil para a terapia do PCDT; na nossa coorte, só cerca de <em>1 em cada {um_em}</em> ({br(qq[0])}%) teve dispensação registrada pelo CEAF em até 3 meses após a alta. Não há registro do motivo para os demais; a magnitude depende da elegibilidade individual, ausente na base.”</p>
</section>

<section class="card" data-sec="5 Retrato da afecção">
  <h2><span class="n c">5</span>Retrato da afecção: a jornada agregada após a alta</h2>
  <div class="story">{story}</div>
  <div class="fonte">Jornada agregada (não individual). Etapas 3–5: % das {n_br(D['n_base'])} altas. *Coorte 2022–24 (n = {n_br(D['n_orig'])}), com 12 m de seguimento.</div>
</section>

<section class="g3">
  <div class="col">
    <div class="card" data-sec="1 Contexto">
      <h2><span class="n">1</span>Contexto</h2>
      <ul>
        <li>PCDT 2024 (CONITEC 808): dapagliflozina e sacubitril-valsartana pelo CEAF, com LME, eco e BNP.</li>
        <li>Consulta pública: acesso ao BNP “precário e impeditivo”.</li>
        <li>Nenhum painel público liga alta e dispensação.</li>
      </ul>
    </div>
    <div class="card" data-sec="2 Pergunta (PICOT)">
      <h2><span class="n">2</span>Pergunta (PICOT)</h2>
      <div class="picot">
        <div class="l">P</div><div>Adultos na 1ª internação por IC (I50), sem uso prévio; altas 10/2024–09/2025</div>
        <div class="l">I</div><div>Etapas pós-alta: cardiologista, eco, BNP</div>
        <div class="l">C</div><div>Sem grupo controle: UF, região, sexo, idade</div>
        <div class="l">O</div><div>1ª APAC de dapagliflozina ou sacubitril-valsartana</div>
        <div class="l">T</div><div>3 e 6 meses</div>
      </div>
    </div>
    <div class="card" data-sec="3 Dados e métodos">
      <h2><span class="n">3</span>Dados e métodos</h2>
      <ul>
        <li><b>Estudo descritivo</b>, coorte retrospectiva; Nexus Cardiometabólico (linkage SIA–SIH, 2022–25)</li>
        <li>1ª internação por I50; washout 6 m; transferências fundidas</li>
        <li>SIGTAP: <span class="code">0604820011</span> (com I50), <span class="code">0604830017/25/33</span>, BNP <span class="code">0202010791</span></li>
        <li>IC 95% de Wilson; landmark 3 m; Kaplan-Meier e Cox ajustado (exploratório)</li>
        <li>Sensibilidade ao viés de seleção (incluídos antes da internação)</li>
        <li>Modelo preditivo (logística, LightGBM), validação temporal 2022–23 → 2024</li>
      </ul>
    </div>
    <div class="card grow glos" data-sec="Glossário">
      <h3 style="margin-top:0">Glossário</h3>
      <b>IC</b> insuficiência cardíaca · <b>IC 95%</b> intervalo de confiança · <b>PCDT</b> protocolo clínico · <b>CEAF</b> farmácia especializada · <b>APAC</b> registro da dispensação · <b>LME</b> laudo do medicamento · <b>SIA/SIH</b> sistemas ambulatorial e hospitalar · <b>SIGTAP</b> tabela SUS · <b>FEVE</b> fração de ejeção · <b>BNP/NT-proBNP</b> peptídeos natriuréticos · <b>NYHA</b> classe funcional · <b>HR</b> hazard ratio · <b>AUC</b> área sob a curva
    </div>
  </div>

  <div class="col">
    <div class="card grow" data-sec="4 Resultados">
      <h2><span class="n">4</span>Resultados</h2>
      <h3 style="margin-top:0">A · Literatura × acesso registrado</h3>
      {g_esperado_observado(D, W)}
      <div class="fonte">Refs. 5–6.</div>
      <h3>B · Acesso registrado por UF (3 meses)</h3>
      {g_uf(D, W)}
      <div class="fonte">Suprimidas (&lt;10): {", ".join(D["uf_supr"])}. Diferenças podem refletir acesso, população e registros.</div>
      <h3>C · Implantação, por mês da alta</h3>
      {g_mes(D, W)}
      <h3>D · Acesso registrado por grupo</h3>
      {g_desig(D, W)}
    </div>
  </div>

  <div class="col">
    <div class="card" data-sec="6 Discussão e limitações">
      <h2><span class="n">6</span>Discussão e limitações</h2>
      <ul>
        <li><b>Associação ≠ efeito:</b> na análise de sensibilidade, o HR atenua de 0,70 para 0,91; menos reinternação geral, mas não por IC: confundimento por indicação</li>
      </ul>
      {g_forest(D, W)}
      <ul>
       <li><b>Modelo:</b> AUC {auc}; sem FEVE e BNP, nem priorizar dá</li>
        <li><b>Limitações:</b> Nexus não representativa; dispensação ≠ prescrição; sem FEVE e NYHA; Farmácia Popular fora; só óbito hospitalar; fim de 2025 incompleto</li>
      </ul>
    </div>
    <div class="card" data-sec="7 Conclusão e implicações">
      <h2><span class="n">7</span>Conclusão e implicações</h2>
      <ul class="hl">
        <li>Ruptura na alta: <b>{br(D['eco'][0])}%</b> com eco, <b>{br(D['bnp'][0])}%</b> com BNP, <b>{br(qq[0])}%</b> com a terapia</li>
        <li>Mesmo PCDT, 0% a 26,5% por UF: <b>lacuna de implementação</b></li>
       <li><b>Proposta:</b> indicador mensal por UF de terapia em ≤90 dias; LME, eco e BNP na internação; retorno em 7–14 dias</li>
      </ul>
      <div class="aviso">Não medimos o efeito dessas ações.</div>
      <p><b>Próximo:</b> validar com FEVE e dados identificados; estudar o Ceará.</p>
    </div>
    <div class="card grow" data-sec="8 Referências">
      <h2><span class="n">8</span>Referências</h2>
      <ol class="refs">
        <li>Oliveira JCB. Pharmacoepidemiol Drug Saf 2026</li>
        <li>CONITEC. Relatório 808, 2024</li>
        <li>McMurray. NEJM 2019 (DAPA-HF)</li>
        <li>McMurray. NEJM 2014 (PARADIGM-HF)</li>
        <li>Petersen. Arq Bras Cardiol 2021</li>
        <li>Albuquerque. Arq Bras Cardiol 2015 (BREATHE)</li>
        <li>de Souza. Eur J Heart Fail 2014 (HELEN-II)</li>
      </ol>
    </div>
  </div>
</section>

<footer class="rodape">
  <div><b>Dados:</b> Nexus Cardiometabólico — Study a thon Dasa Brasil 2026, Precision Data, versão 2026.11, sob Termos de Uso de Dados v1.0. Oliveira JCB et al., Pharmacoepidemiol Drug Saf 2026;35(6):e70391, doi:10.1002/pds.70391. A partir de SIA/SIH-DATASUS. Só agregados; células &lt;10 suprimidas.
  <br><b>Bibliotecas:</b> Python 3 · DuckDB 1.5.6 · pandas · NumPy · SciPy · statsmodels 0.15.0 · lifelines 0.30.3 · scikit-learn 1.9.1 · LightGBM 4.7.0 · SHAP 0.51.0.</div>
  <div style="text-align:right;flex:none"><b>Dashboard interativo: lllippe.github.io/studyathon-2026-ic-pos-alta</b><br>Pôster gerado por src/poster_build.py</div>
</footer>

</div></body></html>
"""


# ----------------------------------------------------------------- contagem
class _Contador(HTMLParser):
    """Soma o texto visível dentro de elementos com data-sec, ignorando <svg>."""

    def __init__(self):
        super().__init__()
        self.pilha: list[tuple[str, str | None]] = []
        self.svg = 0
        self.textos: dict[str, list[str]] = {}

    def handle_starttag(self, tag, attrs):
        sec = dict(attrs).get("data-sec")
        self.pilha.append((tag, sec))
        if tag == "svg":
            self.svg += 1

    def handle_endtag(self, tag):
        while self.pilha:
            t_, _ = self.pilha.pop()
            if t_ == "svg":
                self.svg -= 1
            if t_ == tag:
                break

    def handle_data(self, data):
        if self.svg:
            return
        secs = [s for _, s in self.pilha if s]
        if secs:
            self.textos.setdefault(secs[-1], []).append(data)


VOID = {"br", "meta", "img", "hr", "input", "link"}


def contar(html_txt: str) -> dict[str, int]:
    """Caracteres com espaços por seção (espaços em sequência viram um só)."""
    c = _Contador()
    # tags vazias não fecham; removê-las evita desalinhar a pilha
    c.feed(re.sub(r"<(?:%s)\b[^>]*>" % "|".join(VOID), " ", html_txt))
    return {k: len(re.sub(r"\s+", " ", "".join(v)).strip()) for k, v in c.textos.items()}


def main():
    D = carregar()
    h = html_poster(D)
    cont = contar(h)
    total = sum(cont.values())
    print("Caracteres com espaços por seção (sem cabeçalho, rodapé e rótulos dos gráficos):")
    for k, v in cont.items():
        print(f"  {k:<28} {v:>5}")
    print(f"  {'TOTAL':<28} {total:>5}  (limite do script: {LIMITE_CARACTERES}; regra oficial: 3.500)")
    if total > LIMITE_CARACTERES:
        raise SystemExit(f"ERRO: {total} caracteres > {LIMITE_CARACTERES}. Encurte o texto.")
    SAIDA.write_text(h, encoding="utf-8")
    print("gravado:", SAIDA)


if __name__ == "__main__":
    main()
