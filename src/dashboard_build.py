"""Gera o dashboard (Entrega B) do Study-a-thon DASA 2026 — Time 01 (Brisotti Pellizzari).

Lê SOMENTE os CSVs AGREGADOS `agente1_*.csv` das investigações 002 e 003 (células <10 já suprimidas
na origem), monta `entregas/B_dashboard/dados_dashboard.json` e embute esse JSON no template
`src/dashboard_template.html`, produzindo `entregas/B_dashboard/index.html` (arquivo único, offline).

Regras (Termos de Uso Nexus v1.0):
- NUNCA lê dados/nexus/*.parquet nem dados/nexus/derivados/ (não há dado individual aqui).
- Valores "<10" / "supr." continuam suprimidos (None + flag "supr"); nada é recalculado por subtração.
- Todo número exibido sai destes CSVs ou da tabela LITERATURA abaixo (referências dos .md citados).

Uso (WSL ou Windows, só biblioteca padrão):
    python src/dashboard_build.py
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D2 = ROOT / "dados" / "2026-12-05_002_ic-lacuna-acesso-pos-alta"
D3 = ROOT / "dados" / "2026-12-05_003_ic-modelo-priorizacao"
OUT = ROOT / "entregas" / "B_dashboard"
TEMPLATE = Path(__file__).resolve().parent / "dashboard_template.html"

ATRIBUICAO = ("Dados: Nexus Cardiometabólico — Study a thon Dasa Brasil 2026, Precision Data, versão 2026.11, "
              "sob Termos de Uso de Dados v1.0. Oliveira JCB et al., Pharmacoepidemiol Drug Saf 2026;35(6):e70391, "
              "doi:10.1002/pds.70391")

# --------------------------------------------------------------------------------------------
# Leitura e conversão do formato brasileiro
# --------------------------------------------------------------------------------------------

def ler(path: Path) -> list[dict]:
    """Lê CSV agregado; ignora linhas de comentário (# atribuição)."""
    assert "nexus" not in path.parts or path.suffix == ".csv", path
    with path.open(encoding="utf-8-sig", newline="") as f:
        linhas = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(linhas))


def num(s):
    """'7.484' -> 7484; '<10' -> None (suprimido); '' -> None. Aceita também '0.87' (ponto decimal)."""
    if s is None:
        return None
    s = str(s).strip()
    if s in ("", "<10", "supr.", "NA", "—"):
        return None
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):  # milhar brasileiro
        return int(s.replace(".", ""))
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return float(s.replace(",", ".")) if s.count(",") == 1 and "." not in s else float(s)


PCT_RE = re.compile(r"^\s*(-?[\d,\.]+)%\s*(?:\(([\d,\.]+)[–-]([\d,\.]+)\))?\s*$")


def pct(s):
    """'79,2% (78,3–80,1)' -> {'p':79.2,'lo':78.3,'hi':80.1}; 'supr.' -> {'supr':True}."""
    s = (s or "").strip()
    if s in ("", "supr.", "<10"):
        return {"supr": True}
    m = PCT_RE.match(s)
    if not m:
        raise ValueError(f"percentual não reconhecido: {s!r}")
    f = lambda x: float(x.replace(",", ".")) if x else None
    return {"p": f(m.group(1)), "lo": f(m.group(2)), "hi": f(m.group(3))}


def cel(n_txt, pct_txt):
    """Célula n + % (com IC). Suprimida se o n ou o % vier suprimido na origem."""
    c = pct(pct_txt)
    n = num(n_txt)
    if n_txt and n_txt.strip() == "<10":
        c = {"supr": True}
    c["n"] = n
    return c


# --------------------------------------------------------------------------------------------
# Blocos de dados
# --------------------------------------------------------------------------------------------
ETAPAS = [  # (chave, rótulo no CSV da cascata)
    ("alta", "Alta viva (sem uso prévio)"),  # nome da coluna no CSV (rótulo exibido é trocado no main)
    ("sia", "Qualquer atendimento SIA"),
    ("cardio", "Consulta com cardiologista"),
    ("eco", "Ecocardiograma"),
    ("bnp", "BNP/NT-proBNP"),
    ("cardioeco", "Cardiologista + eco"),
    ("dapa", "Dapagliflozina (CID I50)"),
    ("sac", "Sacubitril-valsartana"),
    ("any", "Qualquer um dos dois"),
]


def coorte_id(txt: str) -> str:
    return "pcdt" if txt.startswith("PCDT") else "original"


def subgrupo_id(txt: str) -> str:
    return "todos" if txt.strip() == "todos" else "semdm75"


def bloco_cascata():
    out = []
    for r in ler(D2 / "agente1_13_cascata_cumulativa.csv"):
        etapas = {k: cel(r[f"{lab} — n"], r[f"{lab} — %"]) for k, lab in ETAPAS}
        out.append({"coorte": coorte_id(r["coorte"]), "subgrupo": subgrupo_id(r["subgrupo"]),
                    "janela": int(r["janela_meses"]), "n_base": num(r["n_base"]), "etapas": etapas})
    return out


def bloco_condicional():
    out = []
    for r in ler(D2 / "agente1_13_cascata_condicional.csv"):
        c = cel(r["n_avancou"], r["pct_avancou_ic95"])
        out.append({"coorte": coorte_id(r["coorte"]), "subgrupo": subgrupo_id(r["subgrupo"]),
                    "janela": int(r["janela_meses"]), "transicao": r["transicao"],
                    "n_ant": num(r["n_etapa_anterior"]), **c})
    return out


def bloco_exames():
    out = []
    for r in ler(D2 / "agente1_14_exames_por_janela.csv"):
        out.append({"janela": r["janela"], "n_base": num(r["n_base"]),
                    "eco": cel(r["ecocardiograma_n"], r["ecocardiograma_pct_ic95"]),
                    "bnp": cel(r["BNP/NT-proBNP_n"], r["BNP/NT-proBNP_pct_ic95"]),
                    "cardio": cel(r["cardiologista (CBO)_n"], r["cardiologista (CBO)_pct_ic95"])})
    return out


METRICAS_GEO = ["sia", "cardio", "eco", "bnp", "cardioeco", "dapa", "sac", "any"]


def bloco_geo(arquivo, chave):
    out = []
    for r in ler(D2 / arquivo):
        out.append({"coorte": coorte_id(r["coorte"]), chave: r[chave], "janela": int(r["janela_meses"]),
                    "n_base": num(r["n_base"]),
                    "m": {k: cel(r[f"n_{k}"], r[f"pct_{k}"]) for k in METRICAS_GEO}})
    return out


def bloco_uf75():
    out = []
    for r in ler(D2 / "agente1_8_cobertura_uf_75.csv"):
        out.append({"uf": r["uf"], "n_base": num(r["n_nao_previos_75"]),
                    "m3": pct(r["cob_3m_75"]), "m6": pct(r["cob_6m_75"]), "m12": pct(r["cob_12m_75"])})
    return out


def bloco_regiao_mes():
    out = []
    for r in ler(D2 / "agente1_13_dispensacao_regiao_mes.csv"):
        out.append({"coorte": coorte_id(r["coorte"]), "regiao": r["regiao"], "mes": r["mes_alta"],
                    "n_base": num(r["n_base"]),
                    "dapa": cel(r["n_dapa_I50"], r["pct_dapa_I50"]),
                    "sac": cel(r["n_sacubitril"], r["pct_sacubitril"]),
                    "any": cel(r["n_qualquer"], r["pct_qualquer"])})
    return out


def bloco_demografia():
    out = []
    for r in ler(D2 / "agente1_13_dispensacao_demografia.csv"):
        var = r["variavel"]
        sub = "semdm75" if "sem diabetes" in var else "todos"
        out.append({"coorte": coorte_id(r["coorte"]), "subgrupo": sub, "variavel": var.split(" (")[0],
                    "categoria": r["categoria"], "n_base": num(r["n_base"]),
                    "dapa": cel(r["n_dapa_I50"], r["pct_dapa_I50"]),
                    "sac": cel(r["n_sacubitril"], r["pct_sacubitril"]),
                    "any": cel(r["n_qualquer"], r["pct_qualquer"])})
    return out


FARM = {"dapagliflozina CID I50": "dapa", "sacubitril-valsartana": "sac",
        "qualquer um (sacubitril ou dapagliflozina I50)": "any", "dapagliflozina qualquer CID": "dapa_qq"}


def bloco_estratos():
    out = []
    for r in ler(D2 / "agente1_11_dispensacao_estratos.csv"):
        out.append({"farmaco": FARM[r["farmaco"]], "estrato": r["estrato"], "categoria": r["categoria"],
                    "n3": num(r["n_denominador_3m"]), "m3": cel(r["n_dispensou_3m"], r["pct_3m_ic95"]),
                    "n6": num(r["n_denominador_6m"]), "m6": cel(r["n_dispensou_6m"], r["pct_6m_ic95"])})
    return out


def bloco_robusto():
    out = []
    for r in ler(D2 / "agente1_15_dispensacao_robusto_pcdt.csv"):
        g = r["grupo"]
        gid = "robusto" if g.startswith("critério") else ("restante" if g == "restante" else "total")
        out.append({"subgrupo": subgrupo_id(r["subgrupo"]), "grupo": gid, "n": num(r["n"]),
                    "dapa": cel(r["dapagliflozina_I50_3m_n"], r["dapagliflozina_I50_3m_pct_ic95"]),
                    "sac": cel(r["sacubitril_3m_n"], r["sacubitril_3m_pct_ic95"]),
                    "any": cel(r["qualquer_um_3m_n"], r["qualquer_um_3m_pct_ic95"])})
    return out


def bloco_robusto_original():
    out = []
    for r in ler(D2 / "agente1_9_cobertura_robustez.csv"):
        out.append({"subgrupo": r["subgrupo"], "n": num(r["n_nao_previos"]),
                    "m3": cel(r["n_iniciou_3m"], r["cob_3m"]), "m12": cel(r["n_iniciou_12m"], r["cob_12m"])})
    return out


def bloco_invest():
    out = []
    for r in ler(D2 / "agente1_14_dispensacao_por_investigacao_qualquer_janela.csv"):
        out.append({"subgrupo": subgrupo_id(r["subgrupo"]), "grupo": r["grupo"], "n_grupo": num(r["n"]),
                    **cel(r["dispensou_3m_n"], r["dispensou_3m_pct_ic95"])})
    return out


def bloco_cox():
    out = []
    for r in ler(D2 / "agente1_7_cox_hr.csv"):
        out.append({"analise": r["analise"], "modelo": r["modelo"], "n": num(r["n"]), "eventos": num(r["eventos"]),
                    "n_iniciou": num(r["n_iniciou"]), "hr": float(r["HR"]), "lo": float(r["IC95_inf"]),
                    "hi": float(r["IC95_sup"]), "p": r["p"]})
    return out


def bloco_cenarios():
    out = []
    for r in ler(D2 / "agente1_10_cenarios_faixas.csv"):
        alvo = r["cobertura_alvo"]
        aid = "melhor_uf" if alvo.startswith("(i)") else ("50" if alvo.startswith("(ii)") else "100")
        out.append({"alvo": aid, "alvo_txt": alvo, "faixa": r["faixa"], "hr": float(r["HR_hosp_IC"]),
                    "f_fever": r["prop_FEVEr"], "p0": r["taxa_basal"], "c_aih": float(r["C_AIH"]),
                    "c_farm": float(r["C_farm"]), "tratados": int(float(r["tratados_a_mais"])),
                    "reint": float(r["reinternacoes_IC_evitadas_12m"]),
                    "economia": float(r["economia_internacoes_R$"]),
                    "custo": float(r["custo_adicional_farmaco_R$"]), "saldo": float(r["saldo_liquido_R$"]),
                    "obitos": float(r["obitos_hosp_evitados_12m (subestimado; não monetizado)"])})
    return out


def bloco_modelo():
    met = []
    for r in ler(D3 / "agente1_3_metricas_teste.csv"):
        lo, hi = r["AUC_IC95"].split("–")
        met.append({"modelo": r["modelo"], "auc": float(r["AUC_12m_teste"]), "lo": float(lo), "hi": float(hi),
                    "auc_treino": float(r["AUC_aparente_treino"]),
                    "risco_obs": float(r["risco_observado_teste_%"])})
    decis = [{"decil": int(r["decil"]), "n": num(r["n"]), "eventos": num(r["eventos_12m"]),
              "taxa": float(r["taxa_12m_%"])}
             for r in ler(D3 / "agente1_4_taxa_por_decil.csv") if r["modelo"].startswith("Logística")]
    conc = [{"top": int(r["top_%_maior_risco"]), "pct_eventos": float(r["%_dos_eventos"]),
             "lift": float(r["lift_vs_media"])}
            for r in ler(D3 / "agente1_4_concentracao_risco.csv") if r["modelo"].startswith("Logística")]
    return {"metricas": met, "decis": decis, "concentracao": conc}


def bloco_pos_alta():
    """Coorte original (07/2022–09/2024): reinternação/óbito em 30 e 90 dias e desfechos de 12 meses pós-landmark."""
    curto = [{"desfecho": r["desfecho"], "n_coorte": num(r["n_coorte"]), **cel(r["n_eventos"], r["pct_ic95"])}
             for r in ler(D2 / "agente1_5_reinternacao_30_90d.csv")]
    land = []
    for r in ler(D2 / "agente1_5_desfechos_landmark.csv"):
        a = r["analise"]
        if a == "landmark janela 3m":
            aid = "toda"
        elif "critério Nexus" in a:
            aid = "robusto"
        else:
            continue  # janela 6m não exibida
        land.append({"analise": aid, "grupo": r["grupo"], "n": num(r["n"]),
                     **{k: pct(r[k]) for k in ("reint_IC", "reint_qualquer", "obito_hosp", "composto")}})
    rr = {}
    for r in ler(D2 / "agente1_5_comparacoes.csv"):
        m = re.search(r"RR composto b/c = ([\d.]+) \(IC95% ([\d.]+)–([\d.]+)\)", r["texto"])
        if not m:
            continue
        chave = {"landmark janela 3m": "toda", "sensibilidade incl_pelo_passado (janela 3m)": "robusto"}.get(r["analise"])
        if chave:
            rr[chave] = {"rr": float(m.group(1)), "lo": float(m.group(2)), "hi": float(m.group(3))}
    return {"curto": curto, "landmark": land, "rr": rr}


def bloco_motivos():
    """Pedido 16: motivos (categoria do CID principal) das reinternações e das internações com óbito, 12 m pós-landmark."""
    out = {}
    for chave, arq in (("reint", "agente1_16_motivos_reinternacao.csv"), ("obito", "agente1_16_motivos_internacao_obito.csv")):
        linhas = []
        for r in ler(D2 / arq):
            if r["nivel"] != "categoria":
                continue
            linhas.append({"pop": "toda" if r["populacao"] == "coorte toda" else "robusto", "grupo": r["grupo"],
                           "cat": r["categoria"], "n_grupo": num(r["n_pacientes_grupo"]),
                           "aih": cel(r["n_internacoes"], r["pct_das_internacoes"]),
                           "pac": cel(r["n_pacientes_com_>=1"], r["pct_pacientes_com_>=1_ic95"])})
        out[chave] = linhas
    return out


def bloco_cox16():
    """Pedido 16: Cox da reinternação (b iniciou × c não recebeu) e covariáveis basais do subgrupo robusto."""
    cox = [{"pop": "toda" if r["populacao"] == "coorte toda" else "robusto", "desfecho": r["desfecho"], "modelo": r["modelo"],
            "n": num(r["n"]), "eventos": num(r["eventos"]), "n_iniciou": num(r["n_iniciou"]),
            "eventos_iniciou": num(r["eventos_iniciou"]), "hr": float(r["HR_b_vs_c"]), "lo": float(r["IC95_inf"]),
            "hi": float(r["IC95_sup"]), "p": r["p"]}
           for r in ler(D2 / "agente1_16_cox_reinternacao.csv")]
    rows = ler(D2 / "agente1_16_covariaveis_robusto.csv")
    cb = [k for k in rows[0] if k.startswith("b_iniciou")][0]
    cc = [k for k in rows[0] if k.startswith("c_nao_recebeu")][0]
    dec = lambda t: re.sub(r"(\d)\.(\d)", lambda m: m.group(1) + "," + m.group(2), t)
    cov = [{"var": r["covariavel"], "b": dec(r[cb]), "c": dec(r[cc]), "smd": float(r["diferenca_padronizada_SMD"])} for r in rows]
    return {"cox": cox, "cov": cov, "n_b": num(re.search(r"n=([\d.]+)", cb).group(1)), "n_c": num(re.search(r"n=([\d.]+)", cc).group(1))}


def bloco_fluxo():
    return [{"etapa": r["etapa"].strip(), "n": num(r["n"])} for r in ler(D2 / "agente1_11_fluxograma.csv")]


# --------------------------------------------------------------------------------------------
# Literatura (somente o que está nos .md das investigações, com a referência)
# --------------------------------------------------------------------------------------------
LITERATURA = {
    "fever_min": {"valor": 32.0, "ref": "Petersen LC et al. Arq Bras Cardiol 2021;116(1):14-23. PMID 33566960",
                  "fonte_md": "002/agente2_evidencias.md, 4.3"},
    "fever_max": {"valor": 58.7, "ref": "BREATHE 2015 (disfunção sistólica), PMID 26131698",
                  "fonte_md": "002/agente2_evidencias.md, tabela de parâmetros"},
}


def main():
    proibido = ROOT / "dados" / "nexus"
    dados = {
        "meta": {"atribuicao": ATRIBUICAO, "gerado_em": date.today().isoformat(),
                 "fontes_csv": sorted(p.name for p in list(D2.glob("agente1_*.csv")) + list(D3.glob("agente1_*.csv"))
                                      if p.name in USADOS)},
        "fluxo_pcdt": bloco_fluxo(),
        "cascata": bloco_cascata(),
        "condicional": bloco_condicional(),
        "exames_janela": bloco_exames(),
        "invest": bloco_invest(),
        "uf": bloco_geo("agente1_13_cascata_uf.csv", "uf"),
        "regiao": bloco_geo("agente1_13_cascata_regiao.csv", "regiao"),
        "uf75": bloco_uf75(),
        "regiao_mes": bloco_regiao_mes(),
        "demografia": bloco_demografia(),
        "estratos": bloco_estratos(),
        "robusto": bloco_robusto(),
        "robusto_original": bloco_robusto_original(),
        "cox": bloco_cox(),
        "pos_alta": bloco_pos_alta(),
        "motivos": bloco_motivos(),
        "cox16": bloco_cox16(),
        "cenarios": bloco_cenarios(),
        "modelo": bloco_modelo(),
        "literatura": LITERATURA,
    }
    assert not any(str(proibido) in f for f in dados["meta"]["fontes_csv"])
    # rótulos vindos dos CSVs: "alta viva" -> "alta" (definição única na aba de métodos); os CSVs não são editados
    txt = json.dumps(dados, ensure_ascii=False)
    for velho, novo in (("Altas vivas", "Altas"), ("altas vivas", "altas"), ("Alta viva", "Alta"), ("alta viva", "alta")):
        txt = txt.replace(velho, novo)
    dados = json.loads(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    js = json.dumps(dados, ensure_ascii=False, indent=1)
    (OUT / "dados_dashboard.json").write_text(js, encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8")
    assert "/*__DADOS__*/null" in html
    html = html.replace("/*__DADOS__*/null", json.dumps(dados, ensure_ascii=False).replace("</", "<\\/"))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"OK: {OUT / 'index.html'} ({len(html)/1024:.0f} KB); JSON com {len(js)/1024:.0f} KB")


USADOS = {
    "agente1_11_fluxograma.csv", "agente1_13_cascata_cumulativa.csv", "agente1_13_cascata_condicional.csv",
    "agente1_14_exames_por_janela.csv", "agente1_14_dispensacao_por_investigacao_qualquer_janela.csv",
    "agente1_13_cascata_uf.csv", "agente1_13_cascata_regiao.csv", "agente1_8_cobertura_uf_75.csv",
    "agente1_13_dispensacao_regiao_mes.csv", "agente1_13_dispensacao_demografia.csv",
    "agente1_11_dispensacao_estratos.csv", "agente1_15_dispensacao_robusto_pcdt.csv",
    "agente1_9_cobertura_robustez.csv", "agente1_7_cox_hr.csv",
    "agente1_5_reinternacao_30_90d.csv", "agente1_5_desfechos_landmark.csv", "agente1_5_comparacoes.csv",
    "agente1_16_motivos_reinternacao.csv", "agente1_16_motivos_internacao_obito.csv", "agente1_16_cox_reinternacao.csv", "agente1_16_covariaveis_robusto.csv", "agente1_10_cenarios_faixas.csv",
    "agente1_3_metricas_teste.csv", "agente1_4_taxa_por_decil.csv", "agente1_4_concentracao_risco.csv",
}

if __name__ == "__main__":
    main()
