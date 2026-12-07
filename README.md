# Da alta à farmácia: insuficiência cardíaca no SUS

**Study-a-thon RWE Brasil 2026 · Time 01 · Brisotti Pellizzari**
Alyne Doriguello Brisotti Pellizzari (médica pediatra) · Felipe Rosseto Pellizzari (Engenharia da Computação)

**[▶ Abrir o dashboard interativo](https://lllippe.github.io/studyathon-2026-ic-pos-alta/)** · [Pôster (PDF)](poster/poster_time01.pdf)

## Pergunta
Após a 1ª internação por insuficiência cardíaca (IC, CID-10 I50) no SUS, quantos pacientes percorrem a cascata de cuidado até receber a terapia do PCDT 2024 (dapagliflozina ou sacubitril-valsartana, via CEAF)? E onde essa cascata se rompe?

## Mensagem principal
A literatura indica que cerca de 1 em cada 3 pacientes com IC (32–59%) tem o perfil para a terapia do PCDT. Na nossa coorte, só cerca de 1 em cada 13 (7,8%) a recebeu pelo SUS em até 3 meses após a alta, e não existe nenhum registro no sistema que justifique a ausência para os demais.

## Desenho
- **Tipo de estudo:** coorte retrospectiva de base administrativa.
- **Fonte:** Nexus Cardiometabólico, que liga o SIA e o SIH-DATASUS.
- **Métodos:**
  - IC 95% de Wilson;
  - landmark de 3 meses;
  - Kaplan-Meier e Cox;
  - teste do viés de seleção da base;
  - comparação agregada entre o esperado (literatura) e o observado;
  - modelo preditivo com validação temporal.

Os detalhes estão no pôster e na aba "Robustez e métodos" do dashboard.

## Conteúdo deste repositório
| Caminho | O que é |
|---|---|
| `index.html` | Dashboard: um único arquivo HTML, que funciona offline e não depende de bibliotecas externas |
| `dados_dashboard.json` | Os resultados **agregados** que alimentam o dashboard (células com menos de 10 pessoas suprimidas) |
| `poster/poster_time01.pdf` | Pôster científico (A0) |
| `src/` | Código da análise (Python + DuckDB), do dashboard e do pôster |

## Dados: o que NÃO está aqui
Este repositório **não contém nenhum dado individual**: não há registros da base, arquivos parquet nem tabelas intermediárias. Isso atende aos Termos de Uso de Dados v1.0 da Nexus, que permitem publicar o código sem os dados (item 4.4).

**Para reproduzir a análise:**
1. Cada pessoa precisa se inscrever e aceitar os Termos para baixar a própria cópia da base em https://www.precisiondata.ai/dados/studyathon-dasa-2026.html.
2. Coloque os arquivos em `dados/nexus/`.
3. Rode os scripts de `src/` com Python 3.11, duckdb, pandas, numpy, scipy, statsmodels, lifelines, scikit-learn, lightgbm e shap.

**Atribuição:** Dados: Nexus Cardiometabólico — Study a thon Dasa Brasil 2026, Precision Data, versão 2026.11, sob Termos de Uso de Dados v1.0. Oliveira JCB et al. *Pharmacoepidemiol Drug Saf* 2026;35(6):e70391. doi:10.1002/pds.70391. Os dados de origem são o SIA e o SIH do DATASUS.

## Limitações principais
- A Nexus não representa a população nem todo o SUS.
- Dispensação não equivale a indicação ou prescrição.
- A base não tem FEVE nem NYHA, e o SIH não registra o BNP.
- A Farmácia Popular e o setor privado ficam fora.
- Só há óbito hospitalar.
- O SIA tem data mensal.
- Há viés de seleção pelo critério de entrada da base.

Os resultados descrevem a coorte. Não são estimativas nacionais.
