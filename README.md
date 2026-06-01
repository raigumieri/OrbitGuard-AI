# 🛰️ OrbitGuard AI — Previsão de Risco de Queimadas com Machine Learning


<div align="center">
  <img width="816" height="820" alt="Image" src="https://github.com/user-attachments/assets/bf0b5fd8-c0f8-48c0-90a1-18b9d86e752f" />
</div>


🚀 **Deploy:** [https://orbitguard-ai.streamlit.app/](https://orbitguard-ai.streamlit.app/)

---
<div align="center">
  
## 👥 Integrantes do Grupo
| Nome | RM |
|---|---|
| Geovanna Silva Cunha | 97736 |
| Guilherme Doretto Sobreiro | 99674 |
| Guilherme Fazito Ziolli Sordili | 550539 |
| Raí Gumieri dos Santos | 98287 |
| Victor Camargo Maciel | 98384 |
  
---
  
## 🌍 Contexto do Problema

</div>
<div align="justify"> 
  
Queimadas são um dos maiores desafios ambientais do Brasil. Segundo o INPE, o país registra dezenas de milhares de focos de calor por ano, com impactos diretos sobre a biodiversidade, a qualidade do ar, a saúde pública e a economia do agronegócio.

O monitoramento e a **previsão antecipada do risco de fogo** são ferramentas essenciais para que órgãos de defesa civil, prefeituras, agricultores e ONGs ambientais possam agir preventivamente — antes que o fogo se alastre.

O **OrbitGuard AI** conecta dados capturados por satélites em órbita ao redor da Terra com técnicas modernas de Machine Learning para classificar o nível de risco de queimada de qualquer região do Brasil em **Baixo, Médio ou Alto**.

</div>


### ODS Relacionados
- 🌡️ **ODS 13** — Ação Climática
- 🏙️ **ODS 11** — Cidades e Comunidades Sustentáveis
- 🌾 **ODS 2** — Fome Zero e Agricultura Sustentável

---
<div align="center">
  
## 🛰️ Conexão com a Indústria Espacial

</div>
<div align="justify"> 
  
Os dados utilizados neste projeto são coletados pelo satélite **AQUA_M-T**, que orbita a Terra a aproximadamente 705 km de altitude, varrendo o território brasileiro diariamente e detectando focos de calor por meio de sensores infravermelhos.

Cada registro no dataset representa um foco detectado pelo satélite, contendo informações como a potência radiativa do fogo (FRP), localização geográfica, bioma e condições climáticas locais — dados que só existem graças à infraestrutura espacial do INPE.

**Fonte dos dados:** [Portal BDQueimadas — INPE](https://terrabrasilis.dpi.inpe.br/queimadas/bdqueimadas/)

</div>

---

<div align="center"> 
  
## 📊 Fonte e Descrição dos Dados

| Atributo | Descrição |
|---|---|
| `DataHora` | Data e hora da detecção do foco pelo satélite |
| `Satelite` | Satélite que detectou o foco (AQUA_M-T) |
| `Pais` | País onde o foco foi detectado |
| `Estado` | Estado brasileiro |
| `Municipio` | Município brasileiro |
| `Bioma` | Bioma da região (Amazônia, Cerrado, Caatinga, Mata Atlântica, Pantanal, Pampa) |
| `DiaSemChuva` | Número de dias consecutivos sem chuva |
| `Precipitacao` | Precipitação acumulada no dia (mm) |
| `RiscoFogo` | Índice de risco de fogo calculado pelo INPE (0 a 1) |
| `FRP` | Fire Radiative Power — potência energética do foco (MW) |
| `Latitude` | Latitude geográfica do foco |
| `Longitude` | Longitude geográfica do foco |

</div>


**Período:** Janeiro a Dezembro de 2025  
**Cobertura:** Brasil (todos os estados e biomas)  
**Volume:** ~136.393 registros brutos · ~132.782 após limpeza

---
<div align="center"> 
  
## 🔬 Metodologia

### Pipeline Completo de Machine Learning

```
Dados INPE (CSV) → Limpeza → Engenharia de Atributos → Treinamento → Validação → SHAP → Deploy
```

</div>

#### 1. Pré-processamento
- Remoção de valores sentinela (`RiscoFogo = -999`)
- Remoção de registros com nulos em colunas críticas
- Conversão de `DataHora` para datetime
- Extração de features temporais: `Mes`, `DiaSemana`, `Hora`, `Estacao`

#### 2. Engenharia de Atributos
Duas novas features foram criadas a partir dos dados existentes:

- **`Seca_Score`** = `DiaSemChuva × (1 - Precipitacao)` — combina dias sem chuva com ausência de precipitação para capturar a intensidade da seca
- **`FRP_log`** = `log(1 + FRP)` — aplica escala logarítmica ao Fire Radiative Power para reduzir o impacto de outliers extremos

#### 3. Variável Target
O campo `RiscoFogo` (contínuo, 0 a 1) foi discretizado em 3 classes:

<div align="center"> 
  
| Classe | Faixa |
|---|---|
| 🟢 Baixo | RiscoFogo ≤ 0.4 |
| 🟡 Médio | 0.4 < RiscoFogo ≤ 0.7 |
| 🔴 Alto | RiscoFogo > 0.7 |

</div>

#### 4. Features utilizadas no modelo
`DiaSemChuva`, `Precipitacao`, `FRP`, `FRP_log`, `Latitude`, `Longitude`, `Mes`, `Hora`, `Seca_Score`, `Bioma`, `Estado`, `Estacao`

---

<div align="center"> 

## 🤖 Modelos Testados

</div>

### Modelo 1 — Random Forest
```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

### Modelo 2 — XGBoost
```python
XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    random_state=42
)
```

---

<div align="center"> 
  
## 📈 Resultados Obtidos

| Métrica | Random Forest | XGBoost |
|---|---|---|
| Acurácia (test set) | **87.18%** | 86.01% |
| F1-Score (weighted) | **0.8557** | 0.8403 |
| CV Mean Accuracy (5-fold) | **0.8714** | 0.8573 |
| CV Std | **0.0013** | 0.0017 |

</div>

**Modelo selecionado: Random Forest** — melhor desempenho geral em todas as métricas.

<div align="center"> 
  
### Análise por Classe (Random Forest)

| Classe | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Alto | 0.91 | 0.96 | **0.93** | 18.620 |
| Baixo | 0.78 | 0.85 | **0.82** | 5.288 |
| Médio | 0.68 | 0.26 | **0.38** | 2.649 |

</div>

- **Alto:** F1 0.93 — excelente, grande volume de dados e padrões climáticos bem definidos
- **Baixo:** F1 0.82 — bom resultado, condições de baixo risco são climaticamente distintas
- **Médio:** F1 0.38 — classe minoritária (~10% dos dados), naturalmente ambígua entre as extremas

<div align="justify">

> A dificuldade com a classe Médio é esperada e reflete a realidade climática: condições de risco moderado são intrinsecamente mais difíceis de distinguir dos extremos. Além disso, o próprio índice RiscoFogo do INPE tende a concentrar valores próximos de 0 e 1, resultando em menos registros na faixa intermediária — uma característica do dado, não do modelo.

</div>

---

<div align="center"> 
  
## 🔍 Interpretabilidade com SHAP

</div>

O SHAP (SHapley Additive exPlanations) foi utilizado para explicar as decisões do modelo, identificando quais variáveis mais influenciam a previsão de risco.

### Principais insights do SHAP:
- **`DiaSemChuva`** e **`Seca_Score`** são as features com maior impacto — confirmando que a ausência prolongada de chuva é o principal fator de risco
- **`Mes`** e **`Longitude`** capturam a sazonalidade e a distribuição geográfica das queimadas
- **`Bioma_enc`** mostra que Cerrado e Amazônia contribuem mais para previsões de risco Alto
- **`Precipitacao = 0`** empurra consistentemente as previsões para risco Alto

---

<div align="center"> 
  
## 🚀 Deploy da Aplicação

</div>

A aplicação está disponível publicamente via Streamlit Cloud:

👉 **[https://orbitguard-ai.streamlit.app/](https://orbitguard-ai.streamlit.app/)**

### Como usar
1. Preencha os dados da região que deseja analisar (bioma, estado, dias sem chuva, precipitação etc.)
2. Clique em **Prever Risco de Queimada**
3. O modelo retorna a classificação (Baixo / Médio / Alto) com as probabilidades de cada classe

---

<div align="center"> 

## ▶️ Como Executar Localmente

</div>

### Pré-requisitos
- Python 3.9 ou superior
- Git instalado

### Passos

```bash
# 1. Clone o repositório
git clone https://github.com/raigumieri/OrbitGuard-AI.git
cd OrbitGuard-AI

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Execute o app
streamlit run app.py
```

### Para reproduzir o treinamento
1. O dataset já está disponível no repositório: `bdqueimadas_2025-01-01_2025-12-31.csv`
   - Caso prefira baixar diretamente: [BDQueimadas INPE](https://terrabrasilis.dpi.inpe.br/queimadas/bdqueimadas/) · Período: 2025-01-01 a 2025-12-31 · Filtro: apenas Brasil
2. Abra o notebook `GS_IAGenerativa.ipynb` e execute todas as células em ordem

---

<div align="center"> 
  
## 📁 Estrutura do Repositório

</div>

```
OrbitGuard-AI/
│
├── app.py                          # Aplicação Streamlit
├── GS_IAGenerativa.ipynb           # Notebook completo do pipeline de ML
├── requirements.txt                # Dependências do projeto
├── orbitguard_model.pkl            # Modelo Random Forest treinado
├── le_bioma.pkl                    # Encoder do Bioma
├── le_estado.pkl                   # Encoder do Estado
├── le_estacao.pkl                  # Encoder da Estação do Ano
├── le_target.pkl                   # Encoder do target (classes de risco)
└── README.md                       # Este arquivo
```

---

<div align="center"> 
  
## 🛠️ Stack Tecnológica

| Tecnologia | Uso |
|---|---|
| Python 3.10+ | Linguagem principal |
| Pandas / NumPy | Manipulação e análise de dados |
| Scikit-learn | Pipeline de ML, Random Forest, métricas |
| XGBoost | Modelo de gradient boosting |
| SHAP | Interpretabilidade dos modelos |
| Matplotlib / Seaborn | Visualizações |
| Streamlit | Interface web e deploy |
| Joblib | Serialização do modelo |
| GitHub | Versionamento e hospedagem |

---
  
## ⚠️ Limitações Conhecidas

</div>

- O modelo foi treinado com dados de 2025. Eventos climáticos atípicos de outros anos podem não ser bem representados
- A classe **Médio** apresenta F1 mais baixo (0.38) devido ao desbalanceamento natural dos dados — é a classe minoritária com apenas ~10% dos registros
- O modelo não considera dados em tempo real — as previsões são baseadas em padrões históricos aprendidos durante o treinamento

---

<div align="center"> 
  
*OrbitGuard AI · FIAP Global Solution 2026 · Engenharia de Software · 4º Ano*

</div>
