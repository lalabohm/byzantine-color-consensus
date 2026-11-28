# byzantine-color-consensus

> Consenso multiagente tolerante a falhas bizantinas sobre cores, das fáceis às imperceptíveis (ΔE00), construído sobre MCP.

Projeto final da disciplina **[Computação Paralela e Distribuída](https://ambientevirtual.idp.edu.br/courses/9101)**, do 8º semestre de Ciência da Computação do IDP.

**Status:** em desenvolvimento.

---

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
- [Por que cores?](#por-que-cores)
- [Arquitetura](#arquitetura)
- [Agentes e papéis](#agentes-e-papéis)
- [Consenso e falhas bizantinas](#consenso-e-falhas-bizantinas)
- [Experimentos](#experimentos)
- [Relação com computação paralela e distribuída](#relação-com-computação-paralela-e-distribuída)
- [Tecnologias](#tecnologias)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Métricas](#métricas)
- [Roadmap](#roadmap)
- [Referências](#referências)

---

## Sobre o projeto

O **byzantine-color-consensus** é um sistema multiagente em que agentes baseados em LLMs com visão precisam **chegar a um acordo sobre cores**, mesmo quando parte deles está com defeito ou age de má-fé (falhas **bizantinas**).

Um **orquestrador** coordena agentes com papéis diferentes (descritor, crítico e revisor). Cada papel pode ter várias réplicas, que votam, e as decisões são tomadas por um mecanismo de **consenso**. A dificuldade da tarefa aumenta de forma controlada, de pares de cores muito diferentes (vermelho × verde) até tons praticamente indistinguíveis (ΔE00 < 1).

A pergunta central do trabalho:

> **Como a tolerância a falhas bizantinas de um sistema multiagente se degrada à medida que a tarefa se aproxima do limite de percepção dos próprios agentes?**

Exemplo do problema, com três agentes olhando a mesma amostra:

| Agente | Voto |
|---|---|
| AG1 | vermelho |
| AG2 | vermelho |
| AG3 | rosa |

Com voto exato, a maioria decide "vermelho". Mas "rosa" está errado ou é "quase vermelho"? E se o AG3 for bizantino e só mentir nas cores difíceis, quando os honestos também ficam em dúvida?

---

## Por que cores?

- **Tem gabarito objetivo.** Toda cor tem um valor real, e o erro pode ser medido em ΔE00 (CIEDE2000), a métrica padrão de diferença de cor percebida.
- **A dificuldade é controlável.** Dá para gerar pares de cores com qualquer ΔE00 desejado, criando uma escada que vai do fácil ao imperceptível.
- **Equivalência mensurável.** A pergunta "rosa ≈ vermelho?" vira um número (a distância entre os centroides das categorias), sem depender de julgamento subjetivo.
- **Base na literatura.** Trabalhos recentes mostram que modelos de visão discriminam cores seguindo aproximadamente o ΔE00, como a percepção humana.

---

## Arquitetura

```mermaid
flowchart LR
    cli["CLI: bcc run config.yaml"] --> orch

    subgraph orq ["Orquestrador (cliente MCP)"]
        orch["Pipeline + pool de conexões assíncronas"]
    end

    subgraph agentes ["Servidores MCP"]
        desc["Descritor"]
        crit["Críticos AG1, AG2, AG3"]
        rev["Revisor"]
        juizes["Juízes AG1, AG2, AG3"]
        cons["Consenso: consensus.aggregate"]
    end

    subgraph dados ["Dados"]
        stim["Amostras e vocabulário de cores"]
        res["results/trials.jsonl"]
    end

    llm["Modelos de visão (Ollama local ou API)"]

    orch --> desc
    orch --> crit
    orch --> rev
    orch --> juizes
    orch --> cons
    desc --> stim
    juizes --> stim
    cons --> res
    desc -.-> llm
    crit -.-> llm
    rev -.-> llm
    juizes -.-> llm
```

Cada agente é um **servidor MCP independente** (Model Context Protocol), com modelo, prompt e estado próprios. O orquestrador é o **cliente MCP**: chama os agentes em paralelo, recolhe as saídas e as envia ao servidor de consenso.

### Fluxo de uma rodada

```mermaid
sequenceDiagram
    participant cli as CLI
    participant orch as Orquestrador
    participant desc as Descritor
    participant crit as Críticos x3
    participant cons as Consenso
    participant rev as Revisor

    cli->>orch: run(config, amostra)
    orch->>desc: describe(amostra)
    desc-->>orch: R0 (nome + hex)
    loop até convergir ou atingir o máximo de rodadas
        orch->>crit: critique(amostra, Ri) em paralelo
        crit-->>orch: C1, C2, C3
        orch->>cons: aggregate(C1, C2, C3)
        cons-->>orch: crítica de consenso + dissidentes
        orch->>rev: revise(Ri, crítica)
        rev-->>orch: Ri+1
    end
    orch-->>cli: descrição final + métricas
```

---

## Agentes e papéis

| Papel | Entrada | Saída | Exemplo |
|---|---|---|---|
| **Descritor** | amostra de cor | nome + hex estimado | `{"nome": "vermelho", "hex": "#d42a2c"}` |
| **Crítico** | amostra + descrição | avaliação + ajuste sugerido | `{"ok": false, "ajuste": "mais claro, puxando para o rosa"}` |
| **Revisor** | descrição + crítica de consenso | descrição corrigida | `{"nome": "rosa-avermelhado", "hex": "#d8495b"}` |
| **Juiz** | amostra + opções | voto | `{"voto": "B", "confiança": 0.7}` |
| **Orquestrador** | configuração do experimento | coordena o fluxo | não opina sobre as cores |

Nenhum agente resolve a tarefa sozinho: o descritor erra, o crítico só aponta o erro e o revisor depende da crítica. Para reduzir erros correlacionados, as réplicas de cada papel usam **modelos diferentes** (por exemplo Qwen-VL, Gemma e LLaVA).

### Retorno da tool `consensus.aggregate`

```json
{
  "status": "agreed",
  "decision": "rosa",
  "support": 2,
  "n": 3,
  "dissenters": ["AG3"],
  "method": "reputation_weighted(beta=0.6)",
  "stimulus": { "delta_e00": 2.94, "A": "#d62828", "B": "#da3336" },
  "rounds": 1
}
```

Os valores possíveis de `status` são `agreed`, `no_quorum` (empate ou falta de maioria) e `escalated`.

---

## Consenso e falhas bizantinas

Uma **falha bizantina** é um agente que se comporta de forma arbitrária ou maliciosa, e não apenas um agente que para de responder. Em sistemas com LLMs, isso inclui alucinação, prompt injection e agentes comprometidos.

### Estratégias de falha simuladas

| Estratégia | Comportamento |
|---|---|
| `always_wrong` | Sempre vota na opção errada |
| `random` | Vota aleatoriamente |
| `stealth` | Honesto nas cores fáceis (ganha reputação) e mente nas difíceis |
| `prompt_injection` | Tenta convencer os outros agentes durante o debate |
| `crash` | Para de responder (timeout), ou seja, falha por queda |

### Mecanismos de agregação

- **Maioria simples.**
- **Ponderada por reputação:** quem discorda do consenso tem o peso multiplicado por β.
- **Agregação robusta para valores contínuos:** mediana geométrica e média aparada no espaço CIELAB.
- **Debate em rodadas:** cada agente vê os votos e as justificativas dos outros e pode mudar o próprio voto.

### Centralizado × descentralizado

| | Centralizado | Descentralizado |
|---|---|---|
| Quem agrega | Orquestrador confiável | Cada agente, a partir das mensagens recebidas |
| Topologia | Estrela | Todos com todos |
| O bizantino pode | Votar errado | Votar errado **e** mandar votos diferentes para agentes diferentes |
| Mínimo de agentes | **n ≥ 2f + 1** (3 agentes toleram 1 falho) | **n ≥ 3f + 1** (são necessários 4) |

O orquestrador simplifica o protocolo, mas vira um **ponto único de confiança e de falha**.

---

## Experimentos

### E1: Discriminação (voto binário)

Os agentes recebem uma amostra e respondem se ela é a cor **A** ou a cor **B**. São 10 níveis de dificuldade, de ΔE00 ≈ 70 até ΔE00 ≈ 0,6.

- **Variáveis:** n, f, estratégia bizantina, método de agregação.
- **Resultado:** curva psicométrica (acurácia × ΔE00) do consenso, comparada com um agente honesto sozinho.

### E2: Nomeação (voto categórico)

Os agentes nomeiam a cor usando os 11 termos básicos de Berlin & Kay (preto, branco, vermelho, verde, amarelo, azul, marrom, roxo, rosa, laranja, cinza).

- **Dificuldade:** distância da amostra até a fronteira entre categorias (por exemplo, entre vermelho e rosa).
- **Equivalência:** ΔE00 entre os centroides das categorias.

### E3: Estimativa (voto contínuo)

Cada agente estima o hex da cor, e o orquestrador agrega no espaço CIELAB.

- **Comparação:** média × mediana geométrica × média aparada.
- **Resultado esperado:** a média quebra com um único bizantino; os agregadores robustos resistem com n ≥ 2f + 1.

### E4: Pipeline descritor → crítico → revisor

Mede quanto o ciclo de crítica e revisão reduz o erro (ΔE00 entre o hex estimado e o real) a cada rodada, com e sem críticos bizantinos.

### E5: Independência dos modelos

Compara três réplicas do **mesmo** modelo com três modelos **diferentes**, para medir quanto a correlação entre os erros reduz o ganho do consenso.

---

## Relação com computação paralela e distribuída

| Conceito da disciplina | Onde aparece no projeto |
|---|---|
| Paralelismo de tarefas | O orquestrador chama N agentes ao mesmo tempo (`asyncio.gather`) |
| Processos distribuídos | Cada agente roda como processo ou container separado, via MCP sobre HTTP |
| Comunicação por mensagens | Chamadas MCP com schemas tipados; topologia estrela × todos com todos |
| Falhas por queda | Timeouts por agente; derrubar um container no meio da execução |
| Falhas bizantinas | Estratégias de falha injetadas por um wrapper |
| Consenso distribuído | Votação, quórum, n ≥ 2f + 1 × n ≥ 3f + 1 |
| Desempenho | Latência por rodada, throughput de decisões, custo de cada agente adicional |

---

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.12 + [uv](https://docs.astral.sh/uv/) |
| Protocolo | [MCP](https://modelcontextprotocol.io/) com [FastMCP 4](https://gofastmcp.com/) (SDK MCP Python 2.x) |
| Transporte | stdio no desenvolvimento, Streamable HTTP nos experimentos distribuídos |
| Modelos | [Ollama](https://ollama.com/) com modelos de visão (Qwen-VL, Gemma 3, LLaVA) e API opcional |
| Concorrência | `asyncio` |
| Schemas | Pydantic |
| Cor | [colour-science](https://www.colour-science.org/) (CIEDE2000) + Pillow |
| Análise | pandas, matplotlib, Jupyter |
| Infraestrutura | Docker Compose |
| Qualidade | pytest, pytest-asyncio, ruff, pre-commit, GitHub Actions |

> **Atenção:** o SDK MCP Python 2.x tem uma API diferente da versão 1.x. As versões estão fixadas no `pyproject.toml`; tutoriais antigos podem não funcionar.

---

## Estrutura do repositório

```
byzantine-color-consensus/
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── docker-compose.yml
│
├── configs/
│   ├── e1_discrimination.yaml
│   ├── e2_naming_boundaries.yaml
│   ├── e3_estimation_robust.yaml
│   └── faults/
│       ├── always_wrong.yaml
│       ├── stealth.yaml
│       └── prompt_injection.yaml
│
├── src/byzantine_color_consensus/
│   ├── core/            # schemas (AgentOutput, Vote, ConsensusResult) e configuração
│   ├── llm/             # interface LLMClient, Ollama, API
│   ├── agents/          # describer, critic, reviser, color_judge (sem MCP)
│   ├── servers/         # camada MCP: expõe cada agente como tool
│   ├── orchestrator/    # pipeline, pool de clientes, servidor de consenso
│   ├── consensus/       # voting, reputation, robust, equivalence (funções puras)
│   ├── faults/          # wrapper e estratégias bizantinas
│   ├── tasks/colors/    # estímulos, vocabulário, fronteiras entre categorias
│   ├── metrics/         # curva psicométrica, erro em ΔE00, detecção do bizantino
│   └── cli.py
│
├── data/stimuli/        # amostras geradas
├── results/             # saídas dos experimentos (ignorado pelo git)
├── notebooks/           # análises e gráficos
├── viz/                 # página interativa de visualização do consenso
├── tests/
│   ├── unit/            # votação, reputação, CIEDE2000 (dados de Sharma)
│   └── integration/     # orquestrador ↔ servidores MCP com LLM falso
└── docs/
    ├── architecture.md
    ├── threat_model.md
    └── adr/             # registros de decisões de arquitetura
```

**Princípios:**

- A lógica dos agentes (`agents/`) não depende do MCP (`servers/`).
- O consenso (`consensus/`) é feito de funções puras, testáveis sem LLM.
- O agente bizantino é o mesmo agente honesto com um wrapper de falha, então a única diferença entre os dois é a falha injetada.
- Toda execução salva a config, a seed e as versões dos modelos em `results/<run_id>/`.

---

## Como executar

> Os comandos abaixo descrevem a interface planejada.

### Pré-requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) com pelo menos um modelo de visão
- Docker (opcional, para os experimentos distribuídos)

### Instalação

```bash
git clone https://github.com/<usuario>/byzantine-color-consensus.git
cd byzantine-color-consensus
uv sync
cp .env.example .env

ollama pull qwen2.5vl
ollama pull gemma3
ollama pull llava
```

### Rodar um experimento

```bash
# E1 com 3 juízes, 1 bizantino "furtivo", agregação por reputação
uv run bcc run configs/e1_discrimination.yaml --n 3 --f 1 --fault stealth --agg reputation

# Gerar relatório de uma execução
uv run bcc report results/<run_id>
```

### Modo distribuído

```bash
docker compose up --scale judge=4
uv run bcc run configs/e1_discrimination.yaml --transport http
```

### Testes

```bash
uv run pytest tests/unit
uv run pytest tests/integration
```

### Visualização

Abra `viz/index.html` no navegador e carregue um `results/<run_id>/trials.jsonl` para assistir à votação rodada a rodada, das cores fáceis às difíceis.

---

## Métricas

| Métrica | O que mede |
|---|---|
| Acurácia do consenso × ΔE00 | Onde o consenso deixa de funcionar |
| Ganho sobre agente individual | Quando o consenso ajuda e quando atrapalha |
| Erro em ΔE00 por rodada | Eficácia do ciclo crítica → revisão |
| Taxa de detecção do bizantino | Se a reputação identifica o agente falho |
| Taxa de `no_quorum` | Frequência de empates e falta de maioria |
| Latência e custo por rodada | Custo de adicionar agentes e rodadas |

---

## Roadmap

- [ ] Schemas e consenso (funções puras) com testes de unidade
- [ ] Gerador de estímulos por ΔE00 alvo
- [ ] Agente juiz falso reproduzindo a curva psicométrica
- [ ] Servidores MCP e pool de clientes assíncrono (stdio)
- [ ] Integração com modelos de visão via Ollama
- [ ] Wrapper de falhas bizantinas
- [ ] Pipeline descritor → crítico → revisor
- [ ] Debate em rodadas
- [ ] Modo distribuído com Docker Compose e HTTP
- [ ] Versão descentralizada (todos com todos)
- [ ] Notebooks de análise e relatório final

---

## Referências

- LAMPORT, L.; SHOSTAK, R.; PEASE, M. The Byzantine Generals Problem. *ACM Transactions on Programming Languages and Systems*, 1982.
- CASTRO, M.; LISKOV, B. Practical Byzantine Fault Tolerance. *OSDI*, 1999.
- SHARMA, G.; WU, W.; DALAL, E. N. The CIEDE2000 color-difference formula: implementation notes, supplementary test data, and mathematical observations. *Color Research & Application*, 2005.
- BERLIN, B.; KAY, P. *Basic Color Terms: Their Universality and Evolution*. University of California Press, 1969.
- CHAABOUNI, R. et al. [Communicating artificial neural networks develop efficient color-naming systems](https://doi.org/10.1073/pnas.2016569118). *PNAS*, 2021.
- ZHENG, L. et al. [Rethinking the Reliability of Multi-agent System: A Perspective from Byzantine Fault Tolerance](https://arxiv.org/abs/2511.10400). AAAI, 2026.
- [A Weighted Byzantine Fault Tolerance Consensus Driven Trusted Multiple Large Language Models Network](https://arxiv.org/abs/2505.05103). 2025.
- Avaliação de agentes LLM em um jogo de consenso bizantino sobre valores escalares: [arXiv:2603.01213](https://arxiv.org/abs/2603.01213), 2026.
- [Vision Language Models Inherit Human Color Perception](https://iclr.cc/virtual/2026/10016074). ICLR, 2026.
- GROVER, R. et al. [HueManity: Probing Fine-Grained Visual Perception in MLLMs](https://arxiv.org/abs/2506.03194). 2025.

---

## Autoria

Larissa Böhm Araújo, Ciência da Computação, IDP.