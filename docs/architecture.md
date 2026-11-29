# Arquitetura

## Fluxo detalhado de uma rodada

```mermaid
sequenceDiagram
    participant cli as CLI
    participant orquestrador as Orquestrador
    participant ag1 as AG1
    participant ag2 as AG2
    participant ag3 as AG3
    participant consenso as Consenso
    participant trials as trials.jsonl

    cli->>orquestrador: inicia o experimento
    loop para cada um dos 10 níveis de ΔE00
        orquestrador->>orquestrador: sorteia qual cor mostrar (A ou B)
        par chamadas em paralelo
            orquestrador->>ag1: judge(amostra)
            ag1-->>orquestrador: voto (A ou B)
        and
            orquestrador->>ag2: judge(amostra)
            ag2-->>orquestrador: voto (A ou B)
        and
            orquestrador->>ag3: judge(amostra)
            alt responde a tempo
                ag3-->>orquestrador: voto (A ou B)
            else timeout
                orquestrador->>orquestrador: AG3 não vota (falha por queda)
            end
        end
        orquestrador->>consenso: aggregate(votos)
        alt maioria absoluta
            consenso->>consenso: status agreed, com decisão e dissidentes
        else empate ou sem maioria
            consenso->>consenso: status no_quorum
        end
        consenso-->>orquestrador: ConsensusResult
        orquestrador->>trials: grava decisão, gabarito e acerto
    end
    orquestrador-->>cli: resumo da execução
```
