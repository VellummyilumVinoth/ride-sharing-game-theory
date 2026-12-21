"""Mermaid diagrams for the "How it works" card at the top of each module, and the overview map."""

_STYLE = """
    classDef input fill:#eef4fc,stroke:#3987e5,color:#0d366b
    classDef solver fill:#ffffff,stroke:#52514e,color:#0b0b0b
    classDef result fill:#ecf7ec,stroke:#0ca30c,color:#063f06
    classDef soon fill:#fff6e0,stroke:#eda100,color:#7a5200,stroke-dasharray:4 3
"""

OVERVIEW = """
flowchart LR
    P["Sidebar<br/>scenario"]:::input
    A1["1A Fare game"]:::m1
    B1["1B Surge & entry"]:::m1
    C1["1C Congestion"]:::m1
    A2["2A Folk region"]:::m2
    B2["2B Collusion"]:::m2
    L3["3 Learning<br/>(coming soon)"]:::soon
    M4["4 Bayesian auction<br/>(tolls coming soon)"]:::p2
    S5["5 Carpool Shapley<br/>(coming soon)"]:::soon
    X6["6 Stress tests<br/>(coming soon)"]:::soon
    P --> A1 & B1 & C1
    P -.->|fare per km| S5
    A1 -->|NE solver| B1
    A1 -->|stage game| A2 --> B2
    A1 -.->|game to learn| L3
    C1 -.->|PoA to fix| M4
    M4 -.->|auction to attack| X6
    B2 -.->|collusion benchmark| X6
    classDef m1 fill:#eef4fc,stroke:#2a78d6,color:#0d366b
    classDef m2 fill:#e8f7f1,stroke:#1baf7a,color:#0b4d36
    classDef p2 fill:#fdf0ea,stroke:#eb6834,color:#7a2e0e
""" + _STYLE

M1A = """
flowchart LR
    P["Q, β, σ, c, κ, K"]:::input --> D["Demand<br/>Dᵢ = Q/2 − β(aᵢ − aⱼ)"]
    D --> U["Profit uᵢ = ((1−κ)aᵢ − c)·min(Dᵢ, K)"]
    U --> M["m × m payoff matrices A, B"]:::solver
    M --> I["IESDS<br/>remove dominated fares"]:::solver
    I --> S["Support enumeration<br/>indifference equations"]:::solver
    S --> N["Nash equilibria"]:::result
    Z["Zone game (zero-sum)"]:::input --> LP["LP: max w"]:::solver --> V["Safest mix, value"]:::result
""" + _STYLE

M1B = """
flowchart LR
    P["Platform<br/>Normal or Surge"]:::input --> F1["F1<br/>enter or stay"]
    F1 --> F2["F2 cannot see F1<br/>(information set)"]
    F2 --> B["Platform bonus<br/>if both enter"]
    B --> T["10 terminal payoffs"]:::solver
    T --> G["Generalized backward induction<br/>solve smallest subgames first"]:::solver
    G --> R["SPNE: a credible plan"]:::result
""" + _STYLE

M1C = """
flowchart LR
    D["d drivers per hour"]:::input --> R["Each picks a route"]
    R --> X["Traffic xₑ on each road"]
    X --> T["Travel time<br/>tₑ = t⁰ₑ[1 + 0.15(xₑ/kₑ)⁴]"]
    T -->|faster route exists| R
    T --> W["Wardrop equilibrium<br/>(selfish)"]:::result
    X --> O["Planner minimises<br/>C(f) = Σ xₑ tₑ(xₑ)"]:::solver --> SO["Social optimum"]:::result
    W & SO --> P["Price of Anarchy<br/>C(NE) / C(OPT)"]:::result
""" + _STYLE

M2A = """
flowchart LR
    G["1A stage game<br/>played every day"]:::input --> PTS["All payoff pairs u(a)"]
    PTS --> V["Feasible set V = conv{u(a)}"]:::solver
    G --> MM["Minmax floors<br/>pure mᵢ, mixed μᵢ (LP)"]:::solver
    V & MM --> VS["Folk region V*<br/>vᵢ > μᵢ"]:::result
""" + _STYLE

M2B = """
stateDiagram-v2
    direction LR
    [*] --> Agreement
    Agreement --> Agreement: both charge a* (earn uᵢ(a*))
    Agreement --> Punishment: a fleet undercuts (earns dᵢ once)
    Punishment --> Punishment: stage NE for ever (earn eᵢ)
    note right of Agreement
        Holds if δ ≥ (dᵢ − uᵢ(a*)) / (dᵢ − eᵢ)
    end note
"""

M3 = """
flowchart LR
    S["Each fleet picks a fare"]:::input --> O["See rivals' fares<br/>and own profit"]
    O --> U1["Fictitious play<br/>count rivals' past fares"]:::solver
    O --> U2["Regret matching<br/>regret for each fare"]:::solver
    O --> U3["Hedge<br/>weights ∝ exp(η·payoff)"]:::solver
    U1 & U2 & U3 --> N["Choose tomorrow's fare"]
    N -->|next day| S
    O --> R["Average regret → 0<br/>like 1/√T"]:::result
""" + _STYLE

M4 = """
flowchart LR
    N["Nature draws costs<br/>θᵢ ~ F"]:::input --> S["Each driver sees<br/>only its own θᵢ"]
    S --> B["All bid at once<br/>bᵢ = b*(θᵢ)"]
    B --> W["Lowest bid wins"]:::solver
    W --> F["First price: paid own bid<br/>(Bayesian Nash equilibrium)"]:::result
    W --> V["VCG / second price: paid next-lowest<br/>(truth is a dominant strategy)"]:::result
    X["1C selfish traffic"]:::input --> T["Toll τₑ = xₑ* t′ₑ(xₑ*)"]:::solver --> O["Selfish routing = optimum<br/>PoA = 1"]:::result
""" + _STYLE

M4_BAYES = """
flowchart LR
    N["Nature draws costs<br/>θᵢ ~ F"]:::input --> S["Each driver sees<br/>only its own θᵢ"]
    S --> B["All bid at once<br/>bᵢ = sᵢ(θᵢ)"]
    B --> W["Lowest bid wins<br/>and is paid its bid"]:::solver
    W --> U["Uᵢ = (b − θᵢ)·P(win | b)"]:::solver
    U --> E["Bayesian Nash equilibrium<br/>b*(θ) = θ + (θmax − θ)/N"]:::result
""" + _STYLE

M5 = """
flowchart LR
    R["N riders on Galle Road<br/>xᵢ km from Fort"]:::input --> C["c(S): cheapest cars<br/>for each group S"]
    C --> V["Savings v(S) = Σ c({i}) − c(S)"]
    V --> L["Core LP<br/>2ᴺ − 1 constraints"]:::solver --> K["Stable split?<br/>core empty or not"]:::result
    V --> E["Exact Shapley<br/>all 2ᴺ coalitions"]:::solver --> F["Fair fare per rider"]:::result
    V --> M["Monte Carlo Shapley<br/>random rider orders"]:::solver --> F
""" + _STYLE

M6 = """
flowchart LR
    subgraph Ring["Bidding ring vs the Module 4 auction"]
        K["k drivers agree"]:::input --> C["Only the cheapest member bids"]
        C --> P["Price set by the next honest driver"]:::result
        P --> RP["Reserve price r caps the damage"]:::solver
    end
    subgraph QL["Q-learning fleets on the 1A fare game"]
        S["State: yesterday's fares"]:::input --> A["ε-greedy fare"]
        A --> PR["Profit"] --> Q["Update Q(s, a)"]:::solver
        Q -->|next day| S
        Q --> D["Collusion index Δ<br/>and deviation test"]:::result
    end
""" + _STYLE
