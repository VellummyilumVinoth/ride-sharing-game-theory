# Urban Ride-Sharing Ecosystem: Game-Theoretic Simulation Dashboard

Game Theory (CS5824), Group I. A Streamlit dashboard for the Colombo ride-sharing ecosystem described in our
phased proposal. Phase 1 (Modules 1A, 1B, 1C, 2A, 2B) is working. In Phase 2, the Bayesian game part of Module 4
is working; the rest of Phase 2 shows a "coming soon" plan until its lecture is given (we build only from
lecture material).

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py               # opens http://localhost:8501
python -m pytest -q                # solver checks + a full-app render test
```

Python 3.10 or newer.

## What we are doing

Ride-hailing in a city is full of strategic tension. Fleets compete on fares, every driver picks the
fastest road, fleets meet each other every day, and the platform sets the rules. We model one ride-sharing
market in Colombo with three kinds of agents:

- **Fleets** F₁, F₂ set fares, choose pickup zones and enter or skip busy areas.
- **Riders** arrive at Q per hour and move to the cheaper fleet with price sensitivity β.
- **The platform** sets the surge multiplier σ, its commission κ and driver bonuses b (and acts as a
  regulator in Phase 2).

Each module studies one tension with one game-theory tool. All payoffs are generated from real domain
quantities (fares in rupees, rides per hour, minutes of travel time) set by the sidebar sliders, so the
dashboard is a simulator of the market, not a generic matrix calculator.

## Concepts by module

**1A. Normal-form games and IESDS.** Two fleets pick a fare at the same time. A fare is *strictly dominated*
if another fare earns more whatever the rival does; *IESDS* removes such fares again and again. What is left
is solved for *Nash equilibria* (no fleet gains by changing its fare alone) by *support enumeration*: guess
which fares each fleet uses, make the rival indifferent between them, and check no unused fare pays more.
A *zero-sum* zone game (one fleet's market-share gain is the other's loss) is solved by linear programming,
which gives each fleet's safest mixed strategy and the value of the game.

**1B. Extensive-form games and SPNE.** Moves happen in order: the platform sets surge, then fleets decide to
enter an event zone, then the platform decides on a bonus. F₂ does not see F₁'s move, so its two decision
points form an *information set*. A *subgame perfect Nash equilibrium* must be an equilibrium in every
subgame, which rules out empty threats. *Generalized backward induction* solves the smallest subgames first
(a normal-form game where an information set is involved) and folds the results up to the root. Example
finding: the platform never pays the bonus, because once fleets have entered, the bonus is pure cost.

**1C. Congestion games and the Price of Anarchy.** Each driver picks the fastest route, and travel time on a
road grows with traffic (the BPR function `t = t0 [1 + 0.15 (x/k)^4]`). The selfish outcome is the *Wardrop
equilibrium*; a central planner would choose the *social optimum*. Their cost ratio is the *Price of
Anarchy* (PoA). *Braess's paradox*: opening a new flyover can make everyone's trip longer.

**2A. Repeated games: geometry.** The 1A fare game is played every day. A fleet's *minmax* value is the lowest
payoff the rival can force on it (pure mᵢ, or mixed μᵢ via an LP). The *feasible set* V holds every
average payoff the fleets can reach, and the *Folk Theorem region* V* keeps those above both minmax floors.

**2B. Trigger strategies.** Under *Grim Trigger* both fleets keep fares high (collude) and punish any
undercut by playing the stage Nash equilibrium for ever. Collusion survives when the fleets are patient
enough: `δ ≥ (dᵢ − uᵢ(a*)) / (dᵢ − eᵢ)`. Payoffs inside V* are reached by repeating a *K-day cycle* of fare
pairs. The *one-shot deviation principle* checks each day of the cycle in an *augmented stage game*, and a
heatmap shows the minimum patience δ needed for every target payoff.

**4. Bayesian games (live).** A static game of incomplete information, following the Week 8 lecture: nature
draws each driver's private cost θᵢ ~ F (Uniform or Normal), each driver sees only its own cost, and all bid at
once for a ride; the lowest bid wins and is paid its bid. With symmetric linear strategies b = a + cθ (the
lecture's method) the Bayesian Nash equilibrium is `b*(θ) = θ + (θmax − θ)/N`; for any distribution (the
lecture's "relaxing constraints" case) `b*(θ) = θ + ∫_θ^θmax (1 − F)^{N−1} / (1 − F(θ))^{N−1}`. The page simulates
1,000+ type draws and shows that b* maximises (b − θ)·P(win | b), the lecture's expected-payoff optimisation.

**Coming soon.** Module 3 (learning dynamics), the central-control half of Module 4 (VCG mechanism, Pigouvian
tolls), Module 5 (the core and the Shapley value) and Module 6 (bidding rings, Q-learning collusion). Each page
shows the plan from our proposal and the lecture it waits for.

## Using the dashboard

- **Top bar:** Overview, then three dropdown menus that follow the project brief: *Module 1 · One-shot games*
  (1A, 1B, 1C), *Module 2 · Repeated games* (2A, 2B) and *Phase 2 · Modules 3–6*. Pages marked "(soon)" wait
  for their lecture and show the plan from our proposal.
- **Sidebar:** the shared scenario sliders. They apply to every page and keep their values when you switch.
- **Each page:** a breadcrumb shows where the module sits in the brief, a "How it works" diagram shows the
  model, and previous/next links at the bottom step through the modules in order. Only the open page is
  computed, so switching is quick.
- **Overview:** headline numbers for the current scenario, a map of how the modules connect, and a card for
  every module, marked Live or Coming soon, with a link to open it.

## Layout

```
app.py                 entry point: shared sidebar + top navigation bar (st.navigation), one page per module
gt/                    solvers (pure Python, no Streamlit), one file per module
  params.py            DomainParams (the shared sliders) and fare levels
  m1a_normal_form.py   payoff generator, IESDS, support enumeration, zero-sum zone LP, envelopes
  m1b_extensive.py     surge/entry game tree, generalized backward induction (SPNE)
  m1c_congestion.py    road network, BPR latency, Wardrop equilibrium, social optimum, PoA, Braess
  m2a_repeated.py      pure/mixed minmax, feasible set V, Folk region V*
  m2b_trigger.py       Grim Trigger, K-step cycles, augmented stage game, min-delta heatmap
  m4_mechanism.py      private cost types, first-price auction BNE, Monte Carlo, best-response check
ui/                    one Streamlit page per module (tab_1a.py ... tab_2b.py, tab_4.py)
  nav.py               page registry: top navigation sections, overview cards, previous/next links
  diagrams.py          Mermaid diagrams for each module's "How it works" card and the overview map
  phase2.py            "coming soon" pages for Modules 3, 5 and 6
  style.py             design system: colours, Plotly template, CSS, cards, KPI tiles, status badges
.streamlit/config.toml theme (brand colour, fonts, light mode)
tests/                 test_solvers.py (Phase 1), test_m4.py (Bayesian auction), test_app.py (renders every page)
```

## Who edits what

| Module | Owner | Solver | Page |
|---|---|---|---|
| 1A Normal form and IESDS | Kulathunga W. P. M. W. | `gt/m1a_normal_form.py` | `ui/tab_1a.py` |
| 1B Extensive form and SPNE | Vishmani P. C. | `gt/m1b_extensive.py` | `ui/tab_1b.py` |
| 1C Congestion and PoA | Wijerathne R. M. N. S. | `gt/m1c_congestion.py` | `ui/tab_1c.py` |
| 2A Repeated game geometry | Karunarathna W. K. | `gt/m2a_repeated.py` | `ui/tab_2a.py` |
| 2B Trigger strategies | Vinoth V. | `gt/m2b_trigger.py` | `ui/tab_2b.py` |
| Dashboard architecture | Wijesekera H. T. J. | `gt/params.py` | `app.py`, `ui/common.py` |
| 3 Learning dynamics (coming soon) | Wijerathne R. M. N. S. | `gt/m3_...py` | `ui/phase2.py` → `ui/tab_3.py` |
| 4 Bayesian games and central control | Karunarathna W. K. | `gt/m4_mechanism.py` | `ui/tab_4.py` |
| 5 Coalitional games and Shapley value (coming soon) | Vinoth V. | `gt/m5_...py` | `ui/phase2.py` → `ui/tab_5.py` |
| 6 Adversarial stress tests (coming soon) | Wijesekera H. T. J. | `gt/m6_...py` | `ui/phase2.py` → `ui/tab_6.py` |

To add a module: write the solver in `gt/`, a page with a `render(params)` function in `ui/`, point its entry in
`ui/nav.py` at that function (and set `live=True`), and add a test file in `tests/`. Build only from lecture
material.

To keep the look consistent, build pages from `ui/style.py`: `module_header(...)` at the top, `st.metric` tiles
for key numbers, `with card(title, subtitle):` for each section, `chart(fig)` for Plotly figures (it applies the
shared template), `show_badge(ok, text)` for yes/no results, and `how_to_read(text)` under a chart. Use the
colour constants (`BLUE`, `ORANGE`, `AQUA`, ...) in that order for series; never pick ad hoc colours.

## How the modules connect

- Every payoff comes from the sidebar (`DomainParams`): demand Q, surge σ, cost c, commission κ, price
  sensitivity β, fleet capacity K, road capacity scale and patience δ.
- The fare game `u_i(a) = ((1 − κ) a_i − c) · min{D_i(a), K}` with `D_i = min{Q, max{0, Q/2 − β(a_i − a_j)}}`
  is built once in 1A and reused as the stage game of 2A and 2B.
- 1B uses the 1A support-enumeration solver for the subgames with information sets.
- Module 4's Normal cost distribution is centred on the sidebar trip cost c.
- Planned: Module 3 learns on the 1A game, Module 4's tolls fix the 1C Price of Anarchy, Module 6 attacks the
  Module 4 auction and tests 2B-style collusion by learning fleets.

## Default values and why

- Fares for a 10 km trip: Low Rs 600, Standard Rs 750, Surge Rs 1,000 (Premium Rs 1,200 in the 4 × 4 game);
  m = 5 or 6 spreads levels from Rs 550 to Rs 1,050. All are multiplied by σ.
- β = 1.0 and K = 400 (equal to Q) make undercutting tempting: (Surge, Surge) maximises joint profit but is
  not a stage equilibrium, so collusion needs patience (Grim Trigger needs δ ≥ 0.135 with (Low, Low) as the
  punishment). With K below Q, (Surge, Surge) becomes a stage equilibrium and 2B has nothing to show.
- The 1C corridor (Maharagama to Fort) has 6 road segments plus an optional flyover. Travel times and
  capacities are illustrative, not survey data. Braess's paradox appears between about 1,500 and 3,900
  drivers per hour.

## Checks against textbook results (tests/test_solvers.py, tests/test_m4.py)

- Prisoner's Dilemma: IESDS leaves (D, D); Grim Trigger needs δ ≥ 0.2; the 4-round cycle
  (C,C), (D,D), (D,D), (D,D) needs δ ≥ (1/5)^(1/4) ≈ 0.669.
- Matching Pennies: the unique equilibrium is (½, ½); pure minmax 1, mixed minmax 0.
- Rock-Paper-Scissors LP: uniform strategies, value 0. A 6 × 6 game checks 923 support pairs.
- The 1B tree has 10 terminal nodes, 4 decision levels and 2 imperfect-information sets.
- First-price auction (lecture, Week 8): two bidders with values on U[0, 1] bid v/2; for N drivers with costs
  on U[θmin, θmax] the solver matches θ + (θmax − θ)/N; b* maximises the driver's expected profit; in the
  Monte Carlo run the cheapest driver always wins and the average payment equals the expected second-lowest
  cost.
- Every page (overview, live modules and coming-soon pages) renders without an exception (tests/test_app.py).

## Known limits

- Support enumeration uses equal-size supports, which finds every equilibrium of a non-degenerate game.
  Degenerate games (ties in payoffs) can have extra equilibria it does not list.
- 1C uses continuous flow (allowed by the brief). An atomic version with individual drivers can be added.
- The min-δ heatmap rounds each target to a K-day cycle, so the cycle's average is close to, not exactly,
  the target.
- Module 4's Normal costs use a fixed spread of (θmax − θmin)/5, cut to the cost range.

## Sources

This branch uses only the CS5824 lecture material (Weeks 1 to 10). The `main` branch also has the later
syllabus topics (learning, coalitional games, mechanism design), built from the standard textbook definitions.
