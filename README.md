# Urban Ride-Sharing Ecosystem: Game-Theoretic Simulation Dashboard

Game Theory (CS5824), Group I. A Streamlit dashboard for the Colombo ride-sharing ecosystem described in our
phased proposal. Phase 1 (Modules 1A, 1B, 1C, 2A, 2B) and Phase 2 (Modules 3, 4, 5 and 6) are working.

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

**3. Learning dynamics.** Fleets do not solve for equilibrium; they learn. N = 2 to 10 fleets with 3 to 6
fares play the N-fleet version of the 1A game (`D_i = Q/N − β(a_i − ā_{−i})`) for 5,000 to 20,000 days under
*fictitious play* (best response to the rivals' past play), *regret matching* and *Hedge* (multiplicative
weights). Average *external regret* falls like O(1/√T). In the fare game play settles on a stage Nash
equilibrium; in the *hotspot chase* (a Shapley-type 3-zone game) fictitious play cycles for ever while
regret still vanishes. Learned profits are compared with the 1A equilibria and the 2A minmax floors.

**4. Bayesian games and central control.** The platform buys a ride from N = 5 to 20 drivers whose costs θᵢ are
private (Uniform or Normal). In the first-price auction the *Bayesian Nash equilibrium* bid is
`b*(θ) = θ + ∫_θ^θmax (1 − F)^{N−1} / (1 − F(θ))^{N−1}` (θ + (θmax − θ)/N for Uniform), simulated over 1,000+
draws; it pays the same on average as the second-price auction (revenue equivalence). *VCG* with Clarke
payments buys k rides and pays each winner the (k+1)-th lowest report; a profit grid over every true cost and
misreport shows it is truthful (*DSIC*) and never loses money (*IR*). *Pigouvian tolls* `τ_e = x_e* t′_e(x_e*)`
on the 1C roads make selfish routing optimal: the PoA drops to 1 and Braess's paradox disappears.

**5. Coalitional games and the Shapley value.** Riders along Galle Road share cars to Fort. A coalition's cost
`c(S)` is the cheapest way to carry it in cars of s seats (flag-down fare, per-km fare for the farthest rider,
pickup detours), and `v(S) = Σ c({i}) − c(S)` is what it saves. A *least-core LP* with 2ᴺ − 1 coalition
constraints (4,095 for N = 12) tests whether the *core* is non-empty: it is often empty when riders do not
fill the cars evenly. The *exact Shapley value* (all 2ᴺ coalitions) gives fair fares for 8 to 12 riders; a
*Monte Carlo permutation estimator* handles 25 to 50 riders, with error and runtime plots.

**6. Adversarial stress tests.** A *bidding ring* of k drivers against the Module 4 auction: second-price is
truthful for each driver alone but not collusion-proof, and a reserve price limits the damage. Two
*Q-learning* fleets on the 1A fare game learn from profit alone; the *collusion index* Δ measures how close they
get to the 2B collusive profit, and a forced-undercut *impulse response* checks whether the rival punishes.

## Using the dashboard

- **Top bar:** Overview, then three dropdown menus that follow the project brief: *Module 1 · One-shot games*
  (1A, 1B, 1C), *Module 2 · Repeated games* (2A, 2B) and *Phase 2 · Modules 3–6*.
- **Sidebar:** the shared scenario sliders. They apply to every page and keep their values when you switch.
- **Each page:** a breadcrumb shows where the module sits in the brief, a "How it works" diagram shows the
  model, and previous/next links at the bottom step through the modules in order. Only the open page is
  computed, so switching is quick.
- **Overview:** headline numbers for the current scenario, a map of how the modules connect, and a card for
  every module with a link to open it.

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
  m3_learning.py       N-fleet fare game, fictitious play, regret matching, Hedge, external regret
  m4_mechanism.py      first-price BNE, Monte Carlo auctions, VCG (k rides), DSIC grid, Pigouvian tolls
  m5_coalitions.py     carpool c(S)/v(S), least-core LP, exact and Monte Carlo Shapley, benchmark
  m6_stress.py         bidding rings and reserve prices, Q-learning fleets, collusion index, impulse response
ui/                    one Streamlit page per module (tab_1a.py ... tab_6.py)
  nav.py               page registry: top navigation sections, overview cards, previous/next links
  diagrams.py          Mermaid diagrams for each module's "How it works" card and the overview map
  style.py             design system: colours, Plotly template, CSS, cards, KPI tiles, status badges
.streamlit/config.toml theme (brand colour, fonts, light mode)
tests/                 test_solvers.py (Phase 1), test_m3.py ... test_m6.py (Phase 2), test_app.py (renders every page)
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
| 3 Learning dynamics | Wijerathne R. M. N. S. | `gt/m3_learning.py` | `ui/tab_3.py` |
| 4 Bayesian games and central control | Karunarathna W. K. | `gt/m4_mechanism.py` | `ui/tab_4.py` |
| 5 Coalitional games and Shapley value | Vinoth V. | `gt/m5_coalitions.py` | `ui/tab_5.py` |
| 6 Adversarial stress tests | Wijesekera H. T. J. | `gt/m6_stress.py` | `ui/tab_6.py` |

To add a module: write the solver in `gt/`, a page with a `render(params)` function in `ui/`, add an entry for
it in `ui/nav.py`, and add a test file in `tests/`.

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
- Module 3 learns on the 1A game (and its N-fleet version) and checks learned profits against 1A and 2A.
- Module 4's tolls are computed on the 1C network and remove its Price of Anarchy and Braess's paradox.
- Module 5's per-km fare is the 1A Standard fare (Rs 75/km) times the surge σ.
- Module 6 attacks Module 4's second-price auction and runs Q-learning on the 1A/2A fare game, measured
  against the 2B collusive outcome.

## Default values and why

- Fares for a 10 km trip: Low Rs 600, Standard Rs 750, Surge Rs 1,000 (Premium Rs 1,200 in the 4 × 4 game);
  m = 5 or 6 spreads levels from Rs 550 to Rs 1,050. All are multiplied by σ.
- β = 1.0 and K = 400 (equal to Q) make undercutting tempting: (Surge, Surge) maximises joint profit but is
  not a stage equilibrium, so collusion needs patience (Grim Trigger needs δ ≥ 0.135 with (Low, Low) as the
  punishment). With K below Q, (Surge, Surge) becomes a stage equilibrium and 2B has nothing to show.
- The 1C corridor (Maharagama to Fort) has 6 road segments plus an optional flyover. Travel times and
  capacities are illustrative, not survey data. Braess's paradox appears between about 1,500 and 3,900
  drivers per hour.

## Checks against textbook results (tests/test_solvers.py)

- Prisoner's Dilemma: IESDS leaves (D, D); Grim Trigger needs δ ≥ 0.2; the 4-round cycle
  (C,C), (D,D), (D,D), (D,D) needs δ ≥ (1/5)^(1/4) ≈ 0.669.
- Matching Pennies: the unique equilibrium is (½, ½); pure minmax 1, mixed minmax 0.
- Rock-Paper-Scissors LP: uniform strategies, value 0. A 6 × 6 game checks 923 support pairs.
- The 1B tree has 10 terminal nodes, 4 decision levels and 2 imperfect-information sets.

## Known limits

- Support enumeration uses equal-size supports, which finds every equilibrium of a non-degenerate game.
  Degenerate games (ties in payoffs) can have extra equilibria it does not list.
- 1C uses continuous flow (allowed by the brief). An atomic version with individual drivers can be added.
- The min-δ heatmap rounds each target to a K-day cycle, so the cycle's average is close to, not exactly,
  the target.

## Sources

Phase 1 and the Bayesian game in Module 4 follow the CS5824 lectures (Weeks 1 to 10). The topics covered later
in the syllabus use the standard textbook definitions:

- Y. Shoham and K. Leyton-Brown, *Multiagent Systems: Algorithmic, Game-Theoretic, and Logical Foundations*.
  Cambridge Univ. Press, 2009 (coalitional games, the core, the Shapley value, mechanism design, learning).
- G. W. Brown, "Iterative solution of games by fictitious play," 1951; S. Hart and A. Mas-Colell, "A simple
  adaptive procedure leading to correlated equilibrium," *Econometrica*, 2000 (Module 3).
- W. Vickrey, "Counterspeculation, auctions, and competitive sealed tenders," *J. Finance*, 1961; E. H. Clarke,
  "Multipart pricing of public goods," *Public Choice*, 1971 (Module 4 VCG).
- L. S. Shapley, "A value for n-person games," 1953; J. Castro, D. Gómez and J. Tejada, "Polynomial calculation
  of the Shapley value based on sampling," *Comput. Oper. Res.*, 2009 (Module 5).
- E. Calvano, G. Calzolari, V. Denicolò and S. Pastorello, "Artificial intelligence, algorithmic pricing, and
  collusion," *Amer. Econ. Rev.*, 2020 (Module 6).
