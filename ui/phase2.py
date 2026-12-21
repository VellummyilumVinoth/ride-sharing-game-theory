"""Phase 2 pages whose lectures have not been given yet. Each shows the plan from our proposal.

Modules are built only from lecture material (Weeks 1-10 so far). When a lecture is given, its owner replaces
the matching render function with a real page.
"""
from gt.params import DomainParams
from ui.style import coming_soon, module_header


def render_3(p: DomainParams) -> None:
    module_header("3", "Learning dynamics", "Fleets do not solve for equilibrium, they learn from experience. "
                  "Does day-by-day learning settle on a Nash equilibrium, and how fast does regret disappear?",
                  ["Fictitious play", "Regret matching", "External regret", "Convergence and cycling"],
                  "Wijerathne R. M. N. S.")
    coming_soon("Adaptive fleets on the Phase 1 fare game", "Dynamics & Learning in Games", [
        "Simulate 2 to 10 adaptive fleets, each with 3 or more fares, for 5,000 to 20,000 days on the 1A game.",
        "Use at least two learning rules: fictitious play and regret matching.",
        "Plot strategy paths and external regret over time, with its O(1/√T) decay.",
        "Show one game where learning converges and one where it keeps cycling.",
        "Compare the learned profits with the Module 1A equilibria and the Module 2A minmax floors.",
    ])


def render_5(p: DomainParams) -> None:
    module_header("5", "Carpool fares: the core and the Shapley value", "Riders heading the same way can share a "
                  "car and split the bill. Which splits keep every group in the carpool, and what is a fair share?",
                  ["Characteristic function v(S)", "The core", "Shapley value", "Monte Carlo permutations"],
                  "Vinoth V.")
    coming_soon("Coalitional value and the core", "Coalitional Games", [
        "Carpool value v(S) = Σ c({i}) − c(S), summed over the riders i in S: the rupees the group S saves by sharing a car.",
        "Test whether the core is non-empty with a linear program (scipy linprog) over all 2ᴺ − 1 coalition "
        "constraints, for 8 to 12 riders.",
    ])
    coming_soon("Exact and Monte Carlo Shapley fares", "Coalitional Games: the Shapley Value", [
        "Exact Shapley value over all 2ᴺ coalitions for 8 to 12 riders (up to 4,096 coalitions).",
        "A Monte Carlo permutation estimator for 25 to 50 riders with 2,000 or more sampled orders.",
        "Plot the runtime and the approximation error of the two methods.",
    ])


def render_6(p: DomainParams) -> None:
    module_header("6", "Stress tests: rings and algorithmic collusion", "Can drivers beat the platform's auction "
                  "by bidding as a group, and can pricing algorithms learn to keep fares high without talking?",
                  ["Bidding rings", "Multi-agent Q-learning", "Algorithmic collusion"], "Wijesekera H. T. J.")
    coming_soon("Bidding rings against the Module 4 auction", "Mechanism Design & Central Control", [
        "Let k of N drivers collude against the platform's ride auction and measure how much more the platform "
        "pays as k grows.",
    ])
    coming_soon("Q-learning fleets on the fare game", "Dynamics & Learning in Games", [
        "Two Q-learning fleets on the repeated 1A fare game, to test whether they reach the Module 2B collusive "
        "fares without any agreement.",
    ])
