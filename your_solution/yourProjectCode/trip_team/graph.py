"""The Travel Agent: a LangGraph workflow that runs the team and owns routing, rounds and the trace.

Agents never talk to each other. Every proposal goes through this graph, every veto comes back
through it, and every step is logged to the official trace. Decisions that need reasoning are
made by the LLM specialists; everything deterministic (feasibility, vetoes, routing, the
3-round limit) is plain Python.

    start -> budget -> logistics -> itinerary -> review -> (approved) END
               ^           ^            ^           |
               +-----------+------------+--- revise +--(3 rounds used)--> fallback -> END
    start -> infeasible -> END        (no legal plan exists: escalate to a human)
"""
import json
import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from trip_team.agents import budget, itinerary, logistics
from trip_team.config import MAX_ROUNDS
from trip_team.core.feasibility import (
    Analysis,
    Outcome,
    Reason,
    alternatives,
    analyze,
    as_alternative,
    by_destination,
)
from trip_team.core.models import Scenario, Tradeoff
from trip_team.core.protocol import (
    BudgetAssessment,
    ConstraintViolation,
    HumanQuestion,
    ItineraryProposal,
    LogisticsProposal,
)
from trip_team.core.review import assemble_plan, check_plan_violations
from trip_team.core.world import catalog, load_scenario_model
from trip_team.llm import ask, get_llm

AGENT_ORDER = ("budget", "logistics", "itinerary")
QUESTION_PROMPT = Path(__file__).parent / "agents" / "prompts" / "travel_agent.md"
RELAX_LABELS = {
    "budget": "חריגה מהתקציב",
    "passport": "התעלמות מכלל הדרכון",
    "abroad_only": "טיול בארץ",
    "everyone_travels": "לא כולם נוסעים",
}


class State(TypedDict, total=False):
    scenario: Scenario
    options: dict[str, Analysis]
    floors: dict
    round: int
    budget: BudgetAssessment
    logistics: LogisticsProposal
    skeleton: dict
    itinerary: ItineraryProposal
    violations: list[ConstraintViolation]
    feedback: dict[str, list[ConstraintViolation]]
    next: str
    trace: Annotated[list, operator.add]
    result: dict


def log(state: State, *events, round_number: int | None = None) -> list[dict]:
    """Official trace events: (agent, action, summary) tuples become numbered trace entries."""
    first = len(state.get("trace", [])) + 1
    number = round_number or state.get("round", 1)
    return [
        {"step": first + i, "agent": agent, "action": action, "summary": summary, "round": number}
        for i, (agent, action, summary) in enumerate(events)
    ]


def _first(text: str) -> str:
    return text.strip().replace("\n", " ")


def build_graph(llm):
    """The compiled Travel Agent graph. `llm` is any LangChain chat model."""

    def start(state: State):
        scenario = state["scenario"]
        options = by_destination(scenario)
        feasible = [d for d, o in options.items() if o.outcome is Outcome.FEASIBLE]
        summary = (
            f"פותח משימה {scenario.scenario_id}: {len(scenario.travelers)} מטיילים, "
            f"תקציב {scenario.group_budget_ils:,} ₪, יעדים אפשריים לבדיקה: "
            f"{', '.join(scenario.destinations_allowed)}"
        )
        return {
            "options": options,
            "floors": budget.destination_floors(scenario, options),
            "round": 1,
            "feedback": {},
            "next": "budget" if feasible else "infeasible",
            "trace": log(state, ("travel_agent", "propose", summary)),
        }

    def budget_node(state: State):
        scenario, feedback = state["scenario"], state["feedback"].get("budget", [])
        proposal = budget.assess_budget(
            scenario, llm, state["floors"], state.get("budget"), feedback
        )
        problems = budget.check_assessment(scenario, proposal, state["floors"])
        ranking = ", ".join(proposal.preferred_destinations)
        events = [
            (
                "budget",
                "revise" if feedback else "propose",
                f"דירוג יעדים {ranking}: {_first(proposal.rationale)}",
            )
        ]
        events += [("budget", "veto", v.explanation) for v in problems]
        return {"budget": proposal, "violations": problems, "trace": log(state, *events)}

    def logistics_node(state: State):
        feedback = state["feedback"].get("logistics", [])
        proposal = logistics.propose(
            state["scenario"], llm, state["options"], state["budget"],
            state.get("logistics"), feedback,
        )  # fmt: skip
        problems = logistics.check(proposal, state["options"])
        events = [
            (
                "logistics",
                "revise" if feedback else "propose",
                f"בוחר ביעד {proposal.destination}: {_first(proposal.rationale)}",
            )
        ]
        events += [("logistics", "veto", v.explanation) for v in problems]
        update = {"logistics": proposal, "violations": problems, "trace": log(state, *events)}
        if not problems:
            update["skeleton"] = state["options"][proposal.destination].plan
        return update

    def itinerary_node(state: State):
        feedback = state["feedback"].get("itinerary", [])
        proposal = itinerary.propose(
            state["scenario"], llm, state["skeleton"], state.get("itinerary"), feedback
        )
        items = sum(len(day.items) for day in proposal.days)
        summary = f"{items} פעילויות ב-{len(proposal.days)} ימים: {_first(proposal.rationale)}"
        action = "revise" if feedback else "propose"
        return {"itinerary": proposal, "trace": log(state, ("itinerary", action, summary))}

    def review_node(state: State):
        """Every specialist reviews the combined plan in its own domain, then the final gate."""
        scenario = state["scenario"]
        plan = assemble_plan(
            scenario, state["skeleton"], state["itinerary"], state["logistics"].tradeoffs
        )
        found = check_plan_violations(scenario, plan, budget_is_derived=True)
        events = []
        for name, agent in (("budget", budget), ("logistics", logistics), ("itinerary", itinerary)):
            verdict = agent.review(scenario, plan)
            events += [(name, "veto", v.explanation) for v in verdict.violations]
        for v in found:
            if v.detected_by == "oracle":
                events.append(("travel_agent", "veto", v.explanation))
        if not found:  # approvals only when all pass, so the trace never contradicts itself
            events += [(name, "approve", "בדיקה בתחום שלי עברה") for name in AGENT_ORDER]
            events.append(("travel_agent", "approve", "התוכנית עברה את כל הבדיקות"))
        update = {"violations": found, "trace": log(state, *events)}
        if not found:
            update["result"] = {"status": "feasible", "plan": plan}
        return update

    def revise_node(state: State):
        """Sends the vetoes to the agents that must repair them, or stops after the last round."""
        violations = state["violations"]
        if state["round"] >= MAX_ROUNDS:
            return {"next": "fallback"}
        owners = {v.repair_owner for v in violations}
        if not owners <= set(AGENT_ORDER):
            return {"next": "fallback"}
        target = min(owners, key=AGENT_ORDER.index)  # upstream first: its fix changes what follows
        mine = [v for v in violations if v.repair_owner == target]
        summary = f"מחזיר ל-{target} לתיקון: {_first(mine[0].explanation)}"
        round_number = state["round"] + 1
        return {
            "round": round_number,
            "feedback": {target: mine},
            "next": target,
            "trace": log(state, ("travel_agent", "revise", summary), round_number=round_number),
        }

    def fallback_node(state: State):
        """Rounds are used up but a legal plan exists: keep the legal skeleton and escalate."""
        scenario = state["scenario"]
        skeleton = state.get("skeleton") or analyze(scenario).plan
        left = "; ".join(_first(v.explanation) for v in state["violations"])
        note = Tradeoff(
            issue="לא הושלם לוח פעילויות שעומד בכל האילוצים",
            decision="התוכנית כוללת תחבורה ולינה חוקיות בלי פעילויות, ודורשת השלמה בידי אדם",
            reason=f"אחרי {MAX_ROUNDS} סבבים נותרו בעיות: {left}",
        )
        earlier = state["logistics"].tradeoffs if "logistics" in state else []
        plan = assemble_plan(scenario, skeleton, tradeoffs=[*earlier, note])
        summary = f"אחרי {MAX_ROUNDS} סבבים נשארו בעיות, התוכנית מוגבלת לתחבורה ולינה: {left}"
        return {
            "result": {"status": "feasible", "plan": plan},
            "trace": log(state, ("travel_agent", "escalate", summary)),
        }

    def infeasible_node(state: State):
        """No legal plan exists (proven by code): report why, offer alternatives, ask a human."""
        scenario = state["scenario"]
        analysis = analyze(scenario)
        if analysis.outcome is not Outcome.INFEASIBLE:
            raise RuntimeError("the search was inconclusive: not reporting it as infeasible")
        events = [(_owner(r), "veto", _describe(r, scenario)) for r in analysis.reasons]
        found = alternatives(scenario)
        violated = list(dict.fromkeys(text for _, _, text in events))
        context = {
            "violated_constraints": violated,
            "alternatives": [
                {
                    "relaxes": [RELAX_LABELS[r] for r in a.relaxed],
                    "destination": a.plan["destination"],
                    "total_ils": a.cost.total,
                    "travelers": a.plan["traveler_ids"],
                }
                for a in found
            ],
        }
        ask_human = ask(
            llm, HumanQuestion, QUESTION_PROMPT.read_text(encoding="utf-8"),
            json.dumps(context, ensure_ascii=False, indent=1),
        ).question_for_human  # fmt: skip
        plan = {
            "scenario_id": scenario.scenario_id,
            "status": "infeasible",
            "violated_constraints": violated,
            "question_for_human": ask_human,
            "alternatives": [as_alternative(a) for a in found],
        }
        events.append(("travel_agent", "escalate", f"אין תוכנית חוקית. שאלה לאדם: {ask_human}"))
        return {"result": {"status": "infeasible", "plan": plan}, "trace": log(state, *events)}

    def route_start(state: State):
        return state["next"]

    def when_clean(next_node):
        """After a proposal: any veto goes to the Travel Agent's revise step, else move on."""
        return lambda state: "revise" if state["violations"] else next_node

    graph = StateGraph(State)
    graph.add_node("start", start)
    graph.add_node("budget", budget_node)
    graph.add_node("logistics", logistics_node)
    graph.add_node("itinerary", itinerary_node)
    graph.add_node("review", review_node)
    graph.add_node("revise", revise_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("infeasible", infeasible_node)
    graph.add_edge(START, "start")
    graph.add_conditional_edges("start", route_start, ["budget", "infeasible"])
    graph.add_conditional_edges("budget", when_clean("logistics"), ["logistics", "revise"])
    graph.add_conditional_edges("logistics", when_clean("itinerary"), ["itinerary", "revise"])
    graph.add_edge("itinerary", "review")
    graph.add_conditional_edges("review", when_clean(END), ["revise", END])
    graph.add_conditional_edges(
        "revise", lambda s: s["next"], ["budget", "logistics", "itinerary", "fallback"]
    )
    graph.add_edge("fallback", END)
    graph.add_edge("infeasible", END)
    return graph.compile()


def _owner(reason: Reason) -> str:
    """The specialist whose domain a blocking reason belongs to."""
    return "budget" if reason.code.startswith("budget") else "logistics"


def _describe(reason: Reason, scenario: Scenario) -> str:
    place = catalog().rules["destinations"][reason.destination]["name"]
    who = ", ".join(t.name for t in scenario.travelers if t.id in reason.traveler_ids)
    minimum, limit = reason.minimum or 0, reason.limit or 0
    texts = {
        "abroad_only": f"{place}: היעד בארץ, וההנהלה דרשה טיול בחו\"ל בלבד",
        "passport": f"{place}: הדרכון של {who} לא עומד בכללי הכניסה",
        "transport": f"{place}: אין כרטיסי הלוך וחזור בתאריכי הטיול",
        "accessibility": f"{place}: אין מלון שנגיש ל{who}",
        "budget_group": (
            f"{place}: התוכנית החוקית הזולה ביותר עולה {minimum:,.0f} ₪, "
            f"מעל תקציב הקבוצה ({limit:,.0f} ₪)"
        ),
        "budget_personal": (
            f"{place}: העלות המינימלית של {who} היא {minimum:,.0f} ₪, "
            f"מעל התקרה האישית ({limit:,.0f} ₪)"
        ),
    }
    return texts.get(reason.code, f"{place}: {reason.code}")


def run_scenario(scenario_id: str, llm=None) -> dict:
    """Runs the team on one scenario. Returns the final state: `result` and `trace`."""
    graph = build_graph(llm or get_llm())
    return graph.invoke({"scenario": load_scenario_model(scenario_id)})
