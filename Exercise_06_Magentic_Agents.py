"""
================================================================================
                                CONFIGURATION
================================================================================
"""

import asyncio
import json
import os
from typing import Any, cast

from dotenv import load_dotenv
from agent_framework import (
    Agent,
    AgentResponseUpdate,
    Message,
    WorkflowEvent,
    WorkflowBuilder,
    WorkflowViz
)
from agent_framework.orchestrations import SequentialBuilder,HandoffBuilder,MagenticBuilder
from agent_framework.azure import AzureOpenAIResponsesClient

load_dotenv(override=True)


def create_client() -> AzureOpenAIResponsesClient:
    return AzureOpenAIResponsesClient(
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        deployment_name=os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
    )


async def part1_basic_magentic():
    """
    GOAL: Create a team of 3 specialist agents + 1 manager.
          The manager dynamically coordinates them to plan a trip.

    KEY CONCEPT: Unlike SequentialBuilder where you define the order,
    MagenticBuilder lets the MANAGER decide who speaks when.

    FLOW:
        1. You give the task to the workflow
        2. Manager creates a plan (internally)
        3. Manager calls agents in whatever order makes sense
        4. Manager synthesizes a final answer

    NOTE: The 'description' field on each agent is CRITICAL for Magentic.
          The manager reads descriptions to decide which agent to call.
          Without good descriptions, the manager can't route effectively.
    """
    client = create_client()

    # ── SPECIALIST AGENTS ──────────────────────────────────────
    # Each agent has a clear ROLE + DESCRIPTION.
    # The manager uses the description to decide routing.

    destination_expert = client.as_agent(
        name="DestinationExpert",
        # description → tells the MANAGER what this agent is good at
        description="Specialist in travel destinations, culture, climate, and local attractions",
        # instructions → tells the AGENT how to behave when called
        instructions=(
            "You are a travel destination expert. When asked about a destination, provide:\n"
            "- Best time to visit and expected weather\n"
            "- Top 3-5 must-see attractions or experiences\n"
            "- Local culture tips and etiquette\n"
            "- Any safety considerations\n"
            "Be specific and practical. Keep responses concise (max 200 words)."
        ),
    )

    budget_analyst = client.as_agent(
        name="BudgetAnalyst",
        description="Specialist in travel costs, budgeting, and finding deals",
        instructions=(
            "You are a travel budget analyst. When asked about costs, provide:\n"
            "- Estimated daily budget breakdown (accommodation, food, transport, activities)\n"
            "- Budget vs mid-range vs luxury price ranges in EUR\n"
            "- Money-saving tips specific to the destination\n"
            "- Currency and payment advice\n"
            "Give realistic 2026 price estimates. Keep responses concise (max 200 words)."
        ),
    )

    itinerary_planner = client.as_agent(
        name="ItineraryPlanner",
        description="Specialist in creating day-by-day travel itineraries and logistics",
        instructions=(
            "You are a travel itinerary planner. When asked to plan, provide:\n"
            "- A day-by-day schedule with morning/afternoon/evening activities\n"
            "- Transportation between locations\n"
            "- Restaurant recommendations for each area\n"
            "- Practical timing (how long each activity takes)\n"
            "Make itineraries realistic — don't cram too much into one day. "
            "Keep responses concise (max 300 words)."
        ),
    )

    # ── MANAGER AGENT ──────────────────────────────────────────
    # The manager coordinates the team. It does NOT do the research itself.
    # It decides: "Who should I call next? Is the task done?"

    manager = client.as_agent(
        name="TravelManager",
        description="Coordinates the travel planning team to deliver complete trip plans",
        instructions=(
            "You are a travel agency manager coordinating a team of specialists. "
            "Your job is to:\n"
            "1. Break down the client's request into subtasks\n"
            "2. Delegate to the right specialist for each subtask\n"
            "3. Ensure all aspects are covered (destination info, budget, itinerary)\n"
            "4. Synthesize everything into a final cohesive travel plan\n"
            "Be efficient — don't call an agent if you already have enough info."
        ),
    )

    # ── BUILD THE MAGENTIC WORKFLOW ────────────────────────────
    """
    MagenticBuilder parameters explained:
    ┌──────────────────────┬────────────────────────────────────────────┐
    │ Parameter            │ What it does                               │
    ├──────────────────────┼────────────────────────────────────────────┤
    │ participants         │ List of specialist agents to coordinate    │
    │ manager_agent        │ The agent that plans and delegates         │
    │ max_round_count      │ Safety limit: max total agent calls        │
    │ max_stall_count      │ If no progress N times → replan            │
    │ max_reset_count      │ How many full replans are allowed          │
    └──────────────────────┴────────────────────────────────────────────┘
    """

    workflow = MagenticBuilder(
        participants=[destination_expert, budget_analyst, itinerary_planner],
        manager_agent=manager,
        max_round_count=10,
        max_stall_count=3,  # how many times the manager is allowed to make no progress before it gives up on its current plan and tries a new approach.
        max_reset_count=2,
    ).build()

    task = """
            Plan a 5-day trip to Lisbon, Portugal for a couple in their 30s.
            Budget: around €2000 total. They love food, history, and want one
            day trip outside Lisbon. Traveling from Brussels in September 2026.
            """

    # FIX 1: variable name typo: worflow_agent -> workflow_agent
    workflow_agent = workflow.as_agent(name="TravelAgency")

    # Depending on your SDK, create_session() might be sync or async.
    # If your SDK requires await, change to: session = await workflow_agent.create_session()
    session = workflow_agent.create_session()

    messages = [Message(role="user", contents=task)]
    current_author = None

    viz = WorkflowViz(workflow)
    print(viz.export(format="pdf"))

    """
    # Pattern A (`as_agent`) vs Pattern B (raw workflow)

| Feature                       | Pattern A (`as_agent`)                     | Pattern B (raw workflow)                        |
|-------------------------------|--------------------------------------------|-------------------------------------------------|
| Setup                         | `workflow.as_agent()` + `create_session()` | Use workflow directly                           |
| Event types                   | Just `AgentResponseUpdate`                 | Mixed: output, status, request_info...          |
| Agent name                    | `update.author_name`                       | `event.executor_id`                             |
| Text                          | `update.text`                              | `event.data`                                    |
| Type checking                 | Not needed                                 | Required (`isinstance`)                         |
| Access to orchestrator events | No                                         | Yes                                             |
| Plan review support           | No                                         | Yes                                             |
| Simplicity                    | **Easier** ✅                               | More verbose                                    |

> **Rule of thumb:** Use Pattern A for simple cases, Pattern B when you need full visibility (status, orchestrator events, plan review).
    """

    # Pattern A :
    # async for update in workflow_agent.run(messages=messages, session=session, stream=True):
    #     if update.author_name and update.author_name != current_author:
    #         if current_author:
    #             print("\n" + "-" * 40)
    #         print(f"\n🤖 [{update.author_name}]:")
    #         current_author = update.author_name
    #
    #     if update.text:
    #         print(update.text, end="", flush=True)
    # print("\n" + "=" * 60)
    # print("✅ Travel plan complete!")

    # Pattern B:
    async def run_magentic_full_visibility(workflow, task: str):
        """
        Pattern B: Full visibility into Magentic orchestration.
        Shows: agent text, status, orchestrator events, and plan review.
        """

        pending_request = None          # holds plan review request
        pending_responses = None        # holds human's response
        output_event = None             # holds final result
        last_message_id = None          # tracks which agent is speaking

        while not output_event:

            # ── 1. START OR RESUME ─────────────────────────────────
            if pending_responses is not None:
                stream = workflow.run(responses=pending_responses, stream=True)
                pending_responses = None
            else:
                stream = workflow.run(task, stream=True)

            # ── 2. CONSUME THE FULL STREAM ─────────────────────────
            async for event in stream:

                # ── AGENT TEXT (streaming chunks) ──────────────────
                if event.type == "output" and isinstance(event.data, AgentResponseUpdate):
                    # What it means (in simple terms) Question being asked: “Is event.data an object of type AgentResponseUpdate (or a subclass of it)?”
                    # Answer returned: True or False.

                    message_id = event.data.message_id
                    if message_id != last_message_id:
                        if last_message_id is not None:
                            print("\n")
                        print(f"🤖 [{event.executor_id}]: ", end="", flush=True)
                        last_message_id = message_id
                    if event.data.text:
                        print(event.data.text, end="", flush=True)

                # ── ORCHESTRATOR EVENTS (manager decisions) ────────
                elif event.type == "magentic_orchestrator":
                    print(f"\n\n📊 [ORCHESTRATOR] {event.data.event_type.name}")

                # ── STATUS EVENTS (workflow lifecycle) ─────────────
                elif event.type == "status":
                    print(f"\n⚙️  [STATUS] {event}")

                # ── PLAN REVIEW REQUEST ────────────────────────────
                elif event.type == "request_info":
                    pending_request = event

                # ── FINAL OUTPUT ───────────────────────────────────
                elif event.type == "output":
                    output_event = event

            # ── 3. HANDLE PLAN REVIEW (stream is now closed) ───────
            if pending_request is not None and not output_event:
                plan_data = pending_request.data

                print("\n\n" + "=" * 60)
                print("📋 PLAN REVIEW")
                print("=" * 60)
                print(f"{plan_data.plan.text}\n")

                reply = input("Feedback (Enter to approve): ").strip()

                if reply == "":
                    print("✅ Approved!\n")
                    pending_responses = {pending_request.request_id: plan_data.approve()}
                else:
                    print("✏️  Revising...\n")
                    pending_responses = {pending_request.request_id: plan_data.revise(reply)}

                pending_request = None

        # ── 4. PRINT FINAL RESULT ──────────────────────────────────
        if output_event:
            output_messages = cast(list[Message], output_event.data)
            if output_messages:
                print(f"\n\n{'=' * 60}")
                print(f"📊 FINAL RESULT:\n{output_messages[-1].text}")

    # FIX 2: call the helper AFTER it is defined (not inside itself)
    await run_magentic_full_visibility(workflow, task)


if __name__ == "__main__":
    asyncio.run(part1_basic_magentic())