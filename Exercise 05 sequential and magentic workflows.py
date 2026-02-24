"""
================================================================================
EXERCISE 5: Sequential & Magentic Workflows 🔄🧲
================================================================================

GOAL:
    Move beyond single agents to MULTI-AGENT WORKFLOWS.
    Part A: Sequential workflow (Agent A → Agent B → Agent C)
    Part B: Magentic orchestration (a manager dynamically coordinates agents)

WHAT YOU'LL LEARN:
    - How to chain agents in a sequential pipeline
    - How WorkflowBuilder connects agents with edges
    - How MagenticBuilder creates a manager-coordinated team
    - How to stream workflow events and see agent collaboration
    - How to enable human-in-the-loop plan review

PREREQUISITES:
    pip install agent-framework --pre --upgrade
    Your .env with Azure OpenAI credentials

DOCUMENTATION:
    https://learn.microsoft.com/agent-framework/workflows/
    https://learn.microsoft.com/agent-framework/workflows/orchestrations/magentic

COMMAND TO CHECK LATEST PACKAGE VERSION 
pip show agent-framework-core --> Documentation Microsoft is not adapt to latest version

================================================================================
"""
"""
====================================
        GENERAL Knowledge
====================================

SequentialBuilder — High-Level Shortcut

workflow = SequentialBuilder(
    participants=[researcher, writer, reviewer]
).build()

This is a convenience wrapper. You give it a list of agents and it automatically wires them in order: researcher → writer → reviewer. 
No edges to define manually. 
You then convert it to an agent with workflow.as_agent() to get the familiar agent.run() interface with sessions and streaming.

Use when: 
    Your agents run strictly one after another, in order, with no conditions or branching.

WorkflowBuilder — Low-Level, Full Control

nworkflow = (
    WorkflowBuilder(start_executor=researcher)
    .add_edge(researcher, writer)
    .add_edge(writer, editor)
    .build()
)
This is the graph builder. You manually define every connection (edge) between executors. 
It gives you access to everything: conditional edges, fan-out, fan-in, switch-case, loops, etc.
Use when: 
    You need any kind of branching, conditions, parallel execution, or complex routing.

# SequentialBuilder vs WorkflowBuilder — Side-by-Side Comparison


| Feature              | `SequentialBuilder`          | `WorkflowBuilder`                                  |
|----------------------|------------------------------|-----------------------------------------------------|
| Edges                | Auto-generated (A→B→C)       | You define each one manually                        |
| Branching/conditions | No                           | Yes (`condition=`, switch-case, fan-out)             |
| Parallel execution   | No                           | Yes (`add_fan_out_edges`)                            |
| Loops                | No                           | Yes (add edge from C back to A)                      |
| `as_agent()` support | Yes                          | Yes                                                  |
| Lines of code        | Fewer                        | More                                                 |

> **Rule of thumb:** Start with `SequentialBuilder` for simplicity.  
> Switch to `WorkflowBuilder` the moment you need conditions, branching, or parallel paths.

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
    WorkflowBuilder   
)
from agent_framework.orchestrations import SequentialBuilder,HandoffBuilder
from agent_framework.azure import AzureOpenAIResponsesClient


load_dotenv(override=True)

"""
Agent → executes reasoning and tool calls
AgentResponseUpdate → represents incremental agent outputs
Message → stores structured conversation data
WorkflowEvent → tracks internal execution steps
"""

# =============================================================================
# PART 1: Sequential Workflow (Writer → Reviewer)
# =============================================================================

async def part1_sequential_workflow(): ## allow to run a multiple separate worflow

    """
    A simple content pipeline:
      Writer agent → creates a draft
      Reviewer agent → provides feedback and improves it

    This uses WorkflowBuilder to connect agents with edges.
    """
    client = AzureOpenAIResponsesClient(
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        deployment_name=os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
    )

    researcher  = client.as_agent(
        name="Researcher",
        instructions=
            """
            You are a research specialist. Given a topic, provide 3-5 key facts 
            and data points. Be concise — bullet points are fine.
            """,
    )

    writer = client.as_agent(
        name="writer",
        instructions=
            """
            You are a content writer. Take the research provided and write a short, 
            engaging paragraph (3-5 sentences). Make it accessible to a general audience
            """,

    )
    reviewer = Agent(
        client=client,
        name="Reviewer",
        instructions=(
            "You are an editor. Review the text for clarity, grammar, and tone. "
            "Output the final polished version. If it's already good, say so and "
            "output it unchanged."
        ),
    )
    # Type of workflow to be build and agents participation in order by the list ASC
    workflow = SequentialBuilder( # define the workflow type 
        participants=[researcher, writer, reviewer], # agent list available and use in the workflow
    ).build() # build function to create the workflow

    # Convert workflow to an agent so we can use agent.run()
    workflow_agent = workflow.as_agent(name="ContentPipeline")
    # session =  await workflow_agent.create_session() --> conflict library
    session =   workflow_agent.create_session() 

    """
    session = await workflow_agent.create_sessions() 

    Creates a persistent session for the agent.
    Technical explanation
        Allocates memory for:
            Conversation history
            Messages
            Tool outputs
            Intermediate reasoning
        Ensures all agents in the workflow:
            Share the same context
            Can build on each other’s output

    await in Python means “pause here until this task is done, but let other work happen in the meantime.
        You can only use await inside an async function.
        It’s used with coroutines or awaitable objects (like async I/O calls).
        It does not block the whole program — only the current async function pauses, allowing other async tasks to run.
    
    """


    print("📝 Content Pipeline: Researcher → Writer → Reviewer")
    print("=" * 60)

    topic = "The impact of artificial intelligence on healthcare" # Defines the user input topic./ Acts as the initial query
    messages = [Message(role="user", contents=[topic])] # Wraps the user topic into a structured message

    """
    Message(...):
        Creates a conversation unit compatible with LLMs
    role="user":
        Identifies who produced the message
    contents=[topic]:
        Stored as a list to support:
            Text
            Tool calls
            Attachments
            Multi-part inputs
    
    """

    # Track which agent (author) is currently producing output
    # Used to detect when the speaking agent changes
    # Stream to see which agent is working
    current_author = None

    # Run the workflow agent in streaming mode
    # - messages: initial conversation input
    # - session: shared memory across agents
    # - stream=True: receive incremental updates in real time
    async for update in workflow_agent.run(messages, session=session, stream=True ): 
        
        # Check if the update is associated with an agent (author)
        # and whether this author is different from the previous one
        if update.author_name and update.author_name != current_author:
            # If this is not the first author,
            # print a separator before switching to the new one
            if current_author:
                print("\n" + "-" * 40)
                # Print the name of the new agent producing output
            print(f"\n[{update.author_name}]:")  
                # Update the current author tracker
            current_author = update.author_name
           # If the update contains text output, print it immediately
            if update.text:
                print(update.text, end="", flush=True)

# =============================================================================
# PART 2: Handoff Workflow — Customer Support Routing
# =============================================================================


async def part2_handoff_support():
    """
    A customer support system where a triage agent routes to specialists.

    Flow: User → Triage → [Billing | Technical | General] → User → ...

    The coordinator agent automatically gets "handoff_to_<agent>" tools.
    It decides which specialist to route to based on the user's question.
    """

    client = AzureOpenAIResponsesClient(
    endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name=os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
)
    triage = client.as_agent(
        name ="triage",
        instructions=  ("""
        You are a customer support triage agent. Assess the user's issue and route 
            to the appropriate specialist:\n
            - 'billing' for payment, invoices, refund issues\n
            - 'technical' for bugs, errors, technical problems\n
            - If you can answer a general question yourself, do so directly.\n
            Use the handoff tools when delegation is needed.
        """
        )

    )
    billing = client.as_agent(
    name="billing",
    instructions=(
        "You are a billing specialist. Help with payment issues, invoices, "
        "refunds, and subscription management. Be empathetic and solution-oriented. "
        "Keep responses to 2-3 sentences."
    ),
)

    technical = client.as_agent(
        name="technical",
        instructions=(
            "You are a technical support engineer. Help diagnose and resolve "
            "technical issues, bugs, and errors. Ask clarifying questions if needed. "
            "Keep responses to 2-3 sentences."
        ),
    )
    # Build handoff workflow — triage is the coordinator
    workflow= (
        HandoffBuilder(participants=[triage,billing,technical],) # — coordinator routes to specialists
        .with_start_agent(triage) #  — who receives input first
        .add_handoff(triage, [billing, technical])
        
        # with_termination_condition = allow to set condition to end the flow/ AI AGENT 
        .with_termination_condition(
            # Count how many messages in the conversation come from the user
            # - Iterate over each message 'm' in 'conv'
            # - Keep only messages where m.role == "user"
            # - Yield 1 for each matching message
            lambda conv: sum(1 for m in conv if m.role == "user") >= 4 # This lambda function checks whether a conversation contains at least 4 messages sent by a user.
              ) 
            .build()
                )

    # Dictionary that stores pending human responses.
    # Key   = request_id (string)
    # Value = list of Message objects that will answer that request
    pending_requests: dict[str, list[Message]] = {}
    # Will hold the final output event when the workflow completes
    output_event = None

    # Continue looping until we receive the final output event
    while not output_event:
        if pending_requests:
            stream = workflow.run(responses=pending_requests, stream=True)
            # Clear pending requests after sending them / to avoid resending the same responses.
            pending_requests = {}
        else:
            stream = workflow.run("I was double charged on my last bill", stream=True)

        async for event in stream:
    
            # If the event is an output update (streaming partial response)
            # and its data is an AgentResponseUpdate instance
            if event.type == "output" and isinstance(event.data, AgentResponseUpdate):
                print(event.data, end="", flush=True)
            elif event.type == "request_info":
                pending_requests[event.request_id] = []  # placeholder
            elif event.type == "output":
                # Store the final output event. This will break the while loop.
                output_event = event

        # If workflow requested input and has not completed yet

        if pending_requests and not output_event:
            user_input = input("\nYou: ")
            # Build the proper response format expected by the workflow.
            # For each request_id:
            #   - Create a Message object
            #   - Set role to "user"
            #   - Put the user input inside contents list
            pending_requests = {
                rid: [Message(role="user", contents=[user_input])] 
                for rid in pending_requests
            }       
       
    """
    add_edge =
    Add a directed edge between two executors.
    The output types of the source and the input types of the target must be compatible. 
    Messages sent by the source executor will be routed to the target executor.
    A simple wire between two agents/executors. Output of A becomes input of B.  schema : A-->B
    You can also add a condition — the edge only activates if the condition is true:
        builder.add_edge(detector, spam_handler, condition=lambda msg: msg.is_spam == True)
        builder.add_edge(detector, reply_handler, condition=lambda msg: msg.is_spam == False)

    ## `add_fan_out_edges` / `add_multi_selection_edge_group` — One to Many (1 → N) 
    One executor sends its output to **multiple** executors in parallel. A **selection function** decides *which* targets activate — it can be all of them, some of them, or just one.
                ┌──→ Handler A
                │
        Source ─┼──→ Handler B    (selection function picks which ones)
                │
                └──→ Handler C

    ## `add_fan_in_edge` — Many to One (N → 1)

    Multiple executors all feed into a **single** aggregator. The aggregator waits for all sources to finish.
    ```
    Worker 1 ──┐
                │
    Worker 2 ──┼──→ Aggregator
                │
    Worker 3 ──┘
    
    """



   
if __name__ == "__main__":
    asyncio.run(part1_sequential_workflow())
    #asyncio.run(part2_handoff_support())


"""
================================================================================
KEY CONCEPTS:
================================================================================

✅ SequentialBuilder       — agents in a pipeline, output flows forward
✅ HandoffBuilder           — coordinator routes to specialists
✅ .set_coordinator()       — who receives input first
✅ .add_handoff()           — define specialist-to-specialist routes
✅ workflow.run_stream()    — get events as the workflow runs
✅ WorkflowEvent            — observe outputs, requests, status changes
✅ workflow.as_agent()      — wrap a workflow as a reusable agent
✅ request_info events      — pause for human input

"""