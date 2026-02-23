"""
================================================================================
EXERCISE 4: Human-in-the-Loop (Tool Approval) 🧑‍⚖️
================================================================================

GOAL:
    Build an agent where certain tools REQUIRE human approval before executing.
    This is critical for production: you don't want an agent transferring money
    or deleting files without a human saying "yes".

WHAT YOU'LL LEARN:
    - How to mark tools with approval_mode="always_require"
    - How to detect approval requests in agent responses
    - How to approve or reject tool calls interactively
    - How to handle approval loops with streaming

PREREQUISITES:
    pip install agent-framework --pre --upgrade
    Your .env file with AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
    and AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME

NOTE:
    Tool approval requires the Responses API client
    (AzureOpenAIResponsesClient or OpenAIResponsesClient).
    It does NOT work with ChatCompletion clients.

DOCUMENTATION:
    https://learn.microsoft.com/agent-framework/agents/tools/tool-approval

================================================================================
"""
import asyncio
import os

from agent_framework.azure import AzureOpenAIResponsesClient
from agent_framework import Agent, AgentResponse, Message, tool

from dotenv import load_dotenv
from typing import Annotated,Any #Annotated can be used to add extra information about the type hint
from agent_framework import tool
from pydantic import Field


load_dotenv(override=True)

@tool
def get_account_id(account_id: Annotated[str, "The account ID to check"])->str:
     """Check the current balance of a bank account."""
     fake_balances = {
        "ACC-001": "€5,230.00",
        "ACC-002": "€12,800.50",
        "ACC-003": "€890.25",
    }
     return fake_balances.get(account_id, f"Account {account_id} not found.")

@tool(approval_mode="always_require") # --> Human in a loop with the function tools and paramters approval_mode ="always_require"
def transfer_account(
from_account: Annotated[str,'Account origin transfer amount'],
to_account: Annotated[str,'Account to transfer amount'],
amount : Annotated[float, 'Amount of money to be transfered']
) ->str:
      """Transfer money between two bank accounts."""
      return f"✅ Transferred €{amount:.2f} from {from_account} to {to_account}."


# Another sensitive tool
@tool(approval_mode="always_require")
def close_account(
    account_id: Annotated[str, "The account ID to close"],
) -> str:
    """Permanently close a bank account."""
    return f"🔒 Account {account_id} has been closed permanently."


async def handle_approvals(query: str, agent) -> AgentResponse:
    """
    Run the agent. If it needs human approval for any tool call,
    ask the human, send the decision back, and repeat until done.
    """
    # Run the agent for the first time using the original query
    result = await agent.run(query)
    
    while result.user_input_requests:
        # Rebuild the conversation context from scratch each iteration
        # This ensures the agent has the full history
        new_inputs: list[Any] = [query]

        for request in result.user_input_requests:
            # Show the human what the agent wants to do
            print(f"\n{'='*50}")
            print(f"⚠️  APPROVAL REQUIRED")
            print(f"   Tool:      {request.function_call.name}")
            print(f"   Arguments: {request.function_call.arguments}")
            print(f"{'='*50}")

            # Add the agent's tool request to the conversation context
            # This represents the assistant asking permission
            new_inputs.append(Message("assistant", [request]))

            # Ask the human
            user_choice = input("   Approve? (y/n): ").strip().lower()
            approved = user_choice == "y"

            # Add the human's approval or rejection to the conversation
            # This becomes a structured response the agent can understand
            new_inputs.append(
                Message("user", [request.to_function_approval_response(approved)])
            )

            if approved:
                print("   ✅ Approved!")
            else:
                print("   ❌ Rejected!")

        # Run the agent again with all the context (original query + approvals)
        result = await agent.run(new_inputs)

    return result


async def main() -> None:
    client = AzureOpenAIResponsesClient(
        endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        deployment_name=os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
    )

    agent = client.as_agent(
        name="Banker",
        instructions="""
            You are a banking system assistant.
            You can check account balances and transfer money between accounts.
            Use the tools provided — do not just ask the user questions.
            When asked to transfer, call the transfer_account tool directly.
        """,
        tools=[get_account_id, transfer_account, close_account],
    )

    query = "Transfer 1000€ from ACC-001 to ACC-003 and tell me both account balances."
    print(f"\nUser: {query}\n")

    # ← This is what was missing: the approval loop!
    result = await handle_approvals(query, agent)

    print(f"\n🏦 Agent: {result}")


if __name__ == "__main__":
    print("=" * 60)
    print("EXERCISE 4: Human-in-the-Loop (Tool Approval)")
    print("=" * 60)
    
    asyncio.run(main())


    