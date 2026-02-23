"""
================================================================================
EXERCISE 2: Multi-Turn Conversations 💬
================================================================================

GOAL:
    Make your agent remember previous messages using Sessions.
    Without a session, every agent.run() is stateless — the agent forgets
    everything. With a session, the agent maintains conversation context.

WHAT YOU'LL LEARN:
    - How to create and use AgentSession for conversation memory
    - The difference between stateless and stateful calls
    - How to build a simple interactive chat loop
    - How to serialize/restore sessions

PREREQUISITES:
    - Completed Exercise 1
    - pip install agent-framework --pre
    - OPENAI_API_KEY set in environment

DOCUMENTATION:
    https://learn.microsoft.com/agent-framework/agents/conversations/session

================================================================================
"""
import asyncio
import os

from agent_framework.azure import AzureOpenAIResponsesClient
from azure.identity import AzureCliCredential

from dotenv import load_dotenv
load_dotenv(override=True)

async def main()->None:
    client = AzureOpenAIResponsesClient(
    endpoint= os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key= os.getenv("AZURE_OPENAI_API_KEY"),
    deployment_name= os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME")

    )
    agent = client.as_agent(
        name="ConversationAgent",
        instructions="You are a friendly assistant. Keep your answers brief.",
       ## default_options={"temperature": 0.7, "max_tokens": 500}, 
    )
    session = agent.create_session() # Create a Session for the AI Agent to keep in memory past event 
    result = await agent.run("Ronaldo is the best player in the world", session=session)
    print(f"Agent: {result} \n")

    result= await agent.run("who is the GOAT in football",session=session)
    print(f"Agent: {result}")

if __name__ == "__main__":
    asyncio.run(main())