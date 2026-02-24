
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

# =============================================================================
# PART 2: Three-Agent Pipeline (Researcher → Writer → Editor)
# =============================================================================

async def part2_three_agent_pipeline():
    """
    A longer pipeline with three agents:
      Researcher → gathers key points
      Writer → writes a draft from those points
      Editor → polishes the final version
    """
    from agent_framework import WorkflowBuilder


    client = AzureOpenAIResponsesClient(
      endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
      api_key=os.getenv("AZURE_OPENAI_API_KEY"),
      deployment_name=os.getenv("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
  )

    researcher = client.as_agent(
        name="Researcher",
        instructions=(
            "You are a researcher. Given a topic, list 3-4 key facts or points "
            "that should be included in an article. Be concise — bullet points only."
        ),
    )

    writer = client.as_agent(
        name="Writer",
        instructions=(
            "You receive research notes. Write a short article (2-3 paragraphs) "
            "incorporating all the key points. Make it engaging and informative."
        ),
    )

    editor = client.as_agent(
        name="Editor",
        instructions=(
            "You receive a draft article. Polish it: fix grammar, improve flow, "
            "add a compelling opening line, and ensure a strong conclusion. "
            "Return ONLY the final polished article."
        ),
    )

    workflow=(
                  WorkflowBuilder(start_executor=researcher)
                  .add_edge(researcher,writer)
                  .add_edge(writer, editor)
                  .build()
                  )
    
     # Convert workflow to an agent so we can use agent.run()
    workflow_agent = workflow.as_agent(name="ContentPipeline")
    # session =  await workflow_agent.create_session() --> conflict library
    session =   workflow_agent.create_session() 

    topic = "The impact of AI on healthcare in 2026"
    print(f"📝 Topic: {topic}\n")
    messages = [Message(role="user", contents=[topic])] # dictionary because can contents many messages , Message functions contains the role , and the content
    current_author = None
    async for update in workflow_agent.run(message=messages,session=session, stream=True):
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