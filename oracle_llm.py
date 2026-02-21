import langgraph_tools   # this is the script which build all LangGraph tools
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import ToolCall

from getpass import getpass
from dotenv import load_dotenv, find_dotenv
import os
import yaml

# loading config.yaml file
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
system_prompt = config['system_prompt']
llm_model_name = config['llm_model_name']
temperature = config['temperature']

# Load environment variables from a .env file
load_dotenv(find_dotenv(), override=True)
openai_api = os.getenv('OPENAI_API_KEY') or getpass('Enter your OpenAI API Key: ')

# Create a prompt template for the conversation flow
prompt = ChatPromptTemplate.from_messages([
    ('system', system_prompt),

    # insert the chat history to maintain context
    MessagesPlaceholder(variable_name='chat_history'),

    # insert useer's input
    ('user', '{input}'),

    # include the assistant's scratchpad to track tool usage and intermediate steps
    ('assistant', 'scratchpad: {scratchpad}')
])

# Initialize the OpenAI language model with specific settings
llm = ChatOpenAI(model=llm_model_name, openai_api_key=openai_api, temperature=temperature)

# Define a list of tools available to the Oracle
tools = [
    langgraph_tools.rag_search_filter,
    langgraph_tools.rag_search,
    langgraph_tools.fetch_arxiv,
    langgraph_tools.web_search,
    langgraph_tools.final_answer
]

# Function to create the scratchpad from the intermediate tool calls
def create_scratchpad(intermediate_steps: list[ToolCall]) -> str:
    research_steps = []

    # Loop over each step and process tool calls with actual outputs
    for action in intermediate_steps:
        if action.log != "TBD":
            research_steps.append(
                f'Tool: {action.tool}, input: {action.tool_input}\n'
                f'Output: {action.log}'
            )

    # Join the research steps into a readable log
    return '\n---\n'.join(research_steps)


# Define the Oracle's Decision Making pipeline
oracle = (
    {
        'input': lambda x: x['input'],
        'chat_history': lambda x: x['chat_history'],
        'scratchpad': lambda x: create_scratchpad(intermediate_steps=x['intermediate_steps'])
    }
    | prompt
    | llm.bind_tools(tools, tool_choice='any')
)