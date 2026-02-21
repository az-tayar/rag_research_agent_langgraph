import oracle_llm
from langchain_core.agents import AgentAction
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from IPython.display import Image, display
import operator
from pathlib import Path

# Building a Decision-Making Pipeline
def run_oracle(state: dict) -> dict:
    '''Runs the oracle and processes the output to extract tool information, and convert the output into AgentAction object.

    Args:
        state (dict): The current state containing the 'intermediate_steps'.

    Returns:
        dict: A new state with updated 'intermediate_steps' including the tool action.
    '''

    # print('run_oracle ...')
    # print(f'interemediate_steps: {state["intermediate_steps"]}')

    # Invoke the oracle with the current state
    output = oracle_llm.oracle.invoke(state)

    # Extracting the tool name and arguments
    tool_name = output.tool_calls[0]['name']
    tool_args = output.tool_calls[0]['args']

    # Create the AgentAction object, which records the tool used and the input provided
    action_out = AgentAction(
        tool=tool_name,
        tool_input=tool_args,
        log='TBD'   # determine later after the tool run
    )

    return {'intermediate_steps': [action_out]}

# router() function determines the next tool to use based on the current state
def router(state: dict) -> str:
    '''Determines the next tool to use based on the current state.
    
    Args:
        state (dict): The current state containing 'intermediate steps'.capitalize

    Returns:
        str: The name of the tool to use next.
    '''

    if isinstance(state['intermediate_steps'], list):
        return state['intermediate_steps'][-1].tool
    else:
        print('Router invalid format')
        return 'final_answer'
    
tool_str_to_func = {
    'rag_search_filter': oracle_llm.langgraph_tools.rag_search_filter,
    'rag_search': oracle_llm.langgraph_tools.rag_search,
    'fetch_arxiv': oracle_llm.langgraph_tools.fetch_arxiv,
    'web_search': oracle_llm.langgraph_tools.web_search,
    'final_answer': oracle_llm.langgraph_tools.final_answer
}

# the run_tool() function executes the appropriate tool based on the current state.
def run_tool(state: dict) -> dict:
    '''Execute the appropriate tool based on the current state.
    
    Args:
        state (dict): the current state containing the 'intermediate_steps'.
    
    Returns:
        dict: A new state with updated 'intermediate_steps' including the tool's result.
    '''

    last_action = state['intermediate_steps'][-1]

    tool_name = last_action.tool
    tool_args = last_action.tool_input

    # print(f'{tool_name}.invoke(input={tool_args})')

    output = tool_str_to_func[tool_name].invoke(input=tool_args)

    action_out = AgentAction(
        tool=tool_name,
        tool_input=tool_args,
        log=str(output)
    )

    return {'intermediate_steps': [action_out]}

# Defining the Graph for Decision-Making
class AgentState(TypedDict):
    '''Represent the state of an Agent'''

    input: str
    chat_history: List[BaseMessage]
    intermediate_steps: Annotated[List[AgentAction], operator.add]

# initializing the state graph
graph = StateGraph(AgentState)

graph.add_node('oracle', run_oracle)
graph.add_node('rag_search_filter', run_tool)
graph.add_node('rag_search', run_tool)
graph.add_node('fetch_arxiv', run_tool)
graph.add_node('web_search', run_tool)
graph.add_node('final_answer', run_tool)

# set the entry-point 
graph.set_entry_point('oracle')

# add conditional edges to determine the next step using the router function
graph.add_conditional_edges(
    source='oracle',
    path=router,
    path_map={
        "rag_search_filter": "rag_search_filter",
        "rag_search": "rag_search",
        "fetch_arxiv": "fetch_arxiv",
        "web_search": "web_search",
        "final_answer": "final_answer"
    })

# add edges from each tool back to 'oracle', except 'final_answer' which leads to END
for tool_obj in oracle_llm.tools:
    if tool_obj.name != 'final_answer':
        graph.add_edge(tool_obj.name, 'oracle')

graph.add_edge('final_answer', END)

# compile the graph to make it executable.
runnable = graph.compile()

# Saving the graph 
png_bytes = runnable.get_graph().draw_mermaid_png()

file_path = Path("graph.png")
file_path.write_bytes(png_bytes)
print(f"\nGraph saved to {file_path.resolve()}")

# Building a Formatted Final Report 
def build_report(output: dict) -> str:
    '''Build a formatted report based on the oracle's output.
    
    Args:
        output (dict): A dictionary containing the various sections of the report (graph's output).
        
    Returns:
        str: A formatted string containing the full research report.
    '''
    
    research_steps = output['research_steps']
    if isinstance(research_steps, list):
        research_steps = '\n'.join([f'- {r}' for r in research_steps])

    sources = output['sources']
    if isinstance(sources, list):
        sources = '\n'.join([f' - {s}' for s in sources])

    report = f'''
    # INTRODUCTION
    {'-' * 150}
    {output["introduction"]}
    
    # RESEARCH STEPS
    {'-' * 150}
    {research_steps}

    # REPORT
    {'-' * 150}
    {output["main_body"]}

    # CONCLUSION
    {'-' * 150}
    {output["conclusion"]}

    # SOURCES
    {'-' * 150}
    {sources}
    '''
    return report

if __name__== '__main__':
    # input = 'Tell me something interesting about dynamic backtracking AI and LLMs'
    # input = 'who won the super Bowl 2025'
    # input = 'What is the ArXiv paper with the ID 2407.21783 all about'

    # entering the user interaction loop
    while True:
        print('# Q or q for Exiting!\n')
        prompt = input('User: ')

        if prompt == 'q' or prompt == 'Q':
            print('Good Bye!')
            break
        else:
            try:
                # run the graph with input
                output = runnable.invoke({
                    'input': prompt,
                    'chat_history': [],
                    'intermediate_steps': []})
                
                answer = output["intermediate_steps"][-1].tool_input
                report = build_report(answer) 
                print(f'\n{report}')
            except Exception as e:
                print(f'There was an error: {e}')
            
        print(f'{"-" * 50}')
