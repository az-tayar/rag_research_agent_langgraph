# Import
import re
import os
import requests
import yaml
from getpass import getpass
from dotenv import load_dotenv, find_dotenv

import rag_engine   # This is the .py module which contain all rag pipeline implementation
from langchain_core.tools import tool
from serpapi import GoogleSearch

# loading config.yaml file
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
serpapi_num_results = config['serpapi_num_results']
top_k = config['top_k']

# Load environment variables from a .env file
load_dotenv(find_dotenv(), override=True)
serp_api_key = os.getenv('SERPAPI_KEY') or getpass('Enter your SerpAPI Key: ')

# 1- Implementing the ArXiv Fetch Tool, Compile a regular expression pattern to find the abstract in the HTML response
abstract_pattern = re.compile(
    r'<blockquote class="abstract mathjax">\s*<span class="descriptor">Abstract:</span>\s*(.*?)\s*</blockquote>', 
    re.DOTALL)

@tool('fetch_arxiv')
def fetch_arxiv(arxiv_id: str) -> str:
    """
    Fetches the abstract of a paper from ArXiv given its ArXiv ID.

    Args:
        arxiv_id (str): The ArXiv ID of the paper.

    Returns:
        str: The abstract of the paper.
    """

    res = requests.get(f'https://arxiv.org/abs/{arxiv_id}')

    re_match = abstract_pattern.search(res.text)

    return re_match.group(1) if re_match else "Abstract not found."


# 2- Implementing Web Search Tool with Google SerpAPI
@tool('web_search')
def web_search(query: str) -> str:
    """Find general knowledge info using a Google search.
    
    Args:
        query (str): The search query.

    Returns:
        str: Formatted search results.
    """

    # Performing a search query using SerpAPI
    search_query = GoogleSearch({
        'engine': 'google',
        'api_key': serp_api_key,
        'q': query,
        'num': serpapi_num_results
    })

    # Extracting the main search results from the API response
    results = search_query.get_dict().get('organic_results', [])

    # Format the search results for better readability
    formatted_results = f'\n{"-"*100}\n'.join(
        ['\n'.join([x['title'], x['snippet'], x['link']]) for x in results])
    
    return formatted_results if results else "No results found."


# 3- Creating RAG Tools
def format_rag_contexts(matches: list) -> str:
    '''
    Formats the retrieved context matches into a readable string format.
    
    Args:
        matches (list): A list of matched documents with metadata.

    Returns:
        str: A formatted string of document titles, chunks, and ArXiv IDs.
    '''

    formatted_results = []

    # Loop through each match and extract its metadata.
    for x in matches:
        text = (
            f"Title: {x['metadata']['title']}\n"
            f"Chunk: {x['metadata']['chunk']}\n"
            f"ArXiv ID: {x['metadata']['arxiv_id']}\n"
        )

        # Append each formatted string to the results list.
        formatted_results.append(text)

    # Join all individual formatted strings into one large string.
    return '\n---\n'.join(formatted_results)

# Function for doing RAG search with Filter
@tool('rag_search_filter')
def rag_search_filter(query: str, arxiv_id: str) -> str:
    '''
    Finds info from the ArXiv database using a natural language query and a specific ArXiv ID.
    
    Args:
        query (str): The search query in natural language.
        arxiv_id (str): The ArXiv ID of the specific paper to filter by.
        
    Returns:
        str: A formatted string of relevant document contexts.
    '''

    # Encode the query into a vector representation
    xq = rag_engine.encoder([query])

    # Perform a search on the Pinecone index, filtering by ArXiv ID.
    xc = rag_engine.index.query(vector=xq, top_k=6, include_metadata=True, filter={'arxiv_id': arxiv_id})

    # Format and return the search results
    return format_rag_contexts(xc['matches'])


# Function for doing RAG search without Filter
@tool('rag_search')
def rag_search(query: str) -> str:
    '''
    Finds info from the ArXiv database using a natural language query.
    
    Args:
        query (str): The search query in natural language.
        
    Returns:
        str: A formatted string of relevant document contexts.
    '''

    # Encode the query into a vector representation
    xq = rag_engine.encoder([query])

    # Perform a search on the Pinecone index, without filtering by ArXiv ID.
    xc = rag_engine.index.query(vector=xq, top_k=top_k, include_metadata=True)

    # Format and return the search results
    return format_rag_contexts(xc['matches'])

# 4- Implementing the Final Answer Generation Tool
@tool('final_answer')
def final_answer(introduction: str, research_steps: str or list, main_body: str, conclusion: str, sources: str or list) -> str:
    '''
    Return a natural language response in the form of a research report.

    Args:
        introduction (str): A short paragraph introducing the user's question and the topic.
        research_steps (str or list): bullet points or text explaining the steps taken for research.
        main_body (str): the bulk of the answer, 3-4 paragpraphs long, providing high quality information.
        conclusion (str): A short paragraph summarizing the findings.
        sources (str or list): A list or text providing the sources refererenced during the research.

    Returns:
        str: A formatted research report string
    '''

    # Format research steps if given as a list
    if isinstance(research_steps, list):
        research_steps = '\n'.join([f'- {r}' for r in research_steps])

    # Format resources if given as s list
    if isinstance(sources, list):
        sources = '\n'.join([f'- {s}' for s in sources])

    # Construct and return the final research report
    return f'{introduction}\n\nResearch Steps:\n{research_steps}\n\nMain Body:\n{main_body}\n\nConclusion:\n{conclusion}\n\nSources:\n{sources}'