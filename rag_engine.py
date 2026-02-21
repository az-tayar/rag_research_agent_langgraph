# Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from semantic_router.encoders import OpenAIEncoder
from pinecone import Pinecone, ServerlessSpec

from tqdm.auto import tqdm
import xml.etree.ElementTree as ET
from dotenv import load_dotenv, find_dotenv
import pandas as pd
import requests
from getpass import getpass
import json
import time
import yaml
import os

# loading config.yaml file
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)
max_results = config['max_results']
chunk_size = config['chunk_size']
chunk_overlap = config['chunk_overlap']
batch_size = config['batch_size']
encoder_model_name = config['encoder_model_name']
serverless_spec = config['serverless_spec']
index_name = config['index_name']
embedding_vector_dim = config['embedding_vector_dim']
similarity_func = config['similarity_func']

# Load environment variables from a .env file
load_dotenv(find_dotenv(), override=True)
pinecone_api_key = os.getenv('PINECONE_API_KEY') or getpass('Enter your Pinecone API Key: ')

# Namespace for ArXiv's atom-based XML format -> this represents the language of the tags
ARXIV_NAMESPACE = "{http://www.w3.org/2005/Atom}"

# Extracting Data from ArXiv into a Pandas DataFrame and Saving it as JSON 
def extract_from_arxiv(search_query='cat:cs.AI', max_results=max_results, json_file_path='data/arxiv_dataset.json'):
    '''
    Fetches papers from ArXiv API based on a search query, saves them as JSON, and returns a pandas DataFrame.

    Args:
        search_query (str): The search query for ArXiv API.
        max_results (int): Maximum number of results to fetch.
        json_file_path (str): Path to save the JSON file.

    Returns:
        pd.DataFrame: DataFrame containing the extracted paper data. 
    '''

    # Construct the URL for ArXiv API request
    url = f'http://export.arxiv.org/api/query?search_query={search_query}&max_results={max_results}'

    # Send a request to ArXiv API
    response = requests.get(url)
    
    # Parsing: XML text → XML tree object
    et_response = ET.fromstring(response.content)

    # Loop through each entry in the XML response -> entry = paper
    papers = []
    for entry in et_response.findall(f'{ARXIV_NAMESPACE}entry'):
        title = entry.find(f'{ARXIV_NAMESPACE}title').text.strip()
        summary = entry.find(f'{ARXIV_NAMESPACE}summary').text.strip()
        
        # Get the authors of the paper
        author_elements = entry.findall(f'{ARXIV_NAMESPACE}author')
        authors = [author.find(f'{ARXIV_NAMESPACE}name').text.strip() for author in author_elements]

        # Get the paper's URL 
        paper_url = entry.find(f'{ARXIV_NAMESPACE}id').text.strip()
        arxiv_id = paper_url.split('/')[-1]

        # check for the PDF link
        pdf_link = next((link.attrib['href'] for link in entry.findall(f'{ARXIV_NAMESPACE}link') if link.attrib.get('title') == 'pdf'), None)

        papers.append({
            'title': title,
            'summary': summary,
            'authors': authors,
            'arxiv_id': arxiv_id,
            'url': paper_url,
            'pdf_link': pdf_link
        })

    # Save the DataFrame as a JSON file
    with open(json_file_path, 'w', encoding='utf-8') as f:
        json.dump(papers, f, ensure_ascii=False, indent=4)
        print(f'\nData saved to: {json_file_path} ...\n')

    # convert the List of Dict into DataFrame
    df = pd.DataFrame(papers)

    return df

df = extract_from_arxiv()

# opening the saved JSON file
with open('data/arxiv_dataset.json', 'r') as f:
    data = json.load(f)

# Downloading the Research Papers
def download_pdfs(df, download_folder='files'):
    """
    Downloads PDFs of papers from their ArXiv links and saves them to a specified folder.
    The file names are stored in a new column 'pdf_file_name' in the DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing paper data with 'arxiv_id' and 'pdf_link' columns.
        download_folder (str): Folder to save the downloaded PDFs.

    Returns:
        pd.DataFrame: Updated DataFrame with a new column 'pdf_file_name', with None value for papers that failed to download.
    """

    if not os.path.exists(download_folder):
        os.makedirs(download_folder)

    # Looping through each paper/row to download the PDF
    pdf_file_names = []
    for index, row in df.iterrows():
        pdf_link = row['pdf_link']

        try:
            response = requests.get(pdf_link)
            response.raise_for_status()     # Raise an error for bad responses

            file_name = os.path.join(download_folder, pdf_link.split('/')[-1]) + '.pdf'
            pdf_file_names.append(file_name)

            # Save the downloaded PDF
            with open(file_name, 'wb') as f:
                f.write(response.content)

            print(f'PDF Downloaded and Saved Successfully: {file_name}')

        except requests.exceptions.RequestException as e:
            print(f'Failed to download the PDF: {e}')
            pdf_file_names.append(None)

    print('\n')
    df['pdf_file_name'] = pdf_file_names
    return df

df = download_pdfs(df)


# Loading and Splitting PDF Files into Chunks, Expanding the DataFrame
def load_and_chunk_pdf(pdf_file_name, chunk_size=chunk_size):
    """
    Loads a PDF file and splits its content into smaller chunks.

    Args:
        pdf_file_name (str): Path to the PDF file.
        chunk_size (int): Maximum size of each chunk in characters.

    Returns:
        List[str]: List of text chunks extracted from the PDF.
    """

    print(f'Loading and splitting into chunks: {pdf_file_name} ...')

    # Load the content of the PDF file
    loader = PyPDFLoader(pdf_file_name)
    data = loader.load()

    # Split the content into smaller chunks with slight overlap to preserve context
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(data)

    return chunks

def expand_df(df):
    """
    Expands each row in the DataFrame by splitting PDF documents into smaller text chunks.

    Args:
        df (pd.DataFrame): DataFrame containing 'pdf_file_name', 'arxiv_id', 'title', 'summary', 'authors' and 'url' columns.

    Returns:
        pd.DataFrame: Expanded DataFrame with each chunk as a separate row.
    """

    # Loop through each row in the DataFrame
    expanded_rows = []
    for idx, row in df.iterrows():
        try:
            chunks = load_and_chunk_pdf(row['pdf_file_name'])
        except Exception as e:
            print(f'Error loading PDF {row["pdf_file_name"]}: {e}')
            continue

        # Loop through each chunk and create a new row
        for i, chunk in enumerate(chunks):
            prechunk_id = i-1 if i > 0 else ""  # Preceding chunk ID
            postchunk_id = i+1 if i < len(chunks)-1 else "" # Following chunk ID

            expanded_rows.append({
                'id': f"{row['arxiv_id']}#{i}",     # Unique ID for each chunk
                'title': row['title'],
                'summary': row['summary'],
                'authors': row['authors'],
                'arxiv_id': row['arxiv_id'],
                'url': row['url'],
                'chunk': chunk.page_content,    # text content of the chunk
                'prechunk_id': '' if i == 0 else f"{row['arxiv_id']}#{prechunk_id}",    # Previous chunk ID
                'postchunk_id': '' if i == len(chunks)-1 else f"{row['arxiv_id']}#{postchunk_id}"  # Next chunk ID
            })
    
    # Return a new expanded DataFrame
    return pd.DataFrame(expanded_rows)

expanded_df = expand_df(df)

# Making an Encoder for Embedding
# Initializing the OpenAI Encoder for embedding generation
encoder = OpenAIEncoder(name=encoder_model_name)

# Creating a Pinecone Index (Vector DB)
pc = Pinecone(api_key=pinecone_api_key)

# Define the serverless specification for the Pinecone index
spec = ServerlessSpec(cloud=serverless_spec['cloud'], region=serverless_spec['region'])

# check if the index already exists
if index_name not in [index['name'] for index in pc.list_indexes()]:
    print('\nIndex does not exist. Creating index...')
    pc.create_index(
        index_name,
        dimension=embedding_vector_dim,   # Embedding vector dimension
        metric=similarity_func,
        spec=spec               # Cloud provider specification
    )

    # Wait until the index is ready
    while not pc.describe_index(index_name)['status']['ready']:
        time.sleep(1)

# Connecting to the Pinecone index
index = pc.Index(index_name)

# Embedding the Chunks and Uploading it to Pinecone, uploading the embeddings in batches as it is more reliable, faster, and requires fewer API calls
for i in tqdm(range(0, len(expanded_df), batch_size)):
    i_end = min(len(expanded_df), i + batch_size)
    batch = expanded_df[i:i_end].to_dict(orient='records')

    ids = [r['id'] for r in batch]
    chunks = [r['chunk'] for r in batch]
    metadata = [{
        'arxiv_id': r['arxiv_id'],
        'title': r['title'],
        'chunk': r['chunk'],
    } for r in batch]

    # 1) Fetch existing vectors by ids
    fetched = index.fetch(ids=ids)
    existing_ids = set(fetched.vectors.keys())

    # 2) Keep only missing
    missing_idx = [k for k, _id in enumerate(ids) if _id not in existing_ids]
    if not missing_idx:
        continue

    ids_to_upsert = [ids[k] for k in missing_idx]
    chunks_to_embed = [chunks[k] for k in missing_idx]
    metadata_to_upsert = [metadata[k] for k in missing_idx]

    # 3) Embed only missing
    embeds = encoder(chunks_to_embed)

    # 4) Upsert only missing
    index.upsert(vectors=list(zip(ids_to_upsert, embeds, metadata_to_upsert)))
