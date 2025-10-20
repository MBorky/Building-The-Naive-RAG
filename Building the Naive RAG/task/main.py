from importlib.metadata import metadata
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import re
import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import IMSDbLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import sys
from langchain_openai import OpenAIEmbeddings
import dotenv
from uuid import uuid4
from langchain_core.documents import Document
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def get_html_as_soup(url: str) -> BeautifulSoup:
    response = requests.get(url)
    s = BeautifulSoup(response.text, 'html.parser')
    return s

def load_and_clean_script(url: str) -> str:
    loader = IMSDbLoader(url, raise_for_status=True)
    data = loader.load()
    script = data[0].page_content
    cln_script = re.sub(r"\s+", ' ', script).strip()
    return cln_script

def recursive_splitter(text: str, sep: list, k_separator=True, c_size:int =500, c_overlap:int =10,) -> list:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=c_size, chunk_overlap=c_overlap,
                                                   separators=sep, keep_separator=k_separator)
    docs = text_splitter.split_text(text)
    return docs

def create_collection_qdrant(client: QdrantClient, title_film: str) -> None:
    collection_name_cleared = title_film.replace(' ', '-')
    if not client.collection_exists(collection_name_cleared):
        client.create_collection(collection_name=collection_name_cleared,
                                 vectors_config=VectorParams(size=1536,
                                                             distance=Distance.COSINE))
    else:
        print(f"Collection {collection_name_cleared} already exists")
    
def add_vectors_to_collection(collection: QdrantVectorStore,
                              docs: list[str]) -> None:
    docs_prepared = [Document(page_content=doc) for doc in docs]
    uuids = [str(uuid4()) for _ in range(len(docs))]
    collection.add_documents(documents=docs_prepared, ids=uuids)
    
    
async def embedding_text(texts: list[str]) -> list[list[float]]:
    embedding = OpenAIEmbeddings(model="text-embedding-ada-002",
                                 base_url="https://litellm.aks-hs-prod.int.hyperskill.org/openai")
    
    vectors = await embedding.aembed_documents(texts)
    return vectors
 
    
    
soup = get_html_as_soup('https://imsdb.com/all-scripts.html')
clientQdrant =  QdrantClient(url="http://localhost:6333")
dotenv.load_dotenv(override=True)

title = input()
print()
print()
title_url = f'https://imsdb.com/scripts/{title.replace(" ", "-")}.html'

try:
    clean_script = load_and_clean_script(title_url)
    print(f"Loaded script for {title} from {title_url}.")
    print()
except Exception as e:
    print(f"Script for '{title}' wasn't found in the list of movie scripts.")
    sys.exit(0)

split_script = recursive_splitter(clean_script, sep=['INT.'])
print(f"Found {len(split_script)} scenes in the script for {title}.")
create_collection_qdrant(clientQdrant, title)
vec_store = QdrantVectorStore(
    client=clientQdrant,
    collection_name=title.replace(' ', '-'),
    embedding=OpenAIEmbeddings(model="text-embedding-ada-002",
                               base_url="https://litellm.aks-hs-prod.int.hyperskill.org/openai",
                               api_key=os.getenv("OPENAI_API_KEY")),
    
)
llm = ChatOpenAI(model="gpt-4o-mini",
                 base_url="https://litellm.aks-hs-prod.int.hyperskill.org/openai",
                 api_key=os.getenv("OPENAI_API_KEY"))
add_vectors_to_collection(vec_store, split_script)

print()
print(f"Embedded script for {title}.")

template = ChatPromptTemplate.from_messages([("system", "rewrite the user "
                                                        "query, "
                                                        "to find helpful "
                                                        "scenes, ensuring "
                                                        "that it emphasizes the necessary keywords for scene retrieval"),
                                             ("human", "{query}"),])

print()
query = input()
chain = template | llm | StrOutputParser()
answer = chain.invoke({"query": query})
print(f"Rewritten query to: '{answer}'.")
print()
found_scenes = vec_store.similarity_search(answer, k=5)

template2 = ChatPromptTemplate.from_messages([("system", "Act as an expert "
                                                         "on movie scripts"),
                                              ("human", "{query}, use the "
                                                        "following scenes "
                                                        "as help: {"
                                                        "scenes}. Write "
                                                        "only script, "
                                                        "nothing more"),])

chain2 = template2 | llm | StrOutputParser()
answer2 = chain2.invoke({"query": answer, "scenes": found_scenes})
print(f"Final Answer:\n{answer2}")