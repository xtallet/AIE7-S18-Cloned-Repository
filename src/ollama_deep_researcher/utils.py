import os
import httpx
import requests
from typing import Dict, Any, List, Union, Optional

from markdownify import markdownify
from langsmith import traceable
from tavily import TavilyClient
from duckduckgo_search import DDGS

from langchain_community.utilities import SearxSearchWrapper
from langchain_community.tools import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun


# Constants
CHARS_PER_TOKEN = 4


def get_config_value(value: Any) -> str:
    """
    Convert configuration values to string format, handling both string and enum types.

    Args:
        value (Any): The configuration value to process. Can be a string or an Enum.

    Returns:
        str: The string representation of the value.

    Examples:
        >>> get_config_value("tavily")
        'tavily'
        >>> get_config_value(SearchAPI.TAVILY)
        'tavily'
    """
    return value if isinstance(value, str) else value.value


def strip_thinking_tokens(text: str) -> str:
    """
    Remove <think> and </think> tags and their content from the text.

    Iteratively removes all occurrences of content enclosed in thinking tokens.

    Args:
        text (str): The text to process

    Returns:
        str: The text with thinking tokens and their content removed
    """
    while "<think>" in text and "</think>" in text:
        start = text.find("<think>")
        end = text.find("</think>") + len("</think>")
        text = text[:start] + text[end:]
    return text


def deduplicate_and_format_sources(
    search_response: Union[Dict[str, Any], List[Dict[str, Any]]],
    max_tokens_per_source: int,
    fetch_full_page: bool = False,
) -> str:
    """
    Format and deduplicate search responses from various search APIs.

    Takes either a single search response or list of responses from search APIs,
    deduplicates them by URL, and formats them into a structured string.

    Args:
        search_response (Union[Dict[str, Any], List[Dict[str, Any]]]): Either:
            - A dict with a 'results' key containing a list of search results
            - A list of dicts, each containing search results
        max_tokens_per_source (int): Maximum number of tokens to include for each source's content
        fetch_full_page (bool, optional): Whether to include the full page content. Defaults to False.

    Returns:
        str: Formatted string with deduplicated sources

    Raises:
        ValueError: If input is neither a dict with 'results' key nor a list of search results
    """
    # Convert input to list of results
    if isinstance(search_response, dict):
        sources_list = search_response["results"]
    elif isinstance(search_response, list):
        sources_list = []
        for response in search_response:
            if isinstance(response, dict) and "results" in response:
                sources_list.extend(response["results"])
            else:
                sources_list.extend(response)
    else:
        raise ValueError(
            "Input must be either a dict with 'results' or a list of search results"
        )

    # Deduplicate by URL
    unique_sources = {}
    for source in sources_list:
        if source["url"] not in unique_sources:
            unique_sources[source["url"]] = source

    # Format output
    formatted_text = "Sources:\n\n"
    for i, source in enumerate(unique_sources.values(), 1):
        formatted_text += f"Source: {source['title']}\n===\n"
        formatted_text += f"URL: {source['url']}\n===\n"
        formatted_text += (
            f"Most relevant content from source: {source['content']}\n===\n"
        )
        if fetch_full_page:
            # Using rough estimate of characters per token
            char_limit = max_tokens_per_source * CHARS_PER_TOKEN
            # Handle None raw_content
            raw_content = source.get("raw_content", "")
            if raw_content is None:
                raw_content = ""
                print(f"Warning: No raw_content found for source {source['url']}")
            if len(raw_content) > char_limit:
                raw_content = raw_content[:char_limit] + "... [truncated]"
            formatted_text += f"Full source content limited to {max_tokens_per_source} tokens: {raw_content}\n\n"

    return formatted_text.strip()


def format_sources(search_results: Dict[str, Any]) -> str:
    """
    Format search results into a bullet-point list of sources with URLs.

    Creates a simple bulleted list of search results with title and URL for each source.

    Args:
        search_results (Dict[str, Any]): Search response containing a 'results' key with
                                        a list of search result objects

    Returns:
        str: Formatted string with sources as bullet points in the format "* title : url"
    """
    return "\n".join(
        f"* {source['title']} : {source['url']}" for source in search_results["results"]
    )


def fetch_raw_content(url: str) -> Optional[str]:
    """
    Fetch HTML content from a URL and convert it to markdown format.

    Uses a 10-second timeout to avoid hanging on slow sites or large pages.

    Args:
        url (str): The URL to fetch content from

    Returns:
        Optional[str]: The fetched content converted to markdown if successful,
                      None if any error occurs during fetching or conversion
    """
    try:
        # Create a client with reasonable timeout
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url)
            response.raise_for_status()
            return markdownify(response.text)
    except Exception as e:
        print(f"Warning: Failed to fetch full page content for {url}: {str(e)}")
        return None


@traceable
def duckduckgo_search(
    query: str, max_results: int = 3, fetch_full_page: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Search the web using DuckDuckGo and return formatted results.

    Uses the DDGS library to perform web searches through DuckDuckGo.

    Args:
        query (str): The search query to execute
        max_results (int, optional): Maximum number of results to return. Defaults to 3.
        fetch_full_page (bool, optional): Whether to fetch full page content from result URLs.
                                         Defaults to False.
    Returns:
        Dict[str, List[Dict[str, Any]]]: Search response containing:
            - results (list): List of search result dictionaries, each containing:
                - title (str): Title of the search result
                - url (str): URL of the search result
                - content (str): Snippet/summary of the content
                - raw_content (str or None): Full page content if fetch_full_page is True,
                                            otherwise same as content
    """
    try:
        with DDGS() as ddgs:
            results = []
            search_results = list(ddgs.text(query, max_results=max_results))

            for r in search_results:
                url = r.get("href")
                title = r.get("title")
                content = r.get("body")

                if not all([url, title, content]):
                    print(f"Warning: Incomplete result from DuckDuckGo: {r}")
                    continue

                raw_content = content
                if fetch_full_page:
                    raw_content = fetch_raw_content(url)

                # Add result to list
                result = {
                    "title": title,
                    "url": url,
                    "content": content,
                    "raw_content": raw_content,
                }
                results.append(result)

            return {"results": results}
    except Exception as e:
        print(f"Error in DuckDuckGo search: {str(e)}")
        print(f"Full error details: {type(e).__name__}")
        return {"results": []}


@traceable
def searxng_search(
    query: str, max_results: int = 3, fetch_full_page: bool = False
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Search the web using SearXNG and return formatted results.

    Uses the SearxSearchWrapper to perform searches through a SearXNG instance.
    The SearXNG host URL is read from the SEARXNG_URL environment variable
    or defaults to http://localhost:8888.

    Args:
        query (str): The search query to execute
        max_results (int, optional): Maximum number of results to return. Defaults to 3.
        fetch_full_page (bool, optional): Whether to fetch full page content from result URLs.
                                         Defaults to False.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Search response containing:
            - results (list): List of search result dictionaries, each containing:
                - title (str): Title of the search result
                - url (str): URL of the search result
                - content (str): Snippet/summary of the content
                - raw_content (str or None): Full page content if fetch_full_page is True,
                                           otherwise same as content
    """
    host = os.environ.get("SEARXNG_URL", "http://localhost:8888")
    s = SearxSearchWrapper(searx_host=host)

    results = []
    search_results = s.results(query, num_results=max_results)
    for r in search_results:
        url = r.get("link")
        title = r.get("title")
        content = r.get("snippet")

        if not all([url, title, content]):
            print(f"Warning: Incomplete result from SearXNG: {r}")
            continue

        raw_content = content
        if fetch_full_page:
            raw_content = fetch_raw_content(url)

        # Add result to list
        result = {
            "title": title,
            "url": url,
            "content": content,
            "raw_content": raw_content,
        }
        results.append(result)
    return {"results": results}


def create_qdrant_vector_store(
    collection_name: str,
    url: str = "127.0.0.1:6334",
    embedding_model: str = "mxbai-embed-large"
) -> QdrantVectorStore:
    """
    Create or connect to a QDrant vector store.
    
    Args:
        collection_name: Name of the collection
        url: QDrant server URL (gRPC endpoint)
        embedding_model: Ollama model for embeddings
        
    Returns:
        QdrantVectorStore instance
    """
    try:
        print(f"🔍 [DEBUG] Creating QDrant vector store...")
        print(f"🔍 [DEBUG] Collection: {collection_name}")
        print(f"🔍 [DEBUG] URL: {url}")
        print(f"🔍 [DEBUG] Embedding model: {embedding_model}")
        
        # Initialize embeddings
        print(f"🔍 [DEBUG] Initializing Ollama embeddings...")
        embeddings = OllamaEmbeddings(model=embedding_model)
        print(f"🔍 [DEBUG] Embeddings initialized successfully")
        
        # Create or connect to QDrant using the correct syntax
        print(f"🔍 [DEBUG] Connecting to QDrant...")
        
        # Try different initialization methods
        try:
            # Method 1: Using from_documents with empty list
            vector_store = QdrantVectorStore.from_documents(
                documents=[],  # Empty list to create collection
                embedding=embeddings,  # Use 'embedding' not 'embeddings'
                url=url,
                prefer_grpc=True,
                collection_name=collection_name
            )
            print(f"🔍 [DEBUG] QDrant vector store created successfully using from_documents")
        except Exception as e1:
            print(f"🔍 [DEBUG] Method 1 failed: {e1}")
            try:
                # Method 2: Direct initialization
                vector_store = QdrantVectorStore(
                    collection_name=collection_name,
                    embedding=embeddings,  # Use 'embedding' not 'embeddings'
                    url=url,
                    prefer_grpc=True
                )
                print(f"🔍 [DEBUG] QDrant vector store created successfully using direct init")
            except Exception as e2:
                print(f"🔍 [DEBUG] Method 2 failed: {e2}")
                # Method 3: Using client directly
                from qdrant_client import QdrantClient
                client = QdrantClient(url=url)
                vector_store = QdrantVectorStore(
                    client=client,
                    collection_name=collection_name,
                    embedding=embeddings
                )
                print(f"🔍 [DEBUG] QDrant vector store created successfully using client")
        
        return vector_store
        
    except Exception as e:
        print(f"❌ Error creating QDrant vector store: {e}")
        import traceback
        traceback.print_exc()
        return None


def store_documents_in_vector_store(
    documents: List[str],
    collection_name: str,
    url: str = "127.0.0.1:6334",
    embedding_model: str = "mxbai-embed-large"
) -> bool:
    """
    Store documents in QDrant vector store.
    
    Args:
        documents: List of document strings to store
        collection_name: Name of the collection
        url: QDrant server URL
        embedding_model: Ollama model for embeddings
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Create vector store
        vector_store = create_qdrant_vector_store(collection_name, url, embedding_model)
        if not vector_store:
            return False
            
        # Convert strings to Document objects
        docs = [Document(page_content=doc, metadata={"source": "web_research"}) for doc in documents]
        
        # Add documents to vector store
        vector_store.add_documents(docs)
        
        print(f"✅ Stored {len(documents)} documents in vector store collection: {collection_name}")
        return True
        
    except Exception as e:
        print(f"❌ Error storing documents in vector store: {e}")
        return False


def search_vector_store(
    query: str,
    collection_name: str,
    url: str = "127.0.0.1:6334",
    embedding_model: str = "mxbai-embed-large",
    k: int = 5
) -> List[Document]:
    """
    Search for similar documents in QDrant vector store.
    
    Args:
        query: Search query
        collection_name: Name of the collection
        url: QDrant server URL
        embedding_model: Ollama model for embeddings
        k: Number of results to return
        
    Returns:
        List of similar documents
    """
    try:
        # Create vector store
        vector_store = create_qdrant_vector_store(collection_name, url, embedding_model)
        if not vector_store:
            return []
            
        # Search for similar documents
        results = vector_store.similarity_search(query, k=k)
        
        print(f"🔍 Found {len(results)} similar documents for query: {query}")
        return results
        
    except Exception as e:
        print(f"❌ Error searching vector store: {e}")
        return []


class QDrantRetriever(BaseRetriever):
    """Custom retriever for QDrant vector store."""
    
    def __init__(
        self,
        collection_name: str,
        url: str = "127.0.0.1:6334",
        embedding_model: str = "mxbai-embed-large",
        k: int = 5
    ):
        self.collection_name = collection_name
        self.url = url
        self.embedding_model = embedding_model
        self.k = k
        
    async def _aget_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Async method to retrieve relevant documents."""
        return search_vector_store(query, self.collection_name, self.url, self.embedding_model, self.k)
        
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Sync method to retrieve relevant documents."""
        return search_vector_store(query, self.collection_name, self.url, self.embedding_model, self.k)


@traceable
def tavily_search(
    query: str, fetch_full_page: bool = True, max_results: int = 3
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Search the web using the Tavily API and return formatted results.

    Uses the TavilyClient to perform searches. Tavily API key must be configured
    in the environment.

    Args:
        query (str): The search query to execute
        fetch_full_page (bool, optional): Whether to include raw content from sources.
                                         Defaults to True.
        max_results (int, optional): Maximum number of results to return. Defaults to 3.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Search response containing:
            - results (list): List of search result dictionaries, each containing:
                - title (str): Title of the search result
                - url (str): URL of the search result
                - content (str): Snippet/summary of the content
                - raw_content (str or None): Full content of the page if available and
                                            fetch_full_page is True
    """

    tavily_client = TavilyClient()
    return tavily_client.search(
        query, max_results=max_results, include_raw_content=fetch_full_page
    )


@traceable
def perplexity_search(
    query: str, perplexity_search_loop_count: int = 0
) -> Dict[str, Any]:
    """
    Search the web using the Perplexity API and return formatted results.

    Uses the Perplexity API to perform searches with the 'sonar-pro' model.
    Requires a PERPLEXITY_API_KEY environment variable to be set.

    Args:
        query (str): The search query to execute
        perplexity_search_loop_count (int, optional): The loop step for perplexity search
                                                     (used for source labeling). Defaults to 0.

    Returns:
        Dict[str, Any]: Search response containing:
            - results (list): List of search result dictionaries, each containing:
                - title (str): Title of the search result (includes search counter)
                - url (str): URL of the citation source
                - content (str): Content of the response or reference to main content
                - raw_content (str or None): Full content for the first source, None for additional
                                            citation sources

    Raises:
        requests.exceptions.HTTPError: If the API request fails
    """

    headers = {
        "accept": "application/json",
        "content-type": "application/json",
        "Authorization": f"Bearer {os.getenv('PERPLEXITY_API_KEY')}",
    }

    payload = {
        "model": "sonar-pro",
        "messages": [
            {
                "role": "system",
                "content": "Search the web and provide factual information with sources.",
            },
            {"role": "user", "content": query},
        ],
    }

    response = requests.post(
        "https://api.perplexity.ai/chat/completions", headers=headers, json=payload
    )
    response.raise_for_status()  # Raise exception for bad status codes

    # Parse the response
    data = response.json()
    content = data["choices"][0]["message"]["content"]

    # Perplexity returns a list of citations for a single search result
    citations = data.get("citations", ["https://perplexity.ai"])

    # Return first citation with full content, others just as references
    results = [
        {
            "title": f"Perplexity Search {perplexity_search_loop_count + 1}, Source 1",
            "url": citations[0],
            "content": content,
            "raw_content": content,
        }
    ]

    # Add additional citations without duplicating content
    for i, citation in enumerate(citations[1:], start=2):
        results.append(
            {
                "title": f"Perplexity Search {perplexity_search_loop_count + 1}, Source {i}",
                "url": citation,
                "content": "See above for full content",
                "raw_content": None,
            }
        )

    return {"results": results}


def truncate_text_by_tokens(text: str, max_tokens: int, chars_per_token: int = 4) -> str:
    """
    Truncate text to fit within the specified token limit.
    
    Args:
        text: Text to truncate
        max_tokens: Maximum number of tokens allowed
        chars_per_token: Average characters per token (default: 4)
        
    Returns:
        Truncated text that fits within token limit
    """
    max_chars = max_tokens * chars_per_token
    
    if len(text) <= max_chars:
        return text
    
    # Truncate and add ellipsis
    truncated = text[:max_chars - 3] + "..."
    return truncated


def smart_truncate_sources(sources: List[Dict[str, Any]], max_tokens_per_source: int, max_total_tokens: int) -> str:
    """
    Smartly truncate sources to fit within token limits.
    
    Args:
        sources: List of source dictionaries
        max_tokens_per_source: Maximum tokens per individual source
        max_total_tokens: Maximum total tokens across all sources
        
    Returns:
        Formatted and truncated sources string
    """
    formatted_sources = []
    current_total_tokens = 0
    
    for source in sources:
        # Format the source - wrap in the expected structure for format_sources
        source_text = format_sources({"results": [source]})
        
        # Calculate tokens for this source
        source_tokens = len(source_text) // 4  # Approximate tokens
        
        # Check if adding this source would exceed total limit
        if current_total_tokens + source_tokens > max_total_tokens:
            break
            
        # Truncate individual source if needed
        if source_tokens > max_tokens_per_source:
            source_text = truncate_text_by_tokens(source_text, max_tokens_per_source)
            
        formatted_sources.append(source_text)
        current_total_tokens += source_tokens
    
    return "\n\n".join(formatted_sources)
