"""
Test module imports across the stack to ensure clean dependency resolution.
"""

def test_streamlit_import():
    import streamlit
    assert streamlit.__version__ is not None

def test_pymupdf_import():
    import pymupdf
    assert pymupdf.__version__ is not None

def test_sentence_transformers_import():
    import sentence_transformers
    assert sentence_transformers.__version__ is not None

def test_chromadb_import():
    import chromadb
    assert chromadb.__version__ is not None

def test_pandas_and_dotenv_import():
    import pandas
    import dotenv
    assert pandas.__version__ is not None
    assert dotenv.__file__ is not None

def test_llm_clients_import():
    import groq
    from google import genai
    assert groq.__version__ is not None
    assert genai.__name__ is not None
