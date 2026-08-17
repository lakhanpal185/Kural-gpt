# Thirukkural GPT

A semantic question-answering app for Thirukkural built with Python, LangChain, Weaviate, SentenceTransformers, and Gradio.

The project stores Thirukkural verses and explanations in a vector database, retrieves the most relevant context for a user query, and uses a Hugging Face language model to answer questions in natural language.

## Overview

This project brings the wisdom of Thirukkural into a chatbot-like interface. Users can ask questions about virtue, life, ethics, and human conduct, and the app returns responses grounded in the relevant couplets and explanations.

## Features

- Semantic search over Thirukkural content using vector embeddings
- Weaviate-powered storage and retrieval
- Natural language responses powered by LangChain + Hugging Face models
- Gradio chat interface for interactive use
- Context-based retrieval from verses, translations, and explanations
- One-time data ingestion pipeline from a CSV dataset

## Tech Stack

- Python
- LangChain
- Hugging Face Hub
- Weaviate
- SentenceTransformers
- Gradio
- Pandas

## Project Structure

```text
project-work/
├── app.py                 # Main Gradio chat application
├── thirukkuraldb.py       # Weaviate database helper class
├── client.py              # Example client script
├── thirukkural.csv        # Thirukkural dataset
├── requirement.txt        # Python dependencies
├── readme.md              # Project documentation
├── readme.txt             # Notes / older instructions
├── key.py                 # Token configuration file (should stay local)
├── issues_solu.txt        # Project notes / debugging ideas
├── lagchain_weaviate.py   # Weaviate/LangChain experiments
├── archive/               # Archived datasets
├── vectordb/              # Local Weaviate data directory
├── gradio_cached_examples/ # Cached Gradio examples
├── .gitignore             # Ignored files and directories
└── .git/                  # Git metadata
```

## Prerequisites

- Python 3.9+
- pip
- Local Weaviate instance
- Hugging Face access token
- Internet access for model downloads

## Setup

1. Clone the repository:

```bash
git clone <your-repository-url>
cd project-work
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirement.txt
```

## Weaviate Setup

Set the required environment variables before starting the database:

```bash
export AUTHENTICATION_APIKEY_ENABLED=false
export AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true
export PERSISTENCE_DATA_PATH="/absolute/path/to/project-work/vectordb/data"
```

Start the Weaviate server:

```bash
./weaviate --host=127.0.0.1 --port=8080 --scheme=http
```

## Environment Variables

Set your Hugging Face token without committing it to Git:

```bash
export HUGGINGFACEHUB_API_TOKEN="your_huggingface_token_here"
```

You may also configure model-related variables as needed:

```bash
export TRANSFORMERS_INFERENCE_API="http://localhost:8080"
export TRANSFORMERS_MODEL="sentence-transformers/paraphrase-MiniLM-L6-v2"
```

## Running the App

Start the Gradio app:

```bash
python app.py
```

Then open the local URL shown in the terminal, usually something like:

```text
http://127.0.0.1:7860
```

## Data Ingestion

The project uses a one-time database setup workflow. In `app.py`, the schema creation and CSV insertion block is currently commented out and can be enabled when initializing the database for the first time.

This workflow includes:

1. Creating the Weaviate schema
2. Reading records from `thirukkural.csv`
3. Encoding verse + explanation text into vectors
4. Saving each record into the vector database

## Example Queries

- What does Thirukkural say about honesty?
- Explain the value of compassion.
- How can I improve my character according to Thirukkural?
- What is the meaning of love and kindness?

## Security Notes

Important:

- Never commit API keys, tokens, or environment secrets to Git
- Do not commit `.env` files
- Keep `key.py` local or remove it from version control
- Ignore generated folders like `__pycache__`, `*.pyc`, and local runtime data

A good `.gitignore` includes entries such as:

```gitignore
__pycache__/
*.pyc
.env
.env.*
key.py
archive/
vectordb/
gradio_cached_examples/
```

## Project Goal

To provide an AI-powered, semantically searchable interface for exploring the wisdom of Thirukkural in a simple and interactive way.

## License

This project is intended for educational and research use. Check the repository license if one is added later.
