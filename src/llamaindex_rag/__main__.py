from text_rag.cli import run

from .rag import LlamaIndexIngester, LlamaIndexQuery

run("llamaindex", LlamaIndexIngester, LlamaIndexQuery)
