from text_rag.cli import run

from .rag import ChonkieIngester, ChonkieQuery

run("chonkie", ChonkieIngester, ChonkieQuery)
