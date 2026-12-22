from vision_embeddings_evaluation import config

PDFS = [config.DATA_DIR / "flashRAG.pdf", config.DATA_DIR / "MedRAG.pdf"]  # same corpus as the vision run
GOLDEN = config.ROOT / "dataset" / "golden_2papers.jsonl"  # same 50 questions as the vision run
CHUNK_SIZE = 512  # tokens (cl100k), about a third of an average page
CHUNK_OVERLAP = 64
SEARCH_CHUNKS = 30  # enough chunks to yield RETRIEVE_K distinct pages for page-level metrics
CONTEXT_CHUNKS = 5  # passages sent to the LLM
