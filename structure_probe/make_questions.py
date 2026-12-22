"""Probe questions whose answers sit in a figure, table or equation. AI-written, reviewed by the team."""
import json

F, M = "FlashRAG", "MedRAG"
Q = [
 # figures
 ("figure",F,4,"Besides sequential, conditional, branching and iterative, which pipelines appear in the pipelines row of the FlashRAG overview?","Self-Ask, Self-RAG, FLARE and Loop pipelines."),
 ("figure",F,4,"Which task categories are listed in FlashRAG's Dataset Zoo?","Simple QA, multi-hop QA, long-form QA, multiple choice, dialog generation, entity linking, fact verification, slot filling, visual QA and other datasets."),
 ("figure",F,4,"What four items make up the Corpus Zoo in the FlashRAG overview?","Wikipedia, MS MARCO, a pre-built index and pre-processing scripts."),
 ("figure",F,4,"Which refiners are shown as basic components in the FlashRAG overview?","Extractive, Abstractive, RECOMP, LLMLingua and Selective-Context refiners."),
 ("figure",F,4,"In FlashRAG's comparison of average metric scores across three retrievers, which retriever generally performs worst?","BM25, which scores below the Bge-base and E5-base retrievers."),
 ("figure",M,3,"In the motivating example for MedRAG, how old is the patient and what follow-up question does MedRAG suggest asking?","The patient is 74. MedRAG suggests asking whether standing increases pain compared to cycling."),
 ("figure",M,3,"In the motivating example, what three shortcomings are attached to the answers of existing RAG and LLM systems?","Inaccuracy, vagueness and heuristics."),
 ("figure",M,5,"Which index search tool does the MedRAG overall framework use to find the top-k relevant EHRs?","FAISS index search."),
 ("figure",M,5,"What are the four outputs shown in the MedRAG overall framework?","Diagnosis, treatment, medication and follow-up questions."),
 ("figure",M,9,"In the MedRAG ablation on the CPDD dataset, what is the L3 accuracy when both the retriever and KG-elicited reasoning are removed?","9.43."),
 ("figure",M,9,"In the MedRAG ablation, what is the L1 accuracy with randomly chosen documents and correct KG-elicited reasoning?","79.17."),
 ("figure",M,16,"Which three disease clusters are highlighted in the disease clustering result on CPDD?","Sacroiliac joint pathology, chronic neck pain and subacute post-herpetic neuralgia."),
 ("figure",M,17,"What name does the healthcare copilot give itself in the user interface?","Chris."),
 ("figure",M,17,"In the healthcare copilot example, what file does the user upload and what diagnosis is returned?","patient_501.json is uploaded and the diagnosis is lumbar canal stenosis."),
 ("figure",M,17,"In the healthcare copilot example, what instructive follow-up question is asked about pain relief?","Does leaning forward or sitting relieve your pain?"),
 # tables
 ("table",F,3,"Which toolkit other than FlashRAG supports six methods, and how many datasets does it provide?","RAGLab, which provides 10 datasets."),
 ("table",F,3,"How many datasets and methods does AutoRAG provide in the toolkit comparison?","4 datasets and 2 methods."),
 ("table",F,4,"What exact match score does Spring achieve on TriviaQA in FlashRAG's benchmark?","64.6."),
 ("table",F,4,"What F1 score does IRCoT reach on HotpotQA in FlashRAG's benchmark?","41.5."),
 ("table",F,5,"What GAOKAO-MM accuracy does Qwen2-VL-7B get when the retriever is used?","0.398."),
 ("table",M,8,"What L3 accuracy does FLARE obtain on DDXPlus?","31.02."),
 ("table",M,8,"Which method has the highest L1 accuracy on DDXPlus, and what is the value?","FL-RAG, with 90.12."),
 ("table",M,8,"What is SR-RAG's L2 accuracy on CPDD?","60.38."),
 ("table",M,8,"What L3 accuracy does Qwen-2.5 reach without and with KG-elicited reasoning?","39.62 without and 64.29 with."),
 ("table",M,8,"What L2 accuracy does GPT-4o achieve with KG-elicited reasoning?","81.78."),
 ("table",M,9,"What is the L2 accuracy at a 33.3% manifestation masking ratio?","67.35."),
 ("table",M,13,"What METEOR score does Dragin get in the report generation results?","0.2081."),
 ("table",M,13,"What is the L3 accuracy without the diagnostic key difference node?","64.15."),
 # equations
 ("equation",M,6,"In the filtering function applied to similarity scores, what value is returned when a score does not exceed the matching threshold?","0."),
 ("equation",M,6,"The final set of level-4 entities is the union of which two sets?","E_L4d and E_L4a."),
 ("equation",M,6,"In the hierarchical aggregation equation, which values does the level index i take?","3 and 2."),
]
from pathlib import Path
with open(Path(__file__).parent / "questions.jsonl", "w") as f:
    for kind, paper, page, q, a in Q:
        f.write(json.dumps({"kind": kind, "paper_name": paper, "page_number": page, "question": q, "expected_answer": a}) + "\n")
print(len(Q), {k: sum(x[0] == k for x in Q) for k in ("figure", "table", "equation")})
