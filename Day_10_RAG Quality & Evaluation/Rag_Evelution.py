"""
RAG app + Ragas test set generation + evaluation (Ragas 0.2.x)

Install once:
    pip install python-dotenv langchain-community unstructured langchain-openai "ragas==0.2.15" \
        langchain-text-splitters langchain-core qdrant-client langchain-qdrant langgraph pandas

Put your OpenAI key in a file called .env next to this script:
    OPENAI_API_KEY=sk-proj-your-NEW-key

Put your .html files inside a folder called data/

Outputs:
    ai_across_years_kg.json   - knowledge graph (reused on next run, saves money)
    testset.csv               - generated questions + reference answers
    rag_answers.csv           - questions + your RAG app's answers + retrieved contexts
    evaluation_results.csv    - Ragas scores for every question

IMPORTANT: if you ran an older version of this script, delete ai_across_years_kg.json
once so the knowledge graph is rebuilt from the chunks.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# STEP 1: Load the API key from .env
# ---------------------------------------------------------------------------
from dotenv import load_dotenv

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found. Create a .env file with OPENAI_API_KEY=sk-...")

# ---------------------------------------------------------------------------
# STEP 2: Load the HTML documents and split them into chunks
#   (chunks are used BOTH for the knowledge graph and for the RAG app)
# ---------------------------------------------------------------------------
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent          # folder where this .py file lives
DATA_PATH = BASE_DIR / "data"
print("Looking for HTML files in:", DATA_PATH)

loader = DirectoryLoader(str(DATA_PATH), glob="*.html")
docs = loader.load()
print(f"Loaded {len(docs)} documents")
if not docs:
    raise SystemExit("No .html files found in data/ - check the folder path.")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_documents = text_splitter.split_documents(docs)
print(f"Split into {len(split_documents)} chunks")

# ---------------------------------------------------------------------------
# STEP 3: Models used by Ragas to GENERATE the test set
# ---------------------------------------------------------------------------
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

generator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o"))
generator_embeddings = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(model="text-embedding-3-small")
)

# ---------------------------------------------------------------------------
# STEP 4: Build the knowledge graph from the CHUNKS (or reuse the saved one)
#   One node per chunk gives Ragas ~20 nodes with entities instead of a handful,
#   which is what single-hop and multi-hop question generation need.
# ---------------------------------------------------------------------------
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.transforms import default_transforms, apply_transforms

KG_FILE = BASE_DIR / "ai_across_years_kg.json"

if KG_FILE.exists():
    print(f"Reusing saved knowledge graph: {KG_FILE}")
    kg = KnowledgeGraph.load(str(KG_FILE))
else:
    print("Building knowledge graph (this calls GPT-4o and can take a few minutes)...")
    kg = KnowledgeGraph()
    for chunk in split_documents:
        kg.nodes.append(
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": chunk.page_content,
                    "document_metadata": chunk.metadata,
                },
            )
        )
    transforms = default_transforms(
        documents=split_documents,
        llm=generator_llm,
        embedding_model=generator_embeddings,
    )
    apply_transforms(kg, transforms)
    kg.save(str(KG_FILE))

print(kg)
nodes_with_entities = sum(1 for n in kg.nodes if n.get_property("entities"))
print(f"Nodes with entities: {nodes_with_entities}")
if nodes_with_entities == 0:
    raise SystemExit(
        f"No nodes have entities. Delete {KG_FILE.name} and run again "
        "(or add more / longer documents)."
    )

# ---------------------------------------------------------------------------
# STEP 5: Generate the synthetic test set (questions + reference answers)
# ---------------------------------------------------------------------------
from ragas.testset import TestsetGenerator
from ragas.testset.persona import Persona
from ragas.testset.synthesizers import (
    SingleHopSpecificQuerySynthesizer,
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
)

TESTSET_SIZE = 20
MAX_ATTEMPTS = 3

# Fixed personas (instead of 3 auto-generated ones) give Ragas more chances to
# match a persona to each chunk's entities. No match = no question for that chunk.
personas = [
    Persona(
        name="AI student",
        role_description="A student learning the history and basic concepts of artificial intelligence, "
        "machine learning, LLMs and AI agents.",
    ),
    Persona(
        name="Software engineer",
        role_description="A developer who wants to build applications with LLMs, agents, RAG and "
        "other AI tools and cares about how they work in practice.",
    ),
    Persona(
        name="Tech journalist",
        role_description="A writer covering AI milestones, companies, people, models and their "
        "impact on society and business.",
    ),
    Persona(
        name="Business manager",
        role_description="A manager evaluating how AI and automation can be used in their company, "
        "interested in use cases, benefits and risks.",
    ),
]

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings,
    knowledge_graph=kg,
    persona_list=personas,
)

full_distribution = [
    (SingleHopSpecificQuerySynthesizer(llm=generator_llm), 0.5),
    (MultiHopAbstractQuerySynthesizer(llm=generator_llm), 0.25),
    (MultiHopSpecificQuerySynthesizer(llm=generator_llm), 0.25),
]
single_hop_only = [(SingleHopSpecificQuerySynthesizer(llm=generator_llm), 1.0)]

testset = None
for attempt in range(1, MAX_ATTEMPTS + 1):
    try:
        testset = generator.generate(
            testset_size=TESTSET_SIZE,
            query_distribution=full_distribution,
            num_personas=len(personas),
        )
    except ValueError as e:
        # Happens with few/small documents: not enough related chunks for multi-hop questions
        print(f"Multi-hop generation failed ({e}). Falling back to single-hop questions only.")
        testset = generator.generate(
            testset_size=TESTSET_SIZE,
            query_distribution=single_hop_only,
            num_personas=len(personas),
        )
    if len(testset.samples) > 0:
        break
    print(f"Attempt {attempt}: Ragas generated 0 questions, retrying...")

if testset is None or len(testset.samples) == 0:
    raise SystemExit(
        "Ragas generated 0 questions after several attempts. "
        "Add more/longer documents to data/, or write test questions by hand."
    )

testset_df = testset.to_pandas()
testset_df.to_csv("testset.csv", index=False)
print(f"Saved {len(testset_df)} test questions to testset.csv")

# ---------------------------------------------------------------------------
# STEP 6: Build the RAG app (embed chunks -> Qdrant -> retrieve -> generate)
# ---------------------------------------------------------------------------
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")  # 1536 dimensions

client = QdrantClient(":memory:")
client.create_collection(
    collection_name="ai_across_years",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
)
vector_store = QdrantVectorStore(
    client=client,
    collection_name="ai_across_years",
    embedding=embeddings,
)
vector_store.add_documents(documents=split_documents)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = """\
You are a helpful assistant who answers questions based on provided context. \
You must only use the provided context, and cannot use your own knowledge. \
If the context does not contain the answer, say "I don't know".

### Question
{question}

### Context
{context}
"""
rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
llm = ChatOpenAI(model="gpt-4o-mini")

from typing import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import START, StateGraph


class State(TypedDict):
    question: str
    context: List[Document]
    response: str


def retrieve(state: State):
    return {"context": retriever.invoke(state["question"])}


def generate(state: State):
    docs_content = "\n\n".join(d.page_content for d in state["context"])
    messages = rag_prompt.format_messages(question=state["question"], context=docs_content)
    return {"response": llm.invoke(messages).content}


graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()

# Quick sanity check
test = graph.invoke({"question": "How are LLM agents useful?"})
print("\nSanity check answer:\n", test["response"], "\n")

# ---------------------------------------------------------------------------
# STEP 7: Run every test question through the RAG app
# ---------------------------------------------------------------------------
from ragas import EvaluationDataset, SingleTurnSample

samples = []
for i, s in enumerate(testset.samples, start=1):
    question = s.eval_sample.user_input
    print(f"[{i}/{len(testset.samples)}] {question[:80]}")
    out = graph.invoke({"question": question})
    samples.append(
        SingleTurnSample(
            user_input=question,
            reference=s.eval_sample.reference,
            response=out["response"],
            retrieved_contexts=[d.page_content for d in out["context"]],
        )
    )

if not samples:
    raise SystemExit("eval_dataset is empty - no questions to evaluate")

eval_dataset = EvaluationDataset(samples=samples)
eval_dataset.to_pandas().to_csv("rag_answers.csv", index=False)
print("Saved RAG answers to rag_answers.csv")

# ---------------------------------------------------------------------------
# STEP 8: Evaluate with Ragas
# ---------------------------------------------------------------------------
from ragas import evaluate, RunConfig
from ragas.metrics import (
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness,
    ResponseRelevancy,
)

evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))

result = evaluate(
    dataset=eval_dataset,
    metrics=[
        LLMContextRecall(),
        Faithfulness(),
        FactualCorrectness(),
        ResponseRelevancy(),
    ],
    llm=evaluator_llm,
    embeddings=generator_embeddings,
    run_config=RunConfig(timeout=360, max_workers=4),  # fewer workers = fewer rate-limit errors
)

print("\n===== RAGAS SCORES (average) =====")
print(result)

result_df = result.to_pandas()
result_df.to_csv("evaluation_results.csv", index=False)
print("\nSaved per-question scores to evaluation_results.csv")