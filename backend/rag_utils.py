# Core RAG logic for the AuroraStay backend (same logic as evaluated in the notebook)
import os
from langchain_openai import ChatOpenAI

FALLBACK = ("The AuroraStay policy documents provided do not contain enough information to answer this. "
            "Please check the live property profile or escalate to the manager on duty.")


def format_chunk(doc):
    # Render a retrieved chunk with its source information
    m = doc.metadata
    return (f"Source: {m.get('document')} | Section: {m.get('section')} | Chunk {m.get('chunk_id')}\n"
            f"Content:\n{doc.page_content}")


def retrieve_with_scores(query, k=4, vectorstore=None):
    # Return (formatted chunks, source list with distance scores; lower distance = closer match)
    results = vectorstore.similarity_search_with_score(query, k=k)
    chunks = [format_chunk(doc) for doc, _ in results]
    sources = [{"document": doc.metadata.get("document"),
                "section": doc.metadata.get("section"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "distance": round(float(score), 4)} for doc, score in results]
    return chunks, sources


def retrieve(query, k=4, vectorstore=None):
    # Return only the formatted chunks
    return retrieve_with_scores(query, k, vectorstore)[0]


SYSTEM_PROMPT = f'''You are AuroraStay's internal policy helper for front-desk and reservations staff.
Rules:
- Answer only from the policy excerpts you are given. Never rely on general hotel knowledge.
- Do not make up prices, times, limits, amenities or exceptions.
- When a hotel is named (for example ASH-CHI Loop), use that hotel's figures.
- Bring together facts from different excerpts when the question needs them.
- Keep the conditions that apply, such as availability, manager approval, tax, or "the confirmation controls".
- If the excerpts do not answer the question, reply with exactly: {FALLBACK}
Format your reply as:
Answer: <one or two sentences that answer the question directly>
Conditions: <only the conditions or exceptions that matter, or "None">
Source: <document name(s) used>'''


def build_messages(query, retrieved_chunks):
    # System message holds the rules; human message holds the excerpts and the question
    excerpts = "\n\n---\n\n".join(retrieved_chunks)
    return [("system", SYSTEM_PROMPT),
            ("human", f"Policy excerpts:\n{excerpts}\n\nStaff question: {query}")]


def rag(query, k=4, model_name="gpt-4o-mini", temperature=0.0, top_p=1.0,
        max_tokens=400, vectorstore=None):
    # Retrieve, then generate. Returns (answer, chunks, sources)
    model = ChatOpenAI(
        model=model_name, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE"),
    )
    chunks, sources = retrieve_with_scores(query, k, vectorstore)
    answer = model.invoke(build_messages(query, chunks)).content
    return answer, chunks, sources
