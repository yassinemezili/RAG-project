"""A small terminal-based assistant for asking questions about PDF files."""

import json
from pathlib import Path

import faiss
import fitz
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent
PDF_DIR = ROOT / "documents"
INDEX_DIR = ROOT / "index"
FAISS_FILE = INDEX_DIR / "documents.faiss"
DATA_FILE = INDEX_DIR / "passages.json"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
GENERATION_MODEL = "Qwen/Qwen2.5-3B-Instruct"
CHUNK_SIZE = 850
CHUNK_OVERLAP = 120
TOP_K = 4


def extract_pages(pdf_path):
    """Return non-empty page text with its source page number."""
    pages = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = " ".join(page.get_text().split())
            if text:
                pages.append((page_number, text))
    return pages


def split_text(text):
    """Split text into overlapping character-based passages."""
    passages = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        piece = text[start:end].strip()
        if piece:
            passages.append(piece)
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return passages


def build_index():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"\nNo PDF files found. Add PDF files to: {PDF_DIR}")
        return

    print("\nLoading embedding model...")
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    records = []

    for pdf_path in pdf_files:
        print(f"Reading: {pdf_path.name}")
        for page_number, page_text in extract_pages(pdf_path):
            for passage in split_text(page_text):
                records.append({
                    "text": passage,
                    "source": pdf_path.name,
                    "page": page_number,
                })

    if not records:
        print("No readable text was found in the PDFs.")
        return

    print(f"Creating embeddings for {len(records)} passages...")
    vectors = encoder.encode(
        [item["text"] for item in records],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(FAISS_FILE))
    DATA_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nIndex created successfully: {len(records)} passages.")


def load_index():
    if not FAISS_FILE.exists() or not DATA_FILE.exists():
        print("\nNo index found. Choose 'Build document index' first.")
        return None, None, None

    index = faiss.read_index(str(FAISS_FILE))
    records = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    print("Loading embedding model...")
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    return index, records, encoder


def retrieve(question, index, records, encoder):
    query_vector = encoder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, positions = index.search(query_vector, min(TOP_K, len(records)))
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position >= 0:
            results.append((float(score), records[int(position)]))
    return results


def generate_answer(question, results):
    print("Loading language model (first run may take a while)...")
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        GENERATION_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()

    context = "\n\n".join(
        f"[{i}] Source: {item['source']}, page {item['page']}\n{item['text']}"
        for i, (_, item) in enumerate(results, start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the question using only the supplied document passages. "
                "If the passages do not contain the answer, say that the documents "
                "do not provide enough information. Do not invent facts."
            ),
        },
        {
            "role": "user",
            "content": f"Document passages:\n{context}\n\nQuestion: {question}",
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=350,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    answer_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
    del model, tokenizer
    return answer


def ask_question():
    index, records, encoder = load_index()
    if index is None:
        return

    while True:
        question = input("\nYour question (or 'back'): ").strip()
        if question.lower() in {"back", "exit", "quit"}:
            return
        if not question:
            continue

        results = retrieve(question, index, records, encoder)
        if not results:
            print("No relevant passages were found.")
            continue

        try:
            answer = generate_answer(question, results)
            print("\nANSWER\n" + "-" * 60)
            print(answer)
        except Exception as error:
            print(f"\nGeneration failed: {error}")
            print("Retrieved passages are shown below so you can still inspect them.")

        print("\nSOURCES\n" + "-" * 60)
        for number, (score, item) in enumerate(results, start=1):
            print(f"[{number}] {item['source']} | page {item['page']} | similarity {score:.3f}")
            print(item["text"][:350] + ("..." if len(item["text"]) > 350 else ""))
            print()


def main():
    PDF_DIR.mkdir(exist_ok=True)
    INDEX_DIR.mkdir(exist_ok=True)
    while True:
        print("\n" + "=" * 48)
        print("          PDF KNOWLEDGE ASSISTANT")
        print("=" * 48)
        print("1. Build / update document index")
        print("2. Ask a question")
        print("3. Exit")
        choice = input("\nChoose an option: ").strip()

        if choice == "1":
            try:
                build_index()
            except Exception as error:
                print(f"\nIndexing failed: {error}")
        elif choice == "2":
            try:
                ask_question()
            except Exception as error:
                print(f"\nCould not start question session: {error}")
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
