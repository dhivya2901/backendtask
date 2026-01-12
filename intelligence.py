from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util
import os

# 1. SETUP - Using the Stable 2026 Client with API v1
client = genai.Client(
    api_key="AIzaSyD2riCHeRud3iV2EzQQ9eLQzFG0u9y-TXc",
    http_options={'api_version': 'v1'} 
)

print("Initializing Intelligence System...")
# Local Semantic Model (Converts text to 384-dimensional math vectors)
embedder = SentenceTransformer('all-MiniLM-L6-v2')

def run_academic_assistant():
    # 2. LOAD KNOWLEDGE BASE
    if not os.path.exists("notes.txt"):
        print("Error: 'notes.txt' not found! Please create it in C:\\task\\")
        return

    with open("notes.txt", "r") as f:
        # Split notes by double-newlines to create distinct 'knowledge chunks'
        chunks = [c.strip() for c in f.read().split('\n\n') if len(c) > 5]

    if not chunks:
        print("Error: 'notes.txt' is empty!")
        return

    # Create mathematical fingerprints for every note
    chunk_embeddings = embedder.encode(chunks, convert_to_tensor=True)

    print("\n" + "═"*40)
    print("      ACADEMIC ASSISTANT ONLINE")
    print("      (RAG Pipeline: v2.5 Stable)")
    print("═"*40)

    while True:
        question = input("\nStudent Question (or type 'exit'): ")
        if question.lower() == 'exit': break

        # 3. SEMANTIC SEARCH (Retrieval)
        q_vec = embedder.encode(question, convert_to_tensor=True)
        hits = util.semantic_search(q_vec, chunk_embeddings, top_k=1)
        
        score = hits[0][0]['score']
        best_note = chunks[hits[0][0]['corpus_id']]

        # 4. HALLUCINATION CONTROL (Thresholding)
        # If the math distance is too far, the AI won't guess.
        if score < 0.35:
            print("\n❌ AI: I'm sorry, I couldn't find a direct match in your notes.")
            continue

        # 5. CONTEXTUAL GENERATION (Augmentation)
        try:
            # We "ground" the AI by passing the specific note we found
            response = client.models.generate_content(
                model='gemini-2.5-flash', 
                contents=f"Answer based ONLY on this text: {best_note}\nQuestion: {question}"
            )
            
            # Professional Output Formatting
            print("\n" + "─" * 50)
            print(f"🎓 AI ANSWER:")
            print(f"{response.text.strip()}")
            print(f"\n📚 SOURCE USED:")
            print(f"\"{best_note[:150]}...\"") # Shows the start of the source for proof
            print("─" * 50)

        except Exception as e:
            print(f"\n⚠️ API Connection Error: {e}")

if __name__ == "__main__":
    run_academic_assistant()