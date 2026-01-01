from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

#load model
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Python is used for machine learning",
    "Football is played worldwide",
    "Deep learning uses neural networks",
    "Messi scored a goal",
    "Artificial intelligence is transforming industries"
]

doc_embeddings = model.encode(documents)

def semantic_search(query,top_k=3):
    query_embeddings = model.encode([query])
    similarities = cosine_similarity(query_embeddings, doc_embeddings)[0]
    
    #get top k indices
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "document":documents[idx],
            "score":similarities[idx]
        })
        
    return results

query = "AI and machine learning"
results = semantic_search(query)
for r in results:
    print(f"{r["document"]} (score: {r["score"]:.3f})")