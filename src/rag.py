from retriever import Retriever
from bm25_index import BM25Retriever
from reranker import Reranker

class RAGPipeline:
    def __init__(self, use_bm25=False):
        if use_bm25:
            self.retriever = BM25Retriever()
            self.retriever.load_index()
        else:
            self.retriever = Retriever()
        self.reranker = Reranker()

    def ask(self, question, top_k=3):
        # Step 1: Retrieve candidates
        candidates = self.retriever.query(question, top_k=5)

        # Step 2: Rerank candidates
        reranked = self.reranker.rerank(question, candidates, top_k=top_k)

        # Step 3: Format results
        return [
            {"text": r[0][0], "source": r[0][1], "score": float(r[1])}
            for r in reranked
        ]

if __name__ == "__main__":
    rag = RAGPipeline(use_bm25=False)  # set True for BM25 search
    query = "What is in the documents?"
    results = rag.ask(query)
    print(f"\n[Q] {query}\n")
    for res in results:
        print(f"- {res['text']}  (source: {res['source']}, score: {res['score']:.4f})")
