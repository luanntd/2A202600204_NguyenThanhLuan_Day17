"""SemanticMemory - ChromaDB-backed semantic memory with OpenAI embeddings."""
from typing import Any
import os
import uuid


class SemanticMemory:
    """Semantic memory using Chroma vector search."""

    def __init__(
        self,
        persist_dir: str = "./chroma_data",
        collection_name: str = "semantic_memory",
        openai_api_key: str | None = None,
        embedding_model: str = "text-embedding-3-small",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self._openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")

        self._collection = None
        self._client = None
        self._fallback_store: list[dict[str, Any]] = []
        self._initialize_chroma()

    def _initialize_chroma(self) -> None:
        """Initialize Chroma client/collection with OpenAI embedding function."""
        try:
            import chromadb
            from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

            os.makedirs(self.persist_dir, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self.persist_dir)

            embedding_fn = None
            if self._openai_api_key:
                embedding_fn = OpenAIEmbeddingFunction(
                    api_key=self._openai_api_key,
                    model_name=self.embedding_model,
                )

            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=embedding_fn,
            )
        except Exception:
            self._collection = None
            self._client = None

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> str:
        """Add a memory entry."""
        doc_id = str(uuid.uuid4())
        doc_metadata = (metadata or {}).copy()
        doc_metadata["text_preview"] = text[:200]

        if self._collection is not None:
            self._collection.add(
                ids=[doc_id],
                documents=[text],
                metadatas=[doc_metadata],
            )
        else:
            self._fallback_store.append(
                {"id": doc_id, "text": text, "metadata": doc_metadata}
            )
        return doc_id

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search semantic memories by vector similarity."""
        if self._collection is not None:
            results = self._collection.query(query_texts=[query], n_results=limit)
            ids = results.get("ids", [[]])[0]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]

            formatted = []
            for idx, doc_id in enumerate(ids):
                formatted.append(
                    {
                        "id": doc_id,
                        "text": documents[idx],
                        "metadata": metadatas[idx] if idx < len(metadatas) else {},
                    }
                )
            return formatted

        query_words = set(query.lower().split())
        scored = []
        for item in self._fallback_store:
            words = set(item["text"].lower().split())
            overlap = len(words & query_words)
            if overlap > 0:
                scored.append((overlap, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def get_all(self) -> list[dict[str, Any]]:
        """Get all stored semantic memories."""
        if self._collection is not None:
            data = self._collection.get(include=["documents", "metadatas"])
            ids = data.get("ids", [])
            documents = data.get("documents", [])
            metadatas = data.get("metadatas", [])
            return [
                {
                    "id": ids[i],
                    "text": documents[i],
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                }
                for i in range(len(ids))
            ]
        return self._fallback_store.copy()

    def delete(self, doc_id: str) -> None:
        """Delete a semantic memory."""
        if self._collection is not None:
            self._collection.delete(ids=[doc_id])
            return
        self._fallback_store = [e for e in self._fallback_store if e["id"] != doc_id]

    def clear(self) -> None:
        """Clear all semantic memories."""
        if self._collection is not None:
            existing = self._collection.get().get("ids", [])
            if existing:
                self._collection.delete(ids=existing)
        self._fallback_store.clear()

    def delete_matching(self, query: str) -> int:
        """Delete semantic memories matching query and return deleted count."""
        if not query:
            deleted = len(self.get_all())
            self.clear()
            return deleted

        q = query.lower()
        deleted = 0
        all_items = self.get_all()

        for memory in all_items:
            if q in memory["text"].lower():
                self.delete(memory["id"])
                deleted += 1

        return deleted

    def get_memory_data(self) -> dict[str, Any]:
        """Return serialized memory data."""
        if self._collection is not None:
            count = self._collection.count()
            backend = "chroma"
        else:
            count = len(self._fallback_store)
            backend = "fallback"

        return {
            "type": "semantic",
            "backend": backend,
            "persist_dir": self.persist_dir,
            "collection": self.collection_name,
            "embedding_model": self.embedding_model,
            "embedding_count": count,
        }
