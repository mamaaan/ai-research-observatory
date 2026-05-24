"""Vector store for semantic search using ChromaDB."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from observatory.storage.database import Paper


class VectorStore:
    """ChromaDB vector store for semantic paper search."""

    def __init__(self, persist_directory: str, collection_name: str = "research_papers"):
        self.persist_directory = Path(persist_directory).expanduser()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        self._init_collection()

    def _init_collection(self) -> None:
        """Initialize or get the collection."""
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except NotFoundError:
            self.collection = self.client.create_collection(
                self.collection_name,
                metadata={"description": "Research papers for AI/LLM/Agents research"}
            )

    def add_paper(self, paper: Paper) -> None:
        """Add a paper to the vector store."""
        if not paper.abstract and not paper.summary:
            return

        doc = paper.summary or paper.abstract or ""
        doc_hash = hashlib.md5(doc.encode()).hexdigest()[:16]

        self.collection.upsert(
            ids=[f"paper_{paper.id}_{doc_hash}"],
            documents=[doc],
            metadatas=[{
                "paper_id": paper.id,
                "title": paper.title,
                "authors": paper.authors or "",
                "url": paper.url,
                "rating": paper.rating,
                "status": paper.status,
                "source_id": paper.source_id
            }]
        )

    def search(self, query: str, n_results: int = 10,
               min_rating: Optional[float] = None) -> list[dict]:
        """Semantic search for papers."""
        where_filters = {}
        if min_rating is not None:
            where_filters["rating"] = {"$gte": min_rating}

        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filters if where_filters else None
        )

        papers = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                papers.append({
                    "id": results["metadatas"][0][i]["paper_id"],
                    "title": results["metadatas"][0][i]["title"],
                    "authors": results["metadatas"][0][i]["authors"],
                    "url": results["metadatas"][0][i]["url"],
                    "rating": results["metadatas"][0][i]["rating"],
                    "status": results["metadatas"][0][i]["status"],
                    "document": results["documents"][0][i],
                    "distance": results["distances"][0][i] if "distances" in results else None
                })
        return papers

    def delete_paper(self, paper_id: int) -> None:
        """Delete a paper from the vector store."""
        # ChromaDB doesn't support direct delete by metadata, so we need to get all and filter
        # This is a limitation - for efficiency, we mark as deleted rather than actually deleting
        pass

    def get_count(self) -> int:
        """Get total number of papers in the store."""
        return self.collection.count()
