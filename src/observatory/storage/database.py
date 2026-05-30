"""Database models and connection management."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml
from pydantic import BaseModel


class SourceConfig(BaseModel):
    """Configuration for a data source."""
    url: str
    name: str
    source_type: str
    category: Optional[str] = None
    reason: str = ""
    active: bool = True


class KeywordConfig(BaseModel):
    """Configuration for a search keyword."""
    term: str
    domain: str = "ai"
    reason: str = ""
    active: bool = True


class LLMConfig(BaseModel):
    """LLM provider configuration."""
    provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "qwen2.5-coder-fast:latest"
    ollama_models: list[str] = ["qwen2.5-coder-fast:latest", "devstral-fast:latest", "qwq:32b"]
    ollama_timeout: int = 120
    claude_enabled: bool = True
    claude_model: str = "claude-sonnet-4-20250514"
    quality_threshold: float = 0.30
    auto_approve_above: float = 0.80


class StorageConfig(BaseModel):
    """Storage configuration."""
    database_path: str = "~/Library/Application Support/ai-research-observatory/observatory.db"
    vector_store_path: str = "~/Library/Application Support/ai-research-observatory/chroma"
    chroma_collection: str = "research_papers"


class SearchConfig(BaseModel):
    """Search configuration."""
    default_depth: str = "medium"
    shallow_limit: int = 10
    medium_limit: int = 30
    deep_limit: int = 100
    rate_limit_seconds: int = 3


class SelfImprovementConfig(BaseModel):
    """Self-improvement settings."""
    keyword_extraction_threshold: float = 4.0
    min_keyword_confidence: float = 0.7
    auto_source_discover: bool = True
    require_approval: bool = True


class ObservatoryConfig(BaseModel):
    """Main configuration."""
    sources: list[SourceConfig] = []
    keywords: list[KeywordConfig] = []
    llm: LLMConfig = field(default_factory=LLMConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    self_improvement: SelfImprovementConfig = field(default_factory=SelfImprovementConfig)


@dataclass
class Source:
    """Source database model."""
    id: Optional[int] = None
    url: str = ""
    name: str = ""
    source_type: str = ""
    weight: float = 1.0
    added_date: Optional[datetime] = None
    added_reason: str = ""
    user_approved: bool = True
    last_scraped: Optional[datetime] = None
    active: bool = True


@dataclass
class Keyword:
    """Keyword database model."""
    id: Optional[int] = None
    term: str = ""
    weight: float = 1.0
    added_date: Optional[datetime] = None
    added_reason: str = ""
    trigger_paper_id: Optional[int] = None
    user_approved: bool = True
    active: bool = True


@dataclass
class Paper:
    """Paper database model."""
    id: Optional[int] = None
    external_id: Optional[str] = None
    title: str = ""
    generated_title: Optional[str] = None
    authors: Optional[str] = None
    abstract: Optional[str] = None
    url: str = ""
    source_id: int = 0
    published_date: Optional[datetime] = None
    created_at: Optional[datetime] = None
    rating: float = 0.0
    status: str = "new"
    notes: Optional[str] = None
    summary: Optional[str] = None
    usefulness_score: float = 0.0
    application_domain: Optional[str] = None
    relevance_tags: Optional[str] = None
    # HuggingFace specific
    hf_upvotes: int = 0
    github_repo: Optional[str] = None
    project_page: Optional[str] = None
    organization: Optional[str] = None
    has_code: int = 0
    # Knowledge base enrichment
    technique_summary: Optional[str] = None
    adoption_path: Optional[str] = None
    agent_relevance_score: float = 0.0


@dataclass
class Feedback:
    """Feedback database model."""
    id: Optional[int] = None
    paper_id: int = 0
    rating: int = 0
    notes: Optional[str] = None
    status: Optional[str] = None
    created_at: Optional[datetime] = None


@dataclass
class AuditLog:
    """Audit log entry model."""
    id: Optional[int] = None
    change_type: str = ""
    old_value: Optional[str] = None
    new_value: str = ""
    trigger_paper_id: Optional[int] = None
    llm_rationale: str = ""
    confidence: float = 0.0
    status: str = "pending"
    user_decision: Optional[str] = None
    created_at: Optional[datetime] = None
    decided_at: Optional[datetime] = None


class Database:
    """SQLite database manager with audit tracking."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize database schema from schema.sql."""
        # First run migrations
        self._migrate_schema()
        # Find schema relative to source file, not database location
        schema_path = Path(__file__).parent.parent.parent.parent / "schema.sql"
        if not schema_path.exists():
            # Fallback: inline minimal schema
            schema_sql = self._get_inline_schema()
        else:
            schema_sql = schema_path.read_text()
        with self._conn() as conn:
            conn.executescript(schema_sql)
            conn.commit()

    def _get_inline_schema(self) -> str:
        """Minimal inline schema if file not found."""
        return """CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY, url TEXT, name TEXT, source_type TEXT,
            weight REAL DEFAULT 1.0, added_date TEXT, added_reason TEXT,
            user_approved INTEGER DEFAULT 1, last_scraped TEXT, active INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS keywords (
            id INTEGER PRIMARY KEY, term TEXT UNIQUE, weight REAL DEFAULT 1.0,
            added_date TEXT, added_reason TEXT, trigger_paper_id INTEGER,
            user_approved INTEGER DEFAULT 1, active INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS papers (
            id INTEGER PRIMARY KEY, external_id TEXT, title TEXT, authors TEXT,
            abstract TEXT, url TEXT UNIQUE, source_id INTEGER, published_date TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP, rating REAL DEFAULT 0.0,
            status TEXT DEFAULT 'new', notes TEXT, summary TEXT, relevance_tags TEXT);
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY, paper_id INTEGER, rating INTEGER CHECK(rating>=1 AND rating<=5),
            notes TEXT, status TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY, change_type TEXT, old_value TEXT, new_value TEXT,
            trigger_paper_id INTEGER, llm_rationale TEXT, confidence REAL,
            status TEXT DEFAULT 'pending', user_decision TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            decided_at TEXT);"""

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Get database connection context manager."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _migrate_schema(self) -> None:
        """Add new columns to existing databases without breaking them."""
        migrations = [
            "ALTER TABLE papers ADD COLUMN usefulness_score REAL DEFAULT 0.0",
            "ALTER TABLE papers ADD COLUMN application_domain TEXT",
            "ALTER TABLE papers ADD COLUMN generated_title TEXT",
            "ALTER TABLE papers ADD COLUMN hf_upvotes INTEGER DEFAULT 0",
            "ALTER TABLE papers ADD COLUMN github_repo TEXT",
            "ALTER TABLE papers ADD COLUMN project_page TEXT",
            "ALTER TABLE papers ADD COLUMN organization TEXT",
            "ALTER TABLE papers ADD COLUMN has_code INTEGER DEFAULT 0",
            "ALTER TABLE papers ADD COLUMN technique_summary TEXT",
            "ALTER TABLE papers ADD COLUMN adoption_path TEXT",
            "ALTER TABLE papers ADD COLUMN agent_relevance_score REAL DEFAULT 0.0",
        ]
        if not self.db_path.exists():
            return
        conn = sqlite3.connect(str(self.db_path))
        try:
            for sql in migrations:
                try:
                    conn.execute(sql)
                except sqlite3.OperationalError:
                    pass  # column already exists
            conn.commit()
        finally:
            conn.close()

    def add_or_update_source(self, url: str, name: str, source_type: str, reason: str = "") -> int:
        """Get existing source or create new one."""
        with self._conn() as conn:
            row = conn.execute("SELECT id FROM sources WHERE url = ?", (url,)).fetchone()
            if row:
                return row["id"]
            cursor = conn.execute(
                "INSERT INTO sources (url, name, source_type, added_reason) VALUES (?, ?, ?, ?)",
                (url, name, source_type, reason)
            )
            conn.commit()
            return cursor.lastrowid

    # Source operations
    def add_source(self, source: Source) -> int:
        """Add a new source to the database."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO sources (url, name, source_type, weight, added_reason, user_approved, active)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (source.url, source.name, source.source_type, source.weight,
                 source.added_reason, source.user_approved, source.active)
            )
            conn.commit()
            return cursor.lastrowid

    def get_sources(self, active_only: bool = True) -> list[Source]:
        """Get all sources."""
        query = "SELECT * FROM sources"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY weight DESC"

        with self._conn() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_source(row) for row in rows]

    def _row_to_source(self, row: sqlite3.Row) -> Source:
        return Source(
            id=row["id"],
            url=row["url"],
            name=row["name"],
            source_type=row["source_type"],
            weight=row["weight"],
            added_date=datetime.fromisoformat(row["added_date"]) if row["added_date"] else None,
            added_reason=row["added_reason"] or "",
            user_approved=bool(row["user_approved"]),
            last_scraped=datetime.fromisoformat(row["last_scraped"]) if row["last_scraped"] else None,
            active=bool(row["active"])
        )

    # Keyword operations
    def add_keyword(self, keyword: Keyword) -> int:
        """Add a new keyword."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO keywords (term, weight, added_reason, trigger_paper_id, user_approved, active)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (keyword.term, keyword.weight, keyword.added_reason,
                 keyword.trigger_paper_id, keyword.user_approved, keyword.active)
            )
            conn.commit()
            return cursor.lastrowid

    def get_keywords(self, active_only: bool = True) -> list[Keyword]:
        """Get all keywords."""
        query = "SELECT * FROM keywords"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY weight DESC"

        with self._conn() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_keyword(row) for row in rows]

    def _row_to_keyword(self, row: sqlite3.Row) -> Keyword:
        return Keyword(
            id=row["id"],
            term=row["term"],
            weight=row["weight"],
            added_date=datetime.fromisoformat(row["added_date"]) if row["added_date"] else None,
            added_reason=row["added_reason"] or "",
            trigger_paper_id=row["trigger_paper_id"],
            user_approved=bool(row["user_approved"]),
            active=bool(row["active"])
        )

    # Paper operations
    def add_paper(self, paper: Paper) -> int:
        """Add a new paper."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO papers (external_id, title, generated_title, authors, abstract, url, source_id,
                   published_date, rating, status, notes, summary, usefulness_score, application_domain, relevance_tags,
                   hf_upvotes, github_repo, project_page, organization, has_code, technique_summary, adoption_path, agent_relevance_score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (paper.external_id, paper.title, paper.generated_title, paper.authors, paper.abstract, paper.url,
                 paper.source_id, paper.published_date, paper.rating, paper.status,
                 paper.notes, paper.summary, paper.usefulness_score, paper.application_domain, paper.relevance_tags,
                 paper.hf_upvotes, paper.github_repo, paper.project_page, paper.organization, paper.has_code,
                 paper.technique_summary, paper.adoption_path, paper.agent_relevance_score)
            )
            conn.commit()
            return cursor.lastrowid

    def update_paper_enhanced(self, paper_id: int, generated_title: str = None, summary: str = None,
                               usefulness_score: float = None, application_domain: str = None,
                               technique_summary: str = None, adoption_path: str = None,
                               agent_relevance_score: float = None) -> None:
        """Update LLM-generated fields for a paper."""
        with self._conn() as conn:
            if generated_title:
                conn.execute("UPDATE papers SET generated_title = ? WHERE id = ?", (generated_title, paper_id))
            if summary:
                conn.execute("UPDATE papers SET summary = ? WHERE id = ?", (summary, paper_id))
            if usefulness_score is not None:
                conn.execute("UPDATE papers SET usefulness_score = ? WHERE id = ?", (usefulness_score, paper_id))
            if application_domain:
                conn.execute("UPDATE papers SET application_domain = ? WHERE id = ?", (application_domain, paper_id))
            if technique_summary:
                conn.execute("UPDATE papers SET technique_summary = ? WHERE id = ?", (technique_summary, paper_id))
            if adoption_path:
                conn.execute("UPDATE papers SET adoption_path = ? WHERE id = ?", (adoption_path, paper_id))
            if agent_relevance_score is not None:
                conn.execute("UPDATE papers SET agent_relevance_score = ? WHERE id = ?", (agent_relevance_score, paper_id))
            conn.commit()

    def get_paper_by_url(self, url: str) -> Optional[Paper]:
        """Get paper by URL (for dedup)."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM papers WHERE url = ?", (url,)).fetchone()
            return self._row_to_paper(row) if row else None

    def get_papers(self, limit: int = 50, status: Optional[str] = None,
                   min_rating: float = 0.0, order_by: str = "published_date") -> list[Paper]:
        """Get papers with optional filtering."""
        allowed_order = {"published_date", "hf_upvotes", "agent_relevance_score", "rating", "created_at"}
        if order_by not in allowed_order:
            order_by = "published_date"
        query = "SELECT * FROM papers WHERE 1=1"
        params = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if min_rating > 0:
            query += " AND rating >= ?"
            params.append(min_rating)
        query += f" ORDER BY {order_by} DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_paper(row) for row in rows]

    def _row_to_paper(self, row: sqlite3.Row) -> Paper:
        keys = row.keys()
        def col(name, default=None):
            return row[name] if name in keys else default
        return Paper(
            id=row["id"],
            external_id=row["external_id"],
            title=row["title"],
            generated_title=row["generated_title"],
            authors=row["authors"],
            abstract=row["abstract"],
            url=row["url"],
            source_id=row["source_id"],
            published_date=datetime.fromisoformat(row["published_date"]) if row["published_date"] else None,
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            rating=row["rating"],
            status=row["status"],
            notes=row["notes"],
            summary=row["summary"],
            usefulness_score=col("usefulness_score", 0.0),
            application_domain=col("application_domain"),
            relevance_tags=col("relevance_tags"),
            hf_upvotes=col("hf_upvotes", 0) or 0,
            github_repo=col("github_repo"),
            project_page=col("project_page"),
            organization=col("organization"),
            has_code=col("has_code", 0) or 0,
            technique_summary=col("technique_summary"),
            adoption_path=col("adoption_path"),
            agent_relevance_score=col("agent_relevance_score", 0.0) or 0.0,
        )

    def update_paper_rating(self, paper_id: int, rating: float, notes: Optional[str] = None) -> None:
        """Update paper rating."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE papers SET rating = ?, notes = ? WHERE id = ?",
                (rating, notes, paper_id)
            )
            conn.commit()

    # Audit log operations
    def add_audit_entry(self, entry: AuditLog) -> int:
        """Add an audit log entry."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO audit_log (change_type, old_value, new_value, trigger_paper_id,
                   llm_rationale, confidence, status, user_decision)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (entry.change_type, entry.old_value, entry.new_value, entry.trigger_paper_id,
                 entry.llm_rationale, entry.confidence, entry.status, entry.user_decision)
            )
            conn.commit()
            return cursor.lastrowid

    def get_pending_changes(self) -> list[AuditLog]:
        """Get all pending changes."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE status = 'pending' ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_audit(row) for row in rows]

    def get_audit_log(self, change_type: Optional[str] = None,
                      since: Optional[datetime] = None, limit: int = 100) -> list[AuditLog]:
        """Get audit log entries."""
        query = "SELECT * FROM audit_log WHERE 1=1"
        params = []
        if change_type:
            query += " AND change_type = ?"
            params.append(change_type)
        if since:
            query += " AND created_at >= ?"
            params.append(since.isoformat())
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_audit(row) for row in rows]

    def update_audit_status(self, audit_id: int, status: str, user_decision: Optional[str] = None) -> None:
        """Update audit entry status (approve/reject)."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE audit_log SET status = ?, user_decision = ?, decided_at = ? WHERE id = ?",
                (status, user_decision, datetime.now().isoformat(), audit_id)
            )
            conn.commit()

    def _row_to_audit(self, row: sqlite3.Row) -> AuditLog:
        return AuditLog(
            id=row["id"],
            change_type=row["change_type"],
            old_value=row["old_value"],
            new_value=row["new_value"],
            trigger_paper_id=row["trigger_paper_id"],
            llm_rationale=row["llm_rationale"] or "",
            confidence=row["confidence"],
            status=row["status"],
            user_decision=row["user_decision"],
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            decided_at=datetime.fromisoformat(row["decided_at"]) if row["decided_at"] else None
        )

    # Feedback operations
    def add_feedback(self, feedback: Feedback) -> int:
        """Add user feedback."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO feedback (paper_id, rating, notes, status)
                   VALUES (?, ?, ?, ?)""",
                (feedback.paper_id, feedback.rating, feedback.notes, feedback.status)
            )
            conn.commit()
            return cursor.lastrowid

    def get_high_rated_papers(self, min_rating: float = 4.0) -> list[Paper]:
        """Get papers above rating threshold for self-improvement."""
        return self.get_papers(min_rating=min_rating)

    # ---------- Improvement-loop operations ----------

    def start_improvement_run(self, change_type: str, target_file: Optional[str] = None,
                              trigger_paper_id: Optional[int] = None) -> int:
        """Open a new improvement_runs row, return its id."""
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO improvement_runs (change_type, target_file, trigger_paper_id)
                   VALUES (?, ?, ?)""",
                (change_type, target_file, trigger_paper_id)
            )
            conn.commit()
            return cursor.lastrowid

    def complete_improvement_run(self, run_id: int, score_before: float, score_after: float,
                                  accepted: bool, escalated: bool = False, notes: str = "") -> None:
        with self._conn() as conn:
            conn.execute(
                """UPDATE improvement_runs
                   SET completed_at = CURRENT_TIMESTAMP,
                       benchmark_score_before = ?,
                       benchmark_score_after = ?,
                       accepted = ?,
                       escalated_to_claude = ?,
                       notes = ?
                   WHERE id = ?""",
                (score_before, score_after, int(accepted), int(escalated), notes, run_id)
            )
            conn.commit()

    def record_benchmark_result(self, run_id: int, task_name: str, success: bool,
                                 latency_ms: int, model: str, task_type: Optional[str] = None,
                                 tokens: int = 0, error: Optional[str] = None) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO benchmark_results
                   (run_id, task_name, task_type, success, latency_ms, tokens, model, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, task_name, task_type, int(success), latency_ms, tokens, model, error)
            )
            conn.commit()

    def record_skill_version(self, artifact_kind: str, artifact_name: str, version_hash: str,
                              content: str, parent_version_id: Optional[int] = None,
                              trigger_paper_id: Optional[int] = None,
                              benchmark_score: Optional[float] = None,
                              accepted: bool = False, escalated: bool = False) -> int:
        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO skill_versions
                   (artifact_kind, artifact_name, version_hash, content,
                    parent_version_id, trigger_paper_id, benchmark_score,
                    accepted, escalated_to_claude)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (artifact_kind, artifact_name, version_hash, content,
                 parent_version_id, trigger_paper_id, benchmark_score,
                 int(accepted), int(escalated))
            )
            conn.commit()
            return cursor.lastrowid

    def skill_version_exists(self, artifact_name: str, version_hash: str) -> bool:
        """Idempotency check - has this exact content already been seen?"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id FROM skill_versions WHERE artifact_name = ? AND version_hash = ?",
                (artifact_name, version_hash)
            ).fetchone()
            return row is not None

    def record_routing_change(self, task_type: str, old_model: Optional[str], new_model: str,
                               rationale: str, score_delta: float = 0.0) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO model_routing_history
                   (task_type, old_model, new_model, rationale, benchmark_score_delta)
                   VALUES (?, ?, ?, ?, ?)""",
                (task_type, old_model, new_model, rationale, score_delta)
            )
            conn.commit()

    def get_recent_runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM improvement_runs ORDER BY started_at DESC LIMIT ?",
                (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_model_stats(self) -> list[dict]:
        """Per-(model, task_type) success rate + median latency."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT model, task_type,
                          COUNT(*) AS runs,
                          AVG(success) AS success_rate,
                          AVG(latency_ms) AS avg_latency_ms
                   FROM benchmark_results
                   WHERE model IS NOT NULL
                   GROUP BY model, task_type"""
            ).fetchall()
            return [dict(r) for r in rows]


def load_config(config_dir: Optional[Path] = None) -> ObservatoryConfig:
    """Load configuration from YAML files."""
    if config_dir is None:
        # Navigate from storage/database.py to project root /configs
        config_dir = Path(__file__).parent.parent.parent.parent / "configs"

    default_path = config_dir / "default.yaml"
    user_path = config_dir / "user.yaml"

    # Load default
    with open(default_path) as f:
        config_data = yaml.safe_load(f)

    # Merge user overrides
    if user_path.exists():
        with open(user_path) as f:
            user_data = yaml.safe_load(f)
            if user_data:
                _deep_merge(config_data, user_data)

    return ObservatoryConfig(**config_data)


def _deep_merge(base: dict, override: dict) -> None:
    """Deep merge override into base dict."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
