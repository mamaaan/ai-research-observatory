-- AI Research Observatory Database Schema
-- Tracks papers, sources, keywords, and autonomous changes with full audit trail

-- Sources table: Each source with rationale tracking
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL, -- arxiv, github, rss, substack, reddit, twitter
    weight REAL DEFAULT 1.0,
    added_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    added_reason TEXT,
    user_approved BOOLEAN DEFAULT TRUE,
    last_scraped TIMESTAMP,
    active BOOLEAN DEFAULT TRUE
);

-- Keywords table: Track search keywords with autonomous addition rationale
CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL UNIQUE,
    weight REAL DEFAULT 1.0,
    added_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    added_reason TEXT,
    trigger_paper_id INTEGER,
    user_approved BOOLEAN DEFAULT TRUE,
    active BOOLEAN DEFAULT TRUE,
    FOREIGN KEY (trigger_paper_id) REFERENCES papers(id)
);

-- Papers table: Core research papers
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT, -- arxiv ID, github SHA, etc
    title TEXT NOT NULL,
    generated_title TEXT, -- LLM-generated descriptive title
    authors TEXT,
    abstract TEXT,
    url TEXT NOT NULL UNIQUE,
    source_id INTEGER NOT NULL,
    published_date TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    rating REAL DEFAULT 0.0,
    status TEXT DEFAULT 'new', -- new, read, learning, implementing, tracking, ignored
    notes TEXT,
    summary TEXT, -- LLM-generated concise summary
    usefulness_score REAL DEFAULT 0.0, -- 0-1 how useful/promising
    application_domain TEXT, -- primary application domain
    relevance_tags TEXT, -- comma-separated tags from LLM
    -- HuggingFace specific
    hf_upvotes INTEGER DEFAULT 0,
    github_repo TEXT,
    project_page TEXT,
    organization TEXT,
    has_code INTEGER DEFAULT 0, -- 1 if github_repo exists
    -- Knowledge base enrichment
    technique_summary TEXT, -- what technique/method this introduces
    adoption_path TEXT, -- LLM-generated steps for an agent to adopt this
    agent_relevance_score REAL DEFAULT 0.0, -- 0-1 relevance for agent self-improvement
    FOREIGN KEY (source_id) REFERENCES sources(id)
);

-- Search queries log
CREATE TABLE IF NOT EXISTS search_queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_string TEXT NOT NULL,
    sources TEXT, -- comma-separated source IDs
    keywords TEXT,
    date_run TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    results_count INTEGER DEFAULT 0,
    depth TEXT DEFAULT 'medium' -- shallow, medium, deep
);

-- User feedback/ reviews
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL,
    rating INTEGER CHECK(rating >= 1 AND rating <= 5),
    notes TEXT,
    status TEXT, -- learn, implement, track, ignore
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (paper_id) REFERENCES papers(id)
);

-- Audit log: Full track of all autonomous changes with rationale
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    change_type TEXT NOT NULL, -- keyword_addition, source_addition, source_weight, keyword_weight
    old_value TEXT,
    new_value TEXT,
    trigger_paper_id INTEGER,
    llm_rationale TEXT,
    confidence REAL,
    status TEXT DEFAULT 'pending', -- pending, approved, rejected, superseded
    user_decision TEXT, -- reason if rejected
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    decided_at TIMESTAMP,
    FOREIGN KEY (trigger_paper_id) REFERENCES papers(id)
);

-- LLM quality comparison results
CREATE TABLE IF NOT EXISTS quality_comparisons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_description TEXT NOT NULL,
    ollama_result TEXT,
    ollama_model TEXT,
    claude_result TEXT,
    claude_model TEXT,
    quality_diff REAL, -- percentage improvement
    ollama_sufficient BOOLEAN,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Improvement runs: each `improve` cycle creates one row
CREATE TABLE IF NOT EXISTS improvement_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    benchmark_score_before REAL,
    benchmark_score_after REAL,
    accepted INTEGER DEFAULT 0,
    change_type TEXT, -- skill_edit, tool_add, model_routing, model_discovery
    target_file TEXT,
    trigger_paper_id INTEGER,
    escalated_to_claude INTEGER DEFAULT 0,
    notes TEXT,
    FOREIGN KEY (trigger_paper_id) REFERENCES papers(id)
);

-- Per-task results within a run
CREATE TABLE IF NOT EXISTS benchmark_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    task_name TEXT NOT NULL,
    task_type TEXT,
    success INTEGER DEFAULT 0,
    latency_ms INTEGER,
    tokens INTEGER,
    model TEXT,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES improvement_runs(id)
);

-- Each accepted skill/tool version, hash-addressed
CREATE TABLE IF NOT EXISTS skill_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_kind TEXT NOT NULL, -- skill, tool
    artifact_name TEXT NOT NULL,
    version_hash TEXT NOT NULL,
    content TEXT NOT NULL,
    parent_version_id INTEGER,
    trigger_paper_id INTEGER,
    benchmark_score REAL,
    accepted INTEGER DEFAULT 0,
    escalated_to_claude INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (parent_version_id) REFERENCES skill_versions(id),
    FOREIGN KEY (trigger_paper_id) REFERENCES papers(id)
);

-- Model routing decisions over time
CREATE TABLE IF NOT EXISTS model_routing_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type TEXT NOT NULL,
    old_model TEXT,
    new_model TEXT NOT NULL,
    rationale TEXT,
    benchmark_score_delta REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_papers_source ON papers(source_id);
CREATE INDEX IF NOT EXISTS idx_bench_run ON benchmark_results(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_started ON improvement_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_skill_versions_name ON skill_versions(artifact_name, accepted);
CREATE INDEX IF NOT EXISTS idx_papers_rating ON papers(rating DESC);
CREATE INDEX IF NOT EXISTS idx_papers_status ON papers(status);
CREATE INDEX IF NOT EXISTS idx_keywords_active ON keywords(active, weight DESC);
CREATE INDEX IF NOT EXISTS idx_sources_active ON sources(active, weight DESC);
CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_log(status);
CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_log(change_type);
CREATE INDEX IF NOT EXISTS idx_feedback_paper ON feedback(paper_id);
