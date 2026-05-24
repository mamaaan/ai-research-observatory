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

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_papers_source ON papers(source_id);
CREATE INDEX IF NOT EXISTS idx_papers_rating ON papers(rating DESC);
CREATE INDEX IF NOT EXISTS idx_papers_status ON papers(status);
CREATE INDEX IF NOT EXISTS idx_keywords_active ON keywords(active, weight DESC);
CREATE INDEX IF NOT EXISTS idx_sources_active ON sources(active, weight DESC);
CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_log(status);
CREATE INDEX IF NOT EXISTS idx_audit_type ON audit_log(change_type);
CREATE INDEX IF NOT EXISTS idx_feedback_paper ON feedback(paper_id);
