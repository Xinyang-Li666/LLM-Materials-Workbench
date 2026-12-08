-- Execute with the trusted TiMem schema on the search path.
ALTER TABLE l2_session_memories
    ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending', 'authoritative', 'quarantined', 'discarded'));
