-- Install once, transactionally, in the selected scratch TiMem schema.
CREATE TABLE memory_snapshot (
    project_id text NOT NULL,
    epoch bigint NOT NULL,
    snapshot_id text NOT NULL UNIQUE,
    state jsonb NOT NULL,
    PRIMARY KEY (project_id, epoch)
);
CREATE TABLE memory_journal (
    project_id text NOT NULL,
    epoch bigint NOT NULL,
    op text NOT NULL,
    target text NOT NULL,
    before_hash text NOT NULL,
    after_hash text NOT NULL,
    ts timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (project_id, epoch),
    FOREIGN KEY (project_id, epoch) REFERENCES memory_snapshot
);
CREATE TABLE memory_tag (
    project_id text NOT NULL,
    tag text NOT NULL,
    epoch bigint NOT NULL,
    PRIMARY KEY (project_id, tag),
    FOREIGN KEY (project_id, epoch) REFERENCES memory_snapshot
);
CREATE TABLE memory_projection (
    project_id text PRIMARY KEY,
    epoch bigint NOT NULL,
    remove_ids text[] NOT NULL,
    FOREIGN KEY (project_id, epoch) REFERENCES memory_snapshot
);
-- Desktop confirmations and their durable projection receipts.
CREATE TABLE IF NOT EXISTS rollback_request (
    project_id text NOT NULL,
    operation_id uuid NOT NULL,
    ownership_version bigint NOT NULL CHECK (ownership_version BETWEEN 1 AND 9007199254740991),
    actor text NOT NULL CHECK (actor <> ''),
    expected_head bigint NOT NULL CHECK (expected_head > 0),
    target_epoch bigint NOT NULL CHECK (target_epoch > 0),
    target_snapshot_id text NOT NULL REFERENCES memory_snapshot(snapshot_id),
    result_epoch bigint NOT NULL,
    projection_complete boolean NOT NULL,
    PRIMARY KEY (project_id, operation_id),
    FOREIGN KEY (project_id, expected_head) REFERENCES memory_snapshot,
    FOREIGN KEY (project_id, target_epoch) REFERENCES memory_snapshot,
    FOREIGN KEY (project_id, result_epoch) REFERENCES memory_snapshot
);
CREATE UNIQUE INDEX IF NOT EXISTS rollback_request_pending_result
    ON rollback_request(project_id, result_epoch) WHERE NOT projection_complete;

CREATE FUNCTION memory_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Memory history is append-only';
END;
$$;
CREATE TRIGGER memory_journal_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON memory_journal
FOR EACH STATEMENT EXECUTE FUNCTION memory_immutable();
CREATE TRIGGER memory_snapshot_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON memory_snapshot
FOR EACH STATEMENT EXECUTE FUNCTION memory_immutable();
CREATE TRIGGER memory_tag_immutable BEFORE UPDATE OR DELETE OR TRUNCATE ON memory_tag
FOR EACH STATEMENT EXECUTE FUNCTION memory_immutable();

CREATE FUNCTION memory_rows(p text) RETURNS jsonb LANGUAGE sql STABLE SET search_path FROM CURRENT AS $$
    WITH cores AS (SELECT * FROM core_memories WHERE project_id=p AND level='L2')
    SELECT jsonb_build_object(
        'core', COALESCE((SELECT jsonb_agg(to_jsonb(c) ORDER BY id) FROM cores c), '[]'),
        'l2', COALESCE((SELECT jsonb_agg(to_jsonb(l) ORDER BY memory_id)
                FROM l2_session_memories l JOIN cores c ON c.id=l.memory_id), '[]'),
        'links', COALESCE((SELECT jsonb_agg(to_jsonb(r) ORDER BY parent_id, child_id)
                FROM memory_child_relations r JOIN cores c ON c.id=r.parent_id), '[]'))
$$;

CREATE FUNCTION memory_checkpoint(p text, operation text, subject text, prior jsonb,
                                  desired jsonb, removals text[], project_vectors boolean)
RETURNS bigint LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    seq bigint;
BEGIN
    SELECT COALESCE(max(epoch),0)+1 INTO seq FROM memory_snapshot WHERE project_id=p;
    INSERT INTO memory_snapshot VALUES (p, seq, gen_random_uuid()::text, desired);
    INSERT INTO memory_journal(project_id,epoch,op,target,before_hash,after_hash)
    VALUES (p, seq, operation, subject,
            encode(sha256(convert_to(prior::text,'UTF8')),'hex'),
            encode(sha256(convert_to(desired::text,'UTF8')),'hex'));
    IF project_vectors THEN
        INSERT INTO memory_projection VALUES (p, seq, removals);
    END IF;
    RETURN seq;
END;
$$;

-- Ordinary TiMem/P2 SQL batches also checkpoint at commit. The first deferred
-- row sees the final batch state. Other rows then see the identical snapshot.
CREATE FUNCTION memory_capture_native() RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
DECLARE
    p text;
    rid text;
    rec jsonb;
    prior jsonb;
    desired jsonb;
    retained jsonb;
    removed text[];
    operation text;
BEGIN
    IF current_setting('workbench.memory_managed', true) = 'on' THEN RETURN NULL; END IF;
    rec := CASE WHEN TG_OP='DELETE' THEN to_jsonb(OLD) ELSE to_jsonb(NEW) END;
    IF TG_TABLE_NAME='core_memories' THEN
        IF rec->>'level'<>'L2' THEN RETURN NULL; END IF;
        p := rec->>'project_id';
        rid := rec->>'id';
    ELSE
        rid := COALESCE(rec->>'memory_id', rec->>'parent_id');
        SELECT project_id INTO p FROM core_memories WHERE id=rid AND level='L2';
    END IF;
    IF p IS NULL THEN RETURN NULL; END IF;
    PERFORM pg_advisory_xact_lock(hashtextextended(current_schema() || '/' || p, 0));
    SELECT state INTO prior FROM memory_snapshot WHERE project_id=p ORDER BY epoch DESC LIMIT 1;
    IF prior IS NULL THEN RETURN NULL; END IF;
    desired := memory_rows(p);
    IF desired = prior - ARRAY['collection','points'] THEN RETURN NULL; END IF;
    IF EXISTS (SELECT FROM memory_projection WHERE project_id=p) THEN
        RAISE EXCEPTION 'Memory vector projection pending for project %', p;
    END IF;

    -- A SQL-only change supplies no replacement embedding for edited text.
    SELECT COALESCE(jsonb_agg(v ORDER BY v->>'id') FILTER (WHERE keep), '[]'),
           COALESCE(array_agg(v->>'id') FILTER (WHERE NOT keep), '{}')
    INTO retained, removed FROM (
        SELECT v, EXISTS (
            SELECT FROM jsonb_array_elements(prior->'core') a
            JOIN jsonb_array_elements(desired->'core') b ON a->>'id'=b->>'id'
            WHERE a->>'id'=v->>'id' AND (a->'content',a->'title') IS NOT DISTINCT FROM
                                         (b->'content',b->'title')
        ) AS keep FROM jsonb_array_elements(prior->'points') v
    ) candidates;
    IF EXISTS (SELECT FROM jsonb_array_elements(desired->'l2') n
                WHERE n->>'status'='authoritative' AND NOT EXISTS
                  (SELECT FROM jsonb_array_elements(prior->'l2') o
                   WHERE o->>'memory_id'=n->>'memory_id' AND o->>'status'='authoritative')) THEN
        operation := 'promote';
    ELSIF TG_OP='DELETE' OR rec->>'status' IN ('archived','quarantined','discarded') THEN
        operation := 'archive';
    ELSE
        operation := 'summarize';
    END IF;
    desired := desired || jsonb_build_object('collection',p,'points',retained);
    PERFORM memory_checkpoint(p,
        COALESCE(NULLIF(current_setting('workbench.review_action',true),''), operation),
        COALESCE(NULLIF(current_setting('workbench.review_target',true),''), rid),
        prior, desired, removed, cardinality(removed)>0);
    RETURN NULL;
END;
$$;
CREATE CONSTRAINT TRIGGER memory_capture_core AFTER INSERT OR UPDATE OR DELETE ON core_memories
DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION memory_capture_native();
CREATE CONSTRAINT TRIGGER memory_capture_l2 AFTER INSERT OR UPDATE OR DELETE ON l2_session_memories
DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION memory_capture_native();
CREATE CONSTRAINT TRIGGER memory_capture_links AFTER INSERT OR UPDATE OR DELETE ON memory_child_relations
DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION memory_capture_native();
