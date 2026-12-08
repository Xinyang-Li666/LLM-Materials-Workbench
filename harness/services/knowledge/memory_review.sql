-- Install in the bound scratch TiMem schema in one transaction.
CREATE TABLE review_batch (
    batch_id text PRIMARY KEY,
    project_id text NOT NULL,
    run_id text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (project_id, run_id)
);

CREATE TABLE review_item (
    item_id text PRIMARY KEY,
    batch_id text NOT NULL REFERENCES review_batch,
    l2_id text NOT NULL,
    l1_ids text[] NOT NULL,
    source_type text NOT NULL,
    rule_hit_json jsonb NOT NULL,
    snippet text NOT NULL,
    sha256 text NOT NULL,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'promoted', 'quarantined', 'discarded', 'invalidated')),
    decided_by text,
    decided_at timestamptz,
    note text,
    CHECK ((status = 'pending' AND decided_by IS NULL AND decided_at IS NULL AND note IS NULL)
        OR (status <> 'pending' AND decided_by IS NOT NULL AND decided_at IS NOT NULL))
);

-- Decided attempts survive a rollback. A restored pending L2 can be evaluated again.
CREATE UNIQUE INDEX review_item_current_l2 ON review_item(l2_id) WHERE status='pending';

CREATE TABLE review_decision (
    item_id text PRIMARY KEY REFERENCES review_item,
    before_value jsonb NOT NULL,
    after_value jsonb NOT NULL,
    decided_by text NOT NULL,
    decided_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP,
    note text
);

CREATE TABLE review_preview (
    token text PRIMARY KEY,
    project_id text NOT NULL,
    actor text NOT NULL,
    ownership_version bigint NOT NULL,
    action text NOT NULL,
    item_ids text[] NOT NULL,
    sha256 text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE FUNCTION reject_review_history_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Review history is append-only' USING ERRCODE = '55000';
END;
$$;

CREATE TRIGGER review_decision_immutable
BEFORE UPDATE OR DELETE ON review_decision
FOR EACH ROW EXECUTE FUNCTION reject_review_history_change();

CREATE TRIGGER review_decision_no_truncate
BEFORE TRUNCATE ON review_decision
FOR EACH STATEMENT EXECUTE FUNCTION reject_review_history_change();

CREATE TRIGGER review_item_no_delete
BEFORE DELETE ON review_item
FOR EACH ROW EXECUTE FUNCTION reject_review_history_change();

CREATE TRIGGER review_item_no_truncate
BEFORE TRUNCATE ON review_item
FOR EACH STATEMENT EXECUTE FUNCTION reject_review_history_change();

CREATE FUNCTION enforce_review_transition() RETURNS trigger
LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
BEGIN
    IF OLD.status = 'pending' AND NEW.status = 'pending'
        AND NEW.item_id <> OLD.item_id AND NEW.sha256 <> OLD.sha256
        AND NEW.batch_id = OLD.batch_id AND NEW.l2_id = OLD.l2_id
    THEN
        RETURN NEW;
    END IF;
    IF OLD.status <> 'pending' OR NEW.status = 'pending'
        OR (to_jsonb(NEW) - ARRAY['status', 'decided_by', 'decided_at', 'note'])
           IS DISTINCT FROM (to_jsonb(OLD) - ARRAY['status', 'decided_by', 'decided_at', 'note'])
        OR NOT EXISTS (
            SELECT 1 FROM review_decision
            WHERE item_id = OLD.item_id
              AND before_value->>'review_status' = OLD.status
              AND after_value->>'review_status' = NEW.status
              AND decided_by = NEW.decided_by AND decided_at = NEW.decided_at
              AND note IS NOT DISTINCT FROM NEW.note
        )
    THEN
        RAISE EXCEPTION 'Invalid or previously recorded review decision' USING ERRCODE = '55000';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER review_item_transition
BEFORE UPDATE ON review_item
FOR EACH ROW EXECUTE FUNCTION enforce_review_transition();
