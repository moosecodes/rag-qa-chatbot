"""Durable limits, the budget's reservations, resumable upload jobs, request ids and the
readiness check (offline)."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from server.app import WebSettings, create_app
from server.jobs import INTERRUPTED, JobManager
from server.limits import BUDGET_BUSY, BUDGET_SPENT, DailyBudget, RateLimiter
from server.observability import JsonFormatter, new_request_id
from server.routes.chat import worst_case_tokens
from server.state import SCHEMA_VERSION, StateDB
from server.users import UserRegistry

from .conftest import FakeLLM, write_docx
from .test_server import ALICE, SECRET, login, upload

# ------------------------------------------------------------------ persistence

def test_rate_limits_survive_a_restart(tmp_path):
    path = tmp_path / "state.sqlite3"
    now = [1000.0]
    first = RateLimiter(2, 10, clock=lambda: now[0], db=StateDB(path), name="user")
    assert first.check("u").allowed and first.check("u").allowed
    restarted = RateLimiter(2, 10, clock=lambda: now[0], db=StateDB(path), name="user")
    assert not restarted.check("u").allowed  # the old process's hits still count
    other = RateLimiter(2, 10, clock=lambda: now[0], db=StateDB(path), name="demo")
    assert other.check("u").allowed  # limiters don't share buckets


def test_spend_survives_a_restart(tmp_path):
    path = tmp_path / "state.sqlite3"
    day = lambda: "2026-11-19"  # noqa: E731
    DailyBudget(0.01, 1.0, 2.0, today=day, db=StateDB(path)).record(5_000, 2_500)
    again = DailyBudget(0.01, 1.0, 2.0, today=day, db=StateDB(path))
    assert again.spent == pytest.approx(0.01)
    assert not again.check().allowed


def test_schema_is_versioned_and_reopening_is_harmless(tmp_path):
    path = tmp_path / "state.sqlite3"
    StateDB(path).close()
    StateDB(path).close()
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


# -------------------------------------------------------------- concurrency

def test_concurrent_hits_cannot_exceed_the_limit(tmp_path):
    """Two "processes" (separate connections to one file) and many threads at once."""
    path = tmp_path / "state.sqlite3"
    limiters = [RateLimiter(5, 100, db=StateDB(path), name="user") for _ in range(2)]
    with ThreadPoolExecutor(16) as pool:
        decisions = list(pool.map(lambda i: limiters[i % 2].check("same-user").allowed,
                                  range(40)))
    assert sum(decisions) == 5


def test_concurrent_reservations_cannot_overshoot_the_budget(tmp_path):
    """The bug this fixes: check-then-record let simultaneous questions all pass."""
    path = tmp_path / "state.sqlite3"
    day = lambda: "2026-11-19"  # noqa: E731
    budgets = [DailyBudget(1.0, 1.0, 1.0, today=day, db=StateDB(path)) for _ in range(2)]
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda i: budgets[i % 2].reserve(0.15), range(30)))
    granted = [rid for d, rid in results if d.allowed]
    assert len(granted) == 6  # 6 x 0.15 = 0.90; a 7th would pass 1.00
    for i, rid in enumerate(granted):  # every answer turned out to cost the worst case
        budgets[i % 2].settle(rid, 75_000, 75_000)
    assert budgets[0].spent == pytest.approx(0.90) and budgets[0].spent <= 1.0


def test_settle_charges_actual_cost_and_release_charges_nothing():
    b = DailyBudget(1.0, 1.0, 1.0, today=lambda: "2026-11-19")
    ok, rid = b.reserve(0.5)
    assert ok.allowed and b.reserved == pytest.approx(0.5)
    assert b.settle(rid, 1_000, 1_000) == pytest.approx(0.002)
    assert b.spent == pytest.approx(0.002) and b.reserved == 0
    ok, rid = b.reserve(0.5)
    b.release(rid)
    assert b.spent == pytest.approx(0.002) and b.reserved == 0


def test_busy_versus_spent_messages():
    b = DailyBudget(1.0, 1.0, 1.0, today=lambda: "2026-11-19")
    _, held = b.reserve(0.8)
    busy, _ = b.reserve(0.3)
    assert not busy.allowed and busy.reason == BUDGET_BUSY and busy.retry_after == 60
    b.settle(held, 1_000_000, 0)  # it cost 1.00 after all
    spent, _ = b.reserve(0.01)
    assert not spent.allowed and spent.reason == BUDGET_SPENT and spent.retry_after > 60


def test_unsettled_reservations_are_charged_in_full_after_the_ttl():
    """A process that died mid-answer may have spent the money: never forget it."""
    now = [1000.0]
    b = DailyBudget(1.0, 1.0, 1.0, today=lambda: "2026-11-19", clock=lambda: now[0],
                    reservation_ttl=600)
    b.reserve(0.4)
    now[0] += 601
    assert b.check().allowed
    assert b.spent == pytest.approx(0.4) and b.reserved == 0


def test_reservation_is_charged_to_the_day_it_was_made():
    day = ["2026-11-19"]
    b = DailyBudget(1.0, 1.0, 1.0, today=lambda: day[0])
    _, rid = b.reserve(0.2)
    day[0] = "2026-11-20"
    b.settle(rid, 100_000, 0)
    assert b.spent == 0  # the new day starts clean
    day[0] = "2026-11-19"
    assert b.spent == pytest.approx(0.1)


def test_worst_case_estimate_covers_a_full_answer(settings):
    s = settings.with_overrides(top_k=5, chunk_tokens=400, max_output_tokens=700)
    prompt, completion = worst_case_tokens(s, "q" * 300, [])
    assert prompt >= 5 * 400 and completion == 700
    p2, c2 = worst_case_tokens(s, "q", [{"role": "user", "content": "x" * 3000}] * 6)
    assert p2 > prompt and c2 > completion  # history + the condense call
    p3, c3 = worst_case_tokens(s.with_overrides(retrieval="hybrid_rerank"), "q", [])
    assert p3 > worst_case_tokens(s, "q", [])[0] and c3 > 700


# ------------------------------------------------------------------- web app

@pytest.fixture
def app_with_state(settings, tmp_path):
    def _make(llm=None, **web):
        llm = llm or FakeLLM()
        registry = UserRegistry(settings.with_overrides(docs_dir=tmp_path / "docs"), llm)
        w = WebSettings(**{"session_secret": SECRET, "google_client_id": "c",
                           "google_client_secret": "s", "public_url": "", "cors_origins": [],
                           "rate_per_minute": 100, "rate_per_day": 1000,
                           "daily_budget_usd": 10.0, "state_db": str(tmp_path / "s.sqlite3"),
                           **web})
        return TestClient(create_app(lambda: registry, w, serve_frontend=False)), registry
    return _make


def test_chat_settles_the_reservation_with_the_real_cost(app_with_state, sample_chunks):
    client, registry = app_with_state()
    with client:
        registry.get(ALICE).bot.store.index_chunks(sample_chunks, progress=None)
        login(client, ALICE)
        assert client.post("/api/chat", json={"message": "Personal Gateway?"}).status_code == 200
        budget = client.app.state.budget
        assert budget.reserved == 0
        assert budget.spent == pytest.approx(budget.cost(100, 20))  # FakeLLM's usage


def test_rate_limited_question_releases_its_reservation(app_with_state, sample_chunks):
    client, registry = app_with_state(rate_per_minute=1)
    with client:
        registry.get(ALICE).bot.store.index_chunks(sample_chunks, progress=None)
        login(client, ALICE)
        client.post("/api/chat", json={"message": "Personal Gateway?"})
        r = client.post("/api/chat", json={"message": "Personal Gateway?"})
        assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
        assert client.app.state.budget.reserved == 0


def test_rate_limit_persists_across_app_restarts(app_with_state, sample_chunks):
    client, registry = app_with_state(rate_per_minute=1)
    with client:
        registry.get(ALICE).bot.store.index_chunks(sample_chunks, progress=None)
        login(client, ALICE)
        assert client.post("/api/chat", json={"message": "Gateway?"}).status_code == 200
    client2, _ = app_with_state(rate_per_minute=1)  # same STATE_DB, new process state
    with client2:
        login(client2, ALICE)
        assert client2.post("/api/chat", json={"message": "Gateway?"}).status_code == 429


# --------------------------------------------------------------------- jobs

class _Library:
    """Stands in for DocumentLibrary.add: records calls, can crash on a chosen file."""
    def __init__(self, crash_on: str = ""):
        self.calls: list[str] = []
        self.crash_on = crash_on

    def add(self, name, data, on_file=None, on_embedded=None):
        from rag_chatbot.library import AddResult
        self.calls.append(name)
        if name == self.crash_on:
            raise SystemExit("worker killed")  # not an Exception: like a hard stop
        return [AddResult(name, "added", 1, 1)]


def _crashed_job(tmp_path, uploads, done_files=0, attempts=1):
    """A job row as a killed process leaves it: running, some files done, spool intact."""
    db = StateDB(tmp_path / "state.sqlite3")
    jm = JobManager(db=db)
    folder = jm.spool / "job1"
    folder.mkdir(parents=True)
    for i, (_, data) in enumerate(uploads):
        (folder / str(i)).write_bytes(data)
    files = [{"name": n, "state": "done" if i < done_files else "queued",
              "results": [{"name": n, "status": "added", "pages": 1, "chunks": 1,
                           "message": "", "from_zip": ""}] if i < done_files else []}
             for i, (n, _) in enumerate(uploads)]
    with db.tx() as c:
        c.execute("INSERT INTO jobs (id, owner, state, attempts, created, body) "
                  "VALUES ('job1', 'owner1', 'running', ?, ?, ?)",
                  (attempts, time.time(), json.dumps({"who": "", "files": files})))
    jm.shutdown()
    return tmp_path / "state.sqlite3"


def test_restart_resumes_an_interrupted_job_and_skips_finished_files(tmp_path):
    path = _crashed_job(tmp_path, [("a.pdf", b"A"), ("b.pdf", b"B"), ("c.pdf", b"C")],
                        done_files=1)
    lib = _Library()
    jm = JobManager(db=StateDB(path))
    assert jm.recover(lambda owner: lib) == 1
    job = jm.wait(jm.get("job1", "owner1"))
    assert job.state == "done" and lib.calls == ["b.pdf", "c.pdf"]
    assert [r["name"] for r in job.results] == ["a.pdf", "b.pdf", "c.pdf"]
    assert not (jm.spool / "job1").exists()  # spooled upload cleaned up
    assert jm.get("job1", "someone-else") is None  # still owner-only


def test_a_job_that_keeps_crashing_is_given_up_with_a_clear_error(tmp_path):
    path = _crashed_job(tmp_path, [("a.pdf", b"A")], attempts=3)
    lib = _Library()
    jm = JobManager(db=StateDB(path))
    assert jm.recover(lambda owner: lib) == 0
    job = jm.get("job1", "owner1")
    assert job.state == "done" and lib.calls == []
    assert job.results[0]["status"] == "error" and job.results[0]["message"] == INTERRUPTED


def test_attempts_are_counted_so_a_poison_upload_cannot_crash_loop(tmp_path):
    path = _crashed_job(tmp_path, [("a.pdf", b"A")], attempts=0)
    for expected in (1, 2, 3):  # each start resumes it, and each time the worker dies
        jm = JobManager(db=StateDB(path))
        jm._finish = lambda job: None  # type: ignore[method-assign]  # killed: no cleanup
        jm.recover(lambda owner: _Library(crash_on="a.pdf"))
        jm._pool.shutdown(wait=True)
        with StateDB(path).tx() as c:
            assert tuple(c.execute("SELECT attempts, state FROM jobs").fetchone()) == (expected,
                                                                               "running")
    jm = JobManager(db=StateDB(path))
    assert jm.recover(lambda owner: _Library()) == 0
    assert jm.get("job1", "owner1").results[0]["message"] == INTERRUPTED


def test_abandoned_spool_folders_are_removed(tmp_path):
    db = StateDB(tmp_path / "state.sqlite3")
    jm = JobManager(db=db)
    (jm.spool / "orphan").mkdir(parents=True)
    (jm.spool / "orphan" / "0").write_bytes(b"x")
    jm.recover(lambda owner: _Library())
    assert not (jm.spool / "orphan").exists()


def test_upload_survives_a_restart_end_to_end(app_with_state, tmp_path):
    """Kill the app while an upload waits to be indexed; the next start indexes it."""
    gate = threading.Event()

    class DyingLLM(FakeLLM):  # the first process is killed while embedding
        def embed(self, texts):
            assert gate.wait(10)
            raise RuntimeError("process killed")

    doc = write_docx(tmp_path / "g.docx",
                     [("Gateway", ["The Personal Gateway connects data to the cloud. " * 5])])
    client, _ = app_with_state(DyingLLM())
    with client:
        login(client, ALICE)
        r = client.post("/api/documents", files=[("files", ("g.docx", doc.read_bytes()))])
        assert r.status_code == 202
        job_id = r.json()["job"]["id"]
        # simulate the process dying: the worker never reports back
        first = client.app.state.ctx.jobs
        first._finish = lambda job: None  # type: ignore[method-assign]
        first._save = lambda job: None  # type: ignore[method-assign]
    gate.set()
    first._pool.shutdown(wait=True)
    with StateDB(tmp_path / "s.sqlite3").tx() as c:  # as the killed process left it
        assert c.execute("SELECT state FROM jobs WHERE id = ?", (job_id,)).fetchone()[0] \
            == "running"
    client2, registry2 = app_with_state()
    with client2:
        login(client2, ALICE)
        jm = client2.app.state.ctx.jobs
        job = jm.wait(jm.get(job_id, ALICE.id))
        assert job.results and job.results[0]["status"] in ("added", "replaced")
        names = [d["name"] for d in client2.get("/api/documents").json()["documents"]]
        assert names == ["g.docx"]


def test_uploads_still_work_with_persistent_jobs(app_with_state, tmp_path):
    client, _ = app_with_state()
    doc = write_docx(tmp_path / "h.docx", [("Gateway", ["Gateway text for testing. " * 6])])
    with client:
        login(client, ALICE)
        r = upload(client, [("files", ("h.docx", doc.read_bytes()))])
        assert r.json()["results"][0]["status"] == "added"
        assert not any((tmp_path / "uploads").glob("*/*"))  # spool emptied


# ------------------------------------------------------------ observability

def test_request_id_is_returned_and_unsafe_ids_are_replaced(app_with_state):
    client, _ = app_with_state()
    with client:
        r = client.get("/api/health", headers={"X-Request-ID": "abc12345-trace"})
        assert r.headers["x-request-id"] == "abc12345-trace"
        r = client.get("/api/health", headers={"X-Request-ID": "bad\nid with spaces"})
        assert r.headers["x-request-id"] != "bad\nid with spaces"
        assert len(r.headers["x-request-id"]) == 16
    assert new_request_id(None) != new_request_id(None)


def test_access_log_uses_route_templates_not_document_names(app_with_state, caplog):
    client, _ = app_with_state()
    with client, caplog.at_level(logging.INFO, logger="server.access"):
        login(client, ALICE)
        client.get("/api/documents/secret-salary-review.pdf/file")
    lines = [r.getMessage() for r in caplog.records if r.name == "server.access"]
    assert any("/api/documents/{name}/file" in m for m in lines)
    assert not any("secret-salary-review" in m for m in lines)


def test_json_log_lines_carry_the_request_id_and_fields():
    rec = logging.LogRecord("server", logging.INFO, __file__, 1, "chat answered", None, None)
    rec.request_id = "abcd1234"
    rec.fields = {"cost_usd": 0.0001, "msg": "cannot overwrite"}
    out = json.loads(JsonFormatter().format(rec))
    assert out["request_id"] == "abcd1234" and out["cost_usd"] == 0.0001
    assert out["msg"] == "chat answered" and out["level"] == "info"


def test_ready_reports_ok_and_fails_closed(app_with_state):
    client, _ = app_with_state()
    with client:
        r = client.get("/api/ready")
        assert r.status_code == 200
        assert r.json()["checks"] == {"state_db": "ok", "vector_store": "ok"}
        client.app.state.ctx.db.close()  # a dependency goes away
        r = client.get("/api/ready")
        assert r.status_code == 503 and r.json()["checks"]["state_db"] == "fail"
        assert "Error" not in r.text  # no internals


def test_worst_case_covers_the_split_call_and_one_rerank_per_search(settings):
    s = settings.with_overrides(top_k=5, chunk_tokens=400, max_output_tokens=700)
    single = worst_case_tokens(s, "What does the gateway do?", [])
    multi = worst_case_tokens(s, "What is LIAR, and which test compares classifiers?", [])
    assert multi[0] > single[0] and multi[1] > single[1]
    rr = s.with_overrides(retrieval="hybrid_rerank")
    assert (worst_case_tokens(rr, "What is LIAR, and which test?", [])[0]
            - worst_case_tokens(rr, "What is LIAR?", [])[0]) > 2 * (300 + 12 * 300)
    off = s.with_overrides(multi_query="off")
    assert worst_case_tokens(off, "What is LIAR, and which test?", [])[0] < multi[0]
