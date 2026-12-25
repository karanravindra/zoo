"""Tests for the Tagger API on a small synthetic dataset, with Ollama replaced by a fake. They never touch real data.

  uv run --group tagger pytest projects/tagger/tests
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

import decide
import embedders
import httpx
import projection
import server
import store
from config import EmbedConfig
from data import load_source

N = 120
DS = "toy"


def fake_answers(alpha: bool, questions: dict) -> dict:
    """What d3 would say if it were never wrong: alpha documents are good, beta ones are not."""
    out = {}
    for name, q in questions.items():
        if q["type"] == "noul":
            out[name] = {"type": "noul", "noul": 0.9 if alpha else 0.1}
        elif q["type"] == "choice":
            out[name] = {"type": "choice", "choice": "a" if alpha else "b", "confidence": 0.8}
        else:
            out[name] = {"type": "score", "score": 2.0 if alpha else 0.5}
    return out


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    out = tmp_path / DS
    out.mkdir()
    rng = np.random.default_rng(0)
    group = np.arange(N) % 2  # two clusters: "alpha" documents and "beta" documents
    X = rng.normal(size=(N, 8)).astype(np.float32) * 0.3
    X[:, 0] += np.where(group == 0, 2.0, -2.0)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    values = [f"{'alpha' if g == 0 else 'beta'} document number {i}" for i, g in enumerate(group)]
    pl.DataFrame({"id": range(N), "value": values, "source": "toy", "rating": group + 3}).write_parquet(out / "items.parquet")
    (out / "meta.json").write_text(json.dumps({"modality": "text", "source": ["toy"], "column": "text"}))
    np.save(out / "emb-fake.npy", X)
    np.save(projection.umap_path(DS, "fake", 30, 0.1, 0), X[:, :2])  # so no UMAP is fitted
    monkeypatch.setattr(projection, "umap_fit", lambda X, *a, **k: X[:, :2])

    monkeypatch.setattr(decide, "ask", lambda client, model, state, questions, images=None: fake_answers("alpha" in state, questions))
    monkeypatch.setattr(
        decide, "list_models", lambda: {"available": True, "host": "fake", "models": [{"name": "fake", "size": 1, "decision": True, "vision": False}]}
    )
    server._datasets.clear()
    decide._job = None
    return TestClient(server.app)


def ds(path: str = "") -> str:
    return f"/api/datasets/{DS}{path}"


def test_dataset_and_points(client):
    assert client.get("/api/datasets").json() == [{"name": DS, "modality": "text", "models": ["fake"]}]
    meta = client.get(ds()).json()
    assert meta["n"] == N
    assert {c["key"] for c in meta["columns"]} == {"rating", "source", "tag"}
    pts = client.get(ds("/points")).json()
    assert len(pts["x"]) == N == len(pts["y"])
    assert len(client.get(ds("/points?view=pca")).json()["x"]) == N
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/nope").status_code == 404


def test_the_newest_embedding_comes_first(client):
    older = store.dataset_dir(DS) / "emb-fake.npy"
    newer = store.dataset_dir(DS) / "emb-aaa.npy"  # sorts first by name, but is the one made last
    np.save(newer, np.load(older))
    os.utime(older, (1_000_000, 1_000_000))
    assert client.get(ds()).json()["models"] == ["aaa", "fake"]
    assert client.get("/api/datasets").json()[0]["models"] == ["aaa", "fake"]


def test_columns(client):
    rating = client.get(ds("/column?key=rating")).json()
    assert rating["categories"] == ["3", "4"] and rating["counts"] == [N // 2, N // 2]
    tag = client.get(ds("/column?key=tag")).json()
    assert tag["categories"] == ["untagged"]
    assert client.get(ds("/column?key=missing")).status_code == 404


def test_tags_round_trip(client):
    assert client.post(ds("/tags"), json={"ids": [0, 1, 2], "tag": "x", "op": "add"}).json() == [{"tag": "x", "count": 3}]
    client.post(ds("/tags"), json={"ids": [2], "tag": "y", "op": "add"})
    assert client.get(ds("/tags/x/ids")).json() == [0, 1, 2]
    assert client.get(ds("/column?key=tag")).json()["categories"][0] == "untagged"
    items = {i["id"]: i for i in client.post(ds("/items"), json={"ids": [2, 3]}).json()}
    assert items[2]["tags"] == ["x", "y"] and items[3]["tags"] == []
    client.post(ds("/tags"), json={"ids": [0, 1], "tag": "x", "op": "remove"})
    assert client.get(ds("/tags")).json() == [{"tag": "x", "count": 1}, {"tag": "y", "count": 1}]
    assert pl.read_parquet(store.dataset_dir(DS) / "tags.parquet").height == 2  # saved
    assert client.post(ds("/tags"), json={"ids": [N], "tag": "x", "op": "add"}).status_code == 400
    assert client.post(ds("/tags"), json={"ids": [1], "tag": " ", "op": "add"}).status_code == 400


def test_similar_and_zoom(client):
    near = client.post(ds("/similar"), json={"ids": [0, 2, 4], "k": 5}).json()
    assert all(i % 2 == 0 for i in near["ids"]) and not {0, 2, 4} & set(near["ids"])  # the same cluster, not the selection
    assert client.post(ds("/zoom"), json={"ids": list(range(20))}).json()["ids"] == list(range(20))
    assert client.post(ds("/zoom"), json={"ids": [0, 1]}).status_code == 400


def test_zoom_takes_the_layout_settings(client, monkeypatch):
    """Each layout is fit with the method and UMAP settings it was asked for, and says what it used."""
    seen = []

    def fit(X, n_neighbors=30, min_dist=0.1, seed=0):
        seen.append((len(X), n_neighbors, min_dist, seed))
        return X[:, :2]

    monkeypatch.setattr(projection, "umap_fit", fit)
    ids = list(range(40))
    default = client.post(ds("/zoom"), json={"ids": ids}).json()
    assert (default["method"], default["n_neighbors"], default["min_dist"], default["seed"]) == ("umap", 30, 0.1, 0)
    custom = client.post(ds("/zoom"), json={"ids": ids, "n_neighbors": 8, "min_dist": 0.5, "seed": 3, "model": "fake"}).json()
    assert seen == [(40, 30, 0.1, 0), (40, 8, 0.5, 3)] and custom["model"] == "fake"
    small = client.post(ds("/zoom"), json={"ids": list(range(16)), "n_neighbors": 100}).json()
    assert small["n_neighbors"] == 15  # clamped to the item count, and reported as such
    dup = client.post(ds("/zoom"), json={"ids": ids + ids}).json()
    assert dup["ids"] == ids  # an item is laid out once

    pca = client.post(ds("/zoom"), json={"ids": ids, "method": "pca"}).json()
    assert pca["method"] == "pca" and pca["n_neighbors"] is None and len(pca["x"]) == 40 == len(pca["y"])
    assert len(seen) == 4  # PCA did not call UMAP
    for bad in ({"n_neighbors": 1}, {"min_dist": 1.5}, {"method": "tsne"}, {"seed": -1}):
        assert client.post(ds("/zoom"), json={"ids": ids, **bad}).status_code == 422
    assert client.post(ds("/zoom"), json={"ids": [0, N + 5] + ids}).status_code == 400


def test_probe_loop(client):
    client.post(ds("/tags"), json={"ids": list(range(0, 20, 2)), "tag": "alpha", "op": "add"})
    client.post(ds("/tags"), json={"ids": list(range(1, 20, 2)), "tag": "beta", "op": "add"})
    client.put(ds("/tasks/kind"), json={"classes": ["alpha", "beta"]})
    assert client.get(ds("/tasks")).json()["tasks"] == {"kind": ["alpha", "beta"]}
    res = client.post(ds("/probe/train"), json={"task": "kind"}).json()
    assert res["n"] == 20 and res["accuracy"] == 1.0 and res["unlabeled"] == N - 20
    assert {r["predicted"] for r in res["predicted_unlabeled"]} == {"alpha", "beta"}
    pred = client.get(ds("/column?key=prediction:kind")).json()
    assert pred["categories"] == ["alpha", "beta"] or pred["categories"] == ["beta", "alpha"]
    unc = client.post(ds("/probe/select"), json={"task": "kind", "mode": "uncertain", "n": 5}).json()
    assert len(unc) == 5 and all(i >= 20 for i in unc)
    conf = client.post(ds("/probe/select"), json={"task": "kind", "mode": "class", "cls": "alpha", "min_conf": 0.5, "n": 10}).json()
    assert conf and all(i % 2 == 0 and i >= 20 for i in conf)
    acc = client.post(ds("/probe/accept"), json={"task": "kind", "ids": conf}).json()
    assert acc["tagged"] == len(conf)
    assert client.post(ds("/probe/train"), json={"task": "nope"}).status_code == 404


def test_a_tour_layout_gives_the_top_components(client):
    ids = list(range(40))
    tour = client.post(ds("/zoom"), json={"ids": ids, "method": "tour"}).json()
    pcs = np.array(tour["pcs"])
    assert pcs.shape == (8, 40) and tour["method"] == "tour" and tour["n_neighbors"] is None
    assert tour["x"] == tour["pcs"][0] and tour["y"] == tour["pcs"][1]  # it starts on PC1 x PC2
    variance = pcs.var(axis=1)
    assert (variance[:-1] >= variance[1:] - 1e-6).all()  # largest first
    assert client.post(ds("/zoom"), json={"ids": ids, "method": "pca"}).json()["pcs"] is None
    np.save(store.dataset_dir(DS) / "emb-five.npy", np.load(store.dataset_dir(DS) / "emb-fake.npy")[:, :5])
    five = client.post(ds("/zoom"), json={"ids": ids, "method": "tour", "model": "five"}).json()
    assert len(five["pcs"]) == 4  # an even number, so the cycle closes


def test_a_umap_of_the_whole_dataset_is_cached_and_only_a_subsets_is_bounded(client, monkeypatch):
    fits = []

    def fit(X, n_neighbors=30, min_dist=0.1, seed=0):
        fits.append(len(X))
        return X[:, :2]

    monkeypatch.setattr(projection, "umap_fit", fit)
    monkeypatch.setattr(server, "MAX_SUBSET_UMAP", 50)
    everything = {"ids": list(range(N)), "seed": 7}
    first = client.post(ds("/zoom"), json=everything).json()
    again = client.post(ds("/zoom"), json=everything).json()
    assert fits == [N] and first["x"] == again["x"] and len(first["x"]) == N
    assert client.post(ds("/zoom"), json={"ids": list(range(60))}).status_code == 400
    for method in ("pca", "tour"):  # cheap, so not bounded
        assert client.post(ds("/zoom"), json={"ids": list(range(60)), "method": method}).status_code == 200


def test_predictions_show_on_items(client):
    client.post(ds("/tags"), json={"ids": list(range(0, 20, 2)), "tag": "alpha", "op": "add"})
    client.post(ds("/tags"), json={"ids": list(range(1, 20, 2)), "tag": "beta", "op": "add"})
    client.put(ds("/tasks/kind"), json={"classes": ["alpha", "beta"]})
    assert client.post(ds("/items"), json={"ids": [30]}).json()[0]["predictions"] == {}
    client.post(ds("/probe/train"), json={"task": "kind"})
    items = client.post(ds("/items"), json={"ids": [30, 31]}).json()
    assert [i["predictions"]["kind"]["label"] for i in items] == ["alpha", "beta"]
    assert all(0.5 < i["predictions"]["kind"]["conf"] <= 1 for i in items)
    assert client.get(ds("/item/31")).json()["predictions"]["kind"]["label"] == "beta"


def test_probes_report_the_labels_now_and_keep_the_trained_result(client):
    np.save(store.dataset_dir(DS) / "emb-other.npy", np.load(store.dataset_dir(DS) / "emb-fake.npy"))
    client.post(ds("/tags"), json={"ids": [0, 2, 4, 6], "tag": "alpha", "op": "add"})
    client.post(ds("/tags"), json={"ids": [1, 3, 5, 6], "tag": "beta", "op": "add"})
    client.put(ds("/tasks/kind"), json={"classes": ["alpha", "beta"]})
    before = client.get(ds("/probes?model=fake")).json()
    assert before["labels"]["kind"] == {"counts": {"alpha": 3, "beta": 3}, "unlabeled": N - 6, "conflicts": 1}
    assert before["results"] == {}
    trained = client.post(ds("/probe/train"), json={"task": "kind", "model": "fake"}).json()
    client.post(ds("/tags"), json={"ids": [8], "tag": "alpha", "op": "add"})
    after = client.get(ds("/probes?model=fake")).json()
    assert after["labels"]["kind"]["counts"]["alpha"] == 4  # counted now
    assert after["results"]["kind"] == trained and trained["n"] == 6  # as it was trained
    assert client.get(ds("/probes?model=other")).json()["results"] == {}  # a result belongs to its embedding
    client.put(ds("/tasks/kind"), json={"classes": ["beta", "alpha"]})
    assert client.get(ds("/probes?model=fake")).json()["results"] == {}  # re-saving a task drops its probe
    client.delete(ds("/tasks/kind"))
    assert client.get(ds("/probes?model=fake")).json() == {"labels": {}, "results": {}}


QUESTIONS = {
    "good": {"type": "noul", "instructions": "Is it an alpha document?", "criteria": {}},
    "kind": {"type": "choice", "instructions": "Which kind?", "criteria": {"a": "alpha", "b": "beta"}},
    "level": {"type": "score", "instructions": "How alpha?", "criteria": ["not", "somewhat", "very"]},
}


def wait_for_job(client):
    for _ in range(100):
        job = client.get("/api/jobs/current").json()
        if job and job["state"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


def test_decision_validation(client):
    bad = [
        {},
        {"q": {"type": "noul", "instructions": ""}},
        {"q": {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}},
        {"q": {"type": "score", "instructions": "x", "criteria": ["one"]}},
        {"q": {"type": "other", "instructions": "x"}},
        {"bad name": {"type": "noul", "instructions": "x"}},
    ]
    for questions in bad:
        assert client.put(ds("/decisions/d"), json={"questions": questions}).status_code == 400, questions
    assert client.put(ds("/decisions/1bad"), json={"questions": QUESTIONS}).status_code == 400


def test_decision_run_and_use(client):
    assert client.put(ds("/decisions/quality"), json={"questions": QUESTIONS}).json()["n_scored"] == 0
    run = {"model": "fake", "target": "ids", "ids": list(range(10)), "max_chars": 500}
    assert client.post(ds("/decisions/quality/run"), json={**run, "model": "nope"}).status_code == 400
    assert client.post(ds("/decisions/quality/run"), json=run).json()["total"] == 10
    job = wait_for_job(client)
    assert job["state"] == "done" and job["done"] == 10 and job["failed"] == 0

    d = client.get(ds("/decisions")).json()[0]
    assert d["n_scored"] == 10 and d["models"] == ["fake"]
    assert {c["key"] for c in d["columns"]} == {"quality.good", "quality.kind", "quality.kind.conf", "quality.level"}
    assert "quality.good" in {c["key"] for c in client.get(ds()).json()["columns"]}

    # Running the same items again does nothing. A sample is drawn from the items not scored yet, so the same request
    # (same seed) can be repeated and each time adds n new ones.
    assert client.post(ds("/decisions/quality/run"), json=run).status_code == 400
    sample = {**run, "target": "sample", "n": 30}
    assert client.post(ds("/decisions/quality/run"), json=sample).json()["total"] == 30
    wait_for_job(client)
    assert client.post(ds("/decisions/quality/run"), json=sample).json()["total"] == 30
    wait_for_job(client)
    scored_n = 10 + 30 + 30
    assert client.get(ds("/decisions")).json()[0]["n_scored"] == scored_n

    col = client.get(ds("/column?key=quality.good")).json()
    assert col["kind"] == "number" and col["min"] == pytest.approx(0.1) and col["max"] == pytest.approx(0.9)
    assert set(client.get(ds("/column?key=quality.kind")).json()["categories"]) == {"a", "b", "(missing)"}  # unscored items
    item = client.post(ds("/items"), json={"ids": [0]}).json()[0]
    assert item["scores"]["quality.good"] == pytest.approx(0.9) and item["scores"]["quality.kind"] == "a"

    stats = {s["question"]: s for s in client.get(ds("/decisions/quality/summary")).json()}
    assert stats["good"]["type"] == "noul" and sum(b["count"] for b in stats["good"]["bars"]) == scored_n
    assert {b["label"] for b in stats["kind"]["bars"]} == {"a", "b"}

    sel = client.post(ds("/decisions/select"), json={"column": "quality.good", "min": 0.5}).json()
    assert sel["total"] == len(sel["ids"]) and all(i % 2 == 0 for i in sel["ids"])
    top = client.post(ds("/decisions/select"), json={"column": "quality.good", "top": 3}).json()
    assert len(top["ids"]) == 3 and top["total"] == scored_n
    among = client.post(ds("/decisions/select"), json={"column": "quality.kind", "equals": "b", "among": [0, 1, 2, 3]}).json()
    assert among["ids"] == [1, 3]

    # Agreement with the tags: alpha documents are the high scores, so a clean split.
    scored = [i for i in range(N) if i in set(client.post(ds("/decisions/select"), json={"column": "quality.good"}).json()["ids"])]
    client.post(ds("/tags"), json={"ids": [i for i in scored if i % 2 == 0], "tag": "yes", "op": "add"})
    client.post(ds("/tags"), json={"ids": [i for i in scored if i % 2 == 1], "tag": "no", "op": "add"})
    ev = client.post(ds("/decisions/evaluate"), json={"column": "quality.good", "positive": "yes", "negative": "no"}).json()
    assert ev["auc"] == 1.0 and ev["positives"] + ev["negatives"] == scored_n
    assert client.post(ds("/decisions/evaluate"), json={"column": "quality.good", "positive": "yes", "negative": "zzz"}).status_code == 400


def test_decision_edit_rules(client):
    client.put(ds("/decisions/quality"), json={"questions": QUESTIONS})
    client.post(ds("/decisions/quality/run"), json={"model": "fake", "target": "ids", "ids": [0, 1]})
    wait_for_job(client)
    changed = {**QUESTIONS, "good": {**QUESTIONS["good"], "instructions": "Something else?"}}
    assert client.put(ds("/decisions/quality"), json={"questions": changed}).status_code == 409  # results would go stale
    assert client.put(ds("/decisions/quality"), json={"questions": QUESTIONS}).status_code == 200  # unchanged is fine
    client.delete(ds("/decisions/quality/results"))
    assert client.put(ds("/decisions/quality"), json={"questions": changed}).status_code == 200
    assert client.delete(ds("/decisions/quality")).status_code == 200
    assert client.get(ds("/decisions")).json() == []


def test_run_can_be_cancelled_and_failures_stop_it(client, monkeypatch):
    client.put(ds("/decisions/quality"), json={"questions": QUESTIONS})

    def slow(client_, model, state, questions, images=None):
        time.sleep(0.05)
        return fake_answers(True, questions)

    monkeypatch.setattr(decide, "ask", slow)
    job = client.post(ds("/decisions/quality/run"), json={"model": "fake", "target": "all"}).json()
    assert client.post(ds("/decisions/quality/run"), json={"model": "fake", "target": "all"}).status_code == 409  # one at a time
    # while it runs, its decision can be neither cleared, deleted nor re-worded (the run would write orphaned columns)
    other = {"x": {"type": "noul", "instructions": "Something else?", "criteria": {}}}
    assert client.delete(ds("/decisions/quality/results")).status_code == 409
    assert client.delete(ds("/decisions/quality")).status_code == 409
    assert client.put(ds("/decisions/quality"), json={"questions": other}).status_code == 409
    assert client.put(ds("/decisions/quality"), json={"questions": QUESTIONS}).status_code == 200  # unchanged is fine
    time.sleep(0.2)
    client.post(f"/api/jobs/{job['id']}/cancel")
    final = wait_for_job(client)
    assert final["state"] == "cancelled" and 0 < final["done"] < N

    def broken(*a, **k):
        raise RuntimeError("ollama 500: boom")

    monkeypatch.setattr(decide, "ask", broken)
    client.delete(ds("/decisions/quality/results"))
    client.post(ds("/decisions/quality/run"), json={"model": "fake", "target": "all"})
    final = wait_for_job(client)
    assert final["state"] == "error" and final["failed"] == 5 and "boom" in final["error"]


# --- the Ollama text embedder ------------------------------------------------------------------------------------------


def fake_ollama(seen: list, status: int = 200):
    """An Ollama server whose `/api/embed` returns a 3-d vector per input, unnormalized, from the text's length."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": "nope"})
        return httpx.Response(200, json={"embeddings": [[float(len(t)), 3.0, 0.0] for t in body["input"]]})

    return httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))


def test_ollama_embedder_batches_prefixes_and_normalizes():
    seen: list = []
    emb = embedders.OllamaTextEmbedder("m:1", "task: clustering | query: ", fake_ollama(seen))
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    X = emb.embed(texts, batch_size=2)
    assert X.shape == (5, 3) and X.dtype == np.float32
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-6)
    prefix_len = len("task: clustering | query: ")
    # row i keeps its own text: the first component is its (prefixed) length over the norm, so the order is preserved
    assert np.all(np.argsort(-X[:, 0] / X[:, 1]) == [4, 3, 2, 1, 0])
    assert seen[0]["model"] == "m:1" and seen[0]["input"] == ["task: clustering | query: warm-up"]
    assert [len(b["input"]) for b in seen[1:]] == [2, 2, 1]  # batches of 2
    assert all(t.startswith("task: clustering | query: ") for b in seen for t in b["input"])
    assert X[0, 0] * np.linalg.norm([prefix_len + 1, 3.0]) == pytest.approx(prefix_len + 1, rel=1e-5)


def test_ollama_embedder_says_what_to_do_when_the_model_is_missing():
    with pytest.raises(RuntimeError, match="ollama pull m:1"):
        embedders.OllamaTextEmbedder("m:1", "", fake_ollama([], status=404))
    with pytest.raises(RuntimeError, match="ollama 500"):
        embedders.OllamaTextEmbedder("m:1", "", fake_ollama([], status=500))


def test_ollama_models_are_picked_by_key(monkeypatch):
    monkeypatch.setattr(embedders, "OllamaTextEmbedder", lambda tag, prefix: (tag, prefix))
    assert embedders.DEFAULTS["text"] == "embeddinggemma-2"
    assert embedders.make_embedder("text", "") == ("embeddinggemma-2", ("embeddinggemma-2:270m", "task: clustering | query: "))
    assert embedders.make_embedder("text", "ollama:nomic-embed-text") == ("ollama:nomic-embed-text", ("nomic-embed-text", ""))
    assert store.slug("ollama:nomic-embed-text") == "ollama-nomic-embed-text"


def test_chat_conversations_become_one_text_each(tmp_path):
    """A column of messages (as in WildChat) is flattened, the other scalar columns are kept, and `--limit` samples
    conversations before they are flattened."""
    chats = [
        {"conversation": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                          {"role": "user", "content": "bye"}], "language": "English"},
        {"conversation": [{"role": "assistant", "content": "unprompted"}, {"role": "user", "content": "oh"}],
         "language": "French"},
        {"conversation": [{"role": "user", "content": None}], "language": "German"},
    ]  # fmt: skip
    path = tmp_path / "chats.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in chats))

    def load(**kw):
        return load_source(EmbedConfig(name="c", source=(str(path),), modality="text", column="conversation", **kw), tmp_path)

    first = load(turns="first")
    assert first["value"].to_list() == ["hi", "oh", ""]
    assert first["language"].to_list() == ["English", "French", "German"]
    whole = load(turns="all")["value"].to_list()
    assert whole[0] == "user: hi\n\nassistant: hello\n\nuser: bye"
    assert whole[1] == "assistant: unprompted\n\nuser: oh"
    assert whole[2] == "user: "
    assert len(load(turns="first", limit=2)) == 2

    plain = tmp_path / "plain.jsonl"  # a text column is untouched by `turns`
    plain.write_text(json.dumps({"text": "just text"}))
    cfg = EmbedConfig(name="p", source=(str(plain),), modality="text", column="text", turns="first")
    assert load_source(cfg, tmp_path)["value"].to_list() == ["just text"]


def test_hf_images_keep_their_bytes_and_class_labels_show_names(tmp_path):
    """A parquet folder of a Hugging Face image dataset: JPEG/PNG bytes are written as they are, other formats become
    PNG, and class labels (integers, -1 = none) turn into their names."""
    import io

    from datasets import ClassLabel, Dataset, Features, Image, Value
    from PIL import Image as PILImage

    def encode(fmt: str, mode: str = "RGB") -> bytes:
        buf = io.BytesIO()
        PILImage.new(mode, (16, 16), 128).save(buf, format=fmt)
        return buf.getvalue()

    raw = [encode("JPEG"), encode("PNG"), encode("BMP"), encode("JPEG", "L")]
    features = Features({"image": Image(), "style": ClassLabel(names=["baroque", "cubism"]), "year": ClassLabel(names=["old"]),
                         "decade": Value("int64")})  # fmt: skip
    ds = Dataset.from_dict({"image": [{"bytes": b, "path": None} for b in raw], "style": [1, 0, 1, 0], "year": [0, -1, 0, 0],
                            "decade": [0, 1, -1, 0]}, features=features)  # fmt: skip
    (tmp_path / "art" / "data").mkdir(parents=True)
    ds.to_parquet(tmp_path / "art" / "data" / "train-00000-of-00001.parquet")
    (tmp_path / "art" / "labels.json").write_text(json.dumps({"decade": ["1800s", "1900s"]}))  # shards carry no names

    cfg = EmbedConfig(name="art", source=(str(tmp_path / "art"),), modality="image", column="image")
    items = load_source(cfg, tmp_path / "out")
    paths = [Path(p) for p in items["value"]]
    assert [p.suffix for p in paths] == [".jpg", ".png", ".png", ".jpg"]
    assert paths[0].read_bytes() == raw[0] and paths[1].read_bytes() == raw[1]  # untouched
    assert PILImage.open(paths[2]).format == "PNG"  # the BMP was converted
    assert items["style"].to_list() == ["cubism", "baroque", "cubism", "baroque"]
    assert items["year"].to_list() == ["old", None, "old", "old"]
    assert items["decade"].to_list() == ["1800s", "1900s", None, "1800s"]  # from labels.json
    assert load_source(cfg, tmp_path / "out")["value"].to_list() == items["value"].to_list()  # a second run reuses the files
    assert len(load_source(EmbedConfig(name="art", source=cfg.source, modality="image", column="image", limit=2), tmp_path / "out2")) == 2


@pytest.fixture
def image_client(tmp_path, monkeypatch):
    """A dataset of 6 pictures (five readable ones, one corrupt file), and two models: one that sees and one that does not."""
    from PIL import Image

    monkeypatch.setattr(store, "ROOT", tmp_path)
    out = tmp_path / "pics"
    (out / "images").mkdir(parents=True)
    paths = []
    for i in range(6):
        path = out / "images" / f"{i}.{'png' if i == 1 else 'jpg'}"
        if i == 4:
            path.write_bytes(b"not an image")
        else:
            Image.new("RGB", (300, 200), (40 * i, 90, 160)).save(path)
        paths.append(str(path))
    pl.DataFrame({"id": range(6), "value": paths, "source": "pics"}).write_parquet(out / "items.parquet")
    (out / "meta.json").write_text(json.dumps({"modality": "image", "source": ["pics"], "column": "image"}))
    np.save(out / "emb-fake.npy", np.random.default_rng(0).normal(size=(6, 4)).astype(np.float32))

    calls = []

    def see(client_, model, state, questions, images=None):
        calls.append({"model": model, "state": state, "images": images})
        return fake_answers(True, questions)

    monkeypatch.setattr(decide, "ask", see)
    models = [{"name": "see", "size": 1, "decision": True, "vision": True}, {"name": "blind", "size": 1, "decision": True, "vision": False}]
    monkeypatch.setattr(decide, "list_models", lambda: {"available": True, "host": "fake", "models": models})
    server._datasets.clear()
    decide._job = None
    api = TestClient(server.app)
    api.calls = calls
    return api


def test_image_decisions_send_a_small_jpeg_and_survive_a_bad_file(image_client):
    import base64
    import io

    from PIL import Image

    api, url = image_client, "/api/datasets/pics"
    assert api.put(f"{url}/decisions/look", json={"questions": QUESTIONS}).status_code == 200
    blind = api.post(f"{url}/decisions/look/run", json={"model": "blind", "target": "all"})
    assert blind.status_code == 400 and "cannot read images" in blind.json()["detail"]
    assert api.calls == []

    job = api.post(f"{url}/decisions/look/run", json={"model": "see", "target": "all", "max_side": 128}).json()
    assert job["modality"] == "image" and job["max_side"] == 128
    final = wait_for_job(api)
    # the corrupt file is one failed item, not the end of the run
    assert final["state"] == "done" and final["done"] == 6 and final["failed"] == 1 and "item 4" in final["error"]
    assert len(api.calls) == 5
    for call in api.calls:
        assert call["state"] == decide.IMAGE_STATE  # nothing about the item but the picture
        assert len(call["images"]) == 1
        sent = Image.open(io.BytesIO(base64.b64decode(call["images"][0])))
        assert sent.format == "JPEG" and sent.size == (128, 85)  # 300x200 shrunk to a longer side of 128
    scored = pl.read_parquet(store.dataset_dir("pics") / "decisions" / "look.parquet")
    assert scored["id"].to_list() == [0, 1, 2, 3, 5]
    assert api.get("/api/ollama/models").status_code == 200

    # a picture smaller than the limit is not enlarged
    assert Image.open(io.BytesIO(base64.b64decode(decide.encode_image(store.load_items("pics")["value"][0], 2048)))).size == (300, 200)


def test_captions_make_a_second_embedding_beside_the_image_one(tmp_path, monkeypatch):
    """`embed --caption` keeps the image embedding and adds one whose similarity is part pictures, part captions; all
    splits are read with `--split all`; and each half is only computed when it is missing."""
    import io

    import cli
    from datasets import Dataset, Features, Image, Value
    from PIL import Image as PILImage

    monkeypatch.setattr(store, "ROOT", tmp_path)

    def shard(name: str, tag: str, n: int):
        def png(i):
            buf = io.BytesIO()
            PILImage.new("RGB", (16, 16), 20 * i).save(buf, format="PNG")
            return {"bytes": buf.getvalue(), "path": None}

        feats = Features({"image": Image(), "c0": Value("string"), "c1": Value("string")})
        rows = {"image": [png(i) for i in range(n)], "c0": [f"{tag} {i} first" for i in range(n)], "c1": [f"{tag} {i} second" for i in range(n)]}
        Dataset.from_dict(rows, features=feats).to_parquet(tmp_path / "src" / "data" / name)

    (tmp_path / "src" / "data").mkdir(parents=True)
    shard("train-00000-of-00001.parquet", "tr", 4)
    shard("test-00000-of-00001.parquet", "te", 2)

    calls = []

    class Fake:
        def __init__(self, dim, kind):
            self.dim, self.kind = dim, kind

        def embed(self, values, batch_size=64, num_workers=0):
            calls.append((self.kind, list(values)))
            X = np.random.default_rng(self.dim).normal(size=(len(values), self.dim)).astype(np.float32)
            return X / np.linalg.norm(X, axis=1, keepdims=True)

    monkeypatch.setattr(cli, "make_embedder", lambda modality, model: ("fake", Fake(4 if modality == "image" else 3, modality)))
    cfg = EmbedConfig(name="art", source=(str(tmp_path / "src"),), modality="image", column="image", split="all", caption=("c0", "c1"), caption_weight=0.25)
    cli.embed(cfg)

    key = store.slug(embedders.resolve("image", "")[0])
    X, both = np.load(store.dataset_dir("art") / f"emb-{key}.npy"), np.load(store.dataset_dir("art") / f"emb-{key}-caption.npy")
    assert X.shape == (6, 4) and both.shape == (6, 7)  # train and test joined
    assert np.allclose(np.linalg.norm(both, axis=1), 1, atol=1e-5)
    T = both[:, 4:] / np.sqrt(0.25)
    assert np.allclose(both[:, :4], np.sqrt(0.75) * X)
    assert np.allclose(both @ both.T, 0.75 * X @ X.T + 0.25 * T @ T.T, atol=1e-5)  # similarity = a blend of the two
    assert calls[1] == ("text", ["tr 0 first\ntr 0 second", "tr 1 first\ntr 1 second", "tr 2 first\ntr 2 second", "tr 3 first\ntr 3 second",
                                 "te 0 first\nte 0 second", "te 1 first\nte 1 second"])  # a line per caption  # fmt: skip

    (store.dataset_dir("art") / f"emb-{key}-caption.npy").unlink()  # only the missing half is redone
    cli.embed(cfg)
    assert [kind for kind, _ in calls] == ["image", "text", "text"]
    cli.embed(cfg)  # nothing is missing
    assert len(calls) == 3

    with pytest.raises(SystemExit):
        cli.embed(EmbedConfig(name="t", source=("x.jsonl",), modality="text", caption=("c0",)))
    with pytest.raises(SystemExit):
        cli.with_captions(X, X, 1.5)


def test_columns_that_sources_hold_differently_are_not_merged(tmp_path):
    pl.DataFrame({"text": ["a", "b"], "age": ["20-29", "30-39"], "gender": ["Male", "Female"], "n": [1, 2]}).write_parquet(tmp_path / "fair.parquet")
    pl.DataFrame({"text": ["c", "d"], "age": [31, 64], "gender": ["Male", "Female"], "n": pl.Series([3, 4], dtype=pl.Int32)}).write_parquet(tmp_path / "utk.parquet")
    cfg = EmbedConfig(name="f", source=(str(tmp_path / "fair.parquet"), str(tmp_path / "utk.parquet")), modality="text", column="text")
    items = load_source(cfg, tmp_path)
    assert "age" not in items.columns  # a bucket and an integer age are different things
    # prefixed with the source's name, as the `source` column has it (a file's keeps its extension)
    assert items["fair.parquet_age"].to_list() == ["20-29", "30-39", None, None]
    assert items["utk.parquet_age"].to_list() == [None, None, 31, 64]
    assert items["source"].unique(maintain_order=True).to_list() == ["fair.parquet", "utk.parquet"]
    assert items["gender"].to_list() == ["Male", "Female", "Male", "Female"]  # the same kind: one column
    assert items["n"].to_list() == [1, 2, 3, 4]  # integers of different widths too


def test_renaming_a_tag_changes_its_items_the_tasks_and_the_saved_file(client):
    client.post(ds("/tags"), json={"ids": [0, 2, 4], "tag": "dog", "op": "add"})
    client.post(ds("/tags"), json={"ids": [1, 3], "tag": "cat", "op": "add"})
    client.put(ds("/tasks/pet"), json={"classes": ["dog", "cat"]})
    client.put(ds("/tasks/other"), json={"classes": ["cat", "bird"]})
    res = client.post(ds("/tags/rename"), json={"old": "dog", "new": " subject:dog "}).json()  # the new name is stripped
    assert res["renamed"] == 3 and res["merged"] == 0 and res["tasks"] == ["pet"]
    assert res["tags"] == [{"tag": "subject:dog", "count": 3}, {"tag": "cat", "count": 2}]
    assert client.get(ds("/tags/subject:dog/ids")).json() == [0, 2, 4] and client.get(ds("/tags/dog/ids")).json() == []
    items = {i["id"]: i for i in client.post(ds("/items"), json={"ids": [0, 1]}).json()}
    assert items[0]["tags"] == ["subject:dog"] and items[1]["tags"] == ["cat"]
    assert client.get(ds("/tasks")).json()["tasks"] == {"pet": ["subject:dog", "cat"], "other": ["cat", "bird"]}  # only the task that used it
    saved = pl.read_parquet(store.dataset_dir(DS) / "tags.parquet")
    assert sorted(saved["tag"].unique().to_list()) == ["cat", "subject:dog"] and saved.height == 5
    assert not (store.dataset_dir(DS) / "tags.before-merge.parquet").exists()  # nothing was lost, so nothing to keep
    # the name goes in the body, so a tag may hold a slash, and a rename can be undone by renaming back
    assert client.post(ds("/tags/rename"), json={"old": "subject:dog", "new": "animal/dog"}).status_code == 200
    assert client.get(ds("/tags/animal%2Fdog/ids")).json() == [0, 2, 4]  # selecting a tag with a slash works too
    assert client.get(ds("/tags/animal/dog/ids")).json() == [0, 2, 4]
    assert client.post(ds("/tags/rename"), json={"old": "animal/dog", "new": "dog"}).json()["tags"][0] == {"tag": "dog", "count": 3}


def test_renaming_onto_a_tag_that_exists_merges_only_when_told_to(client):
    client.post(ds("/tags"), json={"ids": [0, 1, 2], "tag": "dog", "op": "add"})
    client.post(ds("/tags"), json={"ids": [2, 3], "tag": "puppy", "op": "add"})  # item 2 has both
    before = pl.read_parquet(store.dataset_dir(DS) / "tags.parquet")
    refused = client.post(ds("/tags/rename"), json={"old": "puppy", "new": "dog"})
    assert refused.status_code == 409 and "merge" in refused.json()["detail"]
    assert client.get(ds("/tags")).json() == [{"tag": "dog", "count": 3}, {"tag": "puppy", "count": 2}]  # nothing changed
    res = client.post(ds("/tags/rename"), json={"old": "puppy", "new": "dog", "merge": True}).json()
    assert res["renamed"] == 2 and res["merged"] == 1  # one item had both
    assert res["tags"] == [{"tag": "dog", "count": 4}]  # item 2 counts once
    assert client.get(ds("/tags/dog/ids")).json() == [0, 1, 2, 3]
    assert pl.read_parquet(store.dataset_dir(DS) / "tags.parquet").height == 4  # no duplicate rows saved
    assert pl.read_parquet(store.dataset_dir(DS) / "tags.before-merge.parquet").sort("id", "tag").equals(before.sort("id", "tag"))
    items = {i["id"]: i for i in client.post(ds("/items"), json={"ids": [2]}).json()}
    assert items[2]["tags"] == ["dog"]


def test_a_rename_that_empties_a_tasks_classes_drops_its_probe(client):
    client.post(ds("/tags"), json={"ids": list(range(0, 20, 2)), "tag": "alpha", "op": "add"})
    client.post(ds("/tags"), json={"ids": list(range(1, 20, 2)), "tag": "beta", "op": "add"})
    client.put(ds("/tasks/kind"), json={"classes": ["alpha", "beta"]})
    client.put(ds("/tasks/rest"), json={"classes": ["beta", "gamma"]})
    client.post(ds("/probe/train"), json={"task": "kind"})
    client.post(ds("/probe/train"), json={"task": "kind"})
    assert client.get(ds("/tasks")).json()["trained"] == ["kind"]
    assert client.get(ds("/column?key=prediction:kind")).status_code == 200
    res = client.post(ds("/tags/rename"), json={"old": "alpha", "new": "kind:alpha"}).json()
    assert res["tasks"] == ["kind"]
    assert client.get(ds("/tasks")).json()["trained"] == []  # its predictions named the old tag
    assert client.get(ds("/column?key=prediction:kind")).status_code == 404
    assert client.post(ds("/probe/accept"), json={"task": "kind", "ids": [30]}).status_code in (400, 404, 409)  # nothing stale to accept
    res = client.post(ds("/probe/train"), json={"task": "kind"}).json()  # retrained, it uses the new name
    assert sorted(res["classes"]) == ["beta", "kind:alpha"]
    # merging two classes of one task leaves one class
    client.post(ds("/tags/rename"), json={"old": "kind:alpha", "new": "beta", "merge": True})
    assert client.get(ds("/tasks")).json()["tasks"]["kind"] == ["beta"]


def test_renaming_checks_its_input(client):
    client.post(ds("/tags"), json={"ids": [0], "tag": "x", "op": "add"})
    assert client.post(ds("/tags/rename"), json={"old": "nope", "new": "y"}).status_code == 404
    assert client.post(ds("/tags/rename"), json={"old": "x", "new": "x"}).status_code == 400  # the same name
    assert client.post(ds("/tags/rename"), json={"old": "x", "new": "  "}).status_code == 400
    assert client.post(ds("/tags/rename"), json={"old": "x", "new": ""}).status_code == 422
    assert client.post(ds("/tags/rename"), json={"old": "x", "new": "y" * 81}).status_code == 422
    assert client.get(ds("/tags")).json() == [{"tag": "x", "count": 1}]


def test_a_facet_of_the_tags_is_a_column_to_color_by(client):
    for ids, tag in (([0, 1], "species:lion"), ([2], "species:tiger"), ([1], "color:orange"), ([3], "color:white"), ([4], "animal"), ([1], "species:cat")):
        client.post(ds("/tags"), json={"ids": ids, "tag": tag, "op": "add"})
    keys = [c["key"] for c in client.get(ds()).json()["columns"]]
    assert "tag" in keys and "tag:species" in keys and "tag:color" in keys and "tag:animal" not in keys  # a bare tag has no facet
    col = client.get(ds("/column?key=tag:species")).json()
    names = {i: col["categories"][c] for i, c in enumerate(col["codes"][:6])}
    # several values of one facet are joined; an item with none is "(missing)", the grey of "not labelled yet"
    assert names == {0: "lion", 1: "cat, lion", 2: "tiger", 3: "(missing)", 4: "(missing)", 5: "(missing)"}
    assert "untagged" not in col["categories"]
    assert client.get(ds("/column?key=tag:nope")).status_code == 404
    client.post(ds("/tags/rename"), json={"old": "species:lion", "new": "kind:lion"})  # a facet appears and disappears with its tags
    keys = [c["key"] for c in client.get(ds()).json()["columns"]]
    assert "tag:kind" in keys and "tag:species" in keys  # still: tiger and cat are species


def test_tag_edits_can_be_undone_one_at_a_time(client):
    assert client.get(ds("/tags/undo")).json() == {"next": None, "depth": 0}
    assert client.post(ds("/tags/undo")).status_code == 409
    client.post(ds("/tags"), json={"ids": [0, 1, 2], "tag": "x", "op": "add"})
    client.post(ds("/tags"), json={"ids": [2, 3], "tag": "y", "op": "add"})
    client.post(ds("/tags"), json={"ids": [0], "tag": "x", "op": "remove"})
    assert client.get(ds("/tags/undo")).json() == {"next": "Removed x from 1 items", "depth": 3}
    res = client.post(ds("/tags/undo")).json()
    assert res["undone"] == "Removed x from 1 items" and res["depth"] == 2
    assert client.get(ds("/tags/x/ids")).json() == [0, 1, 2]  # item 0 has x again
    assert pl.read_parquet(store.dataset_dir(DS) / "tags.parquet").height == 5  # and the file says so
    client.post(ds("/tags/undo"))
    assert client.get(ds("/tags")).json() == [{"tag": "x", "count": 3}]  # y is gone
    client.post(ds("/tags/undo"))
    assert client.get(ds("/tags")).json() == [] and client.get(ds("/tags/undo")).json()["next"] is None


def test_an_edit_that_changes_nothing_is_not_an_undo_step(client):
    client.post(ds("/tags"), json={"ids": [0, 1], "tag": "x", "op": "add"})
    client.post(ds("/tags"), json={"ids": [0, 1], "tag": "x", "op": "add"})  # already there
    client.post(ds("/tags"), json={"ids": [5], "tag": "x", "op": "remove"})  # never had it
    assert client.get(ds("/tags/undo")).json()["depth"] == 1


def test_a_rename_starts_the_undo_history_over_and_accepting_predictions_can_be_undone(client):
    client.post(ds("/tags"), json={"ids": list(range(0, 20, 2)), "tag": "alpha", "op": "add"})
    client.post(ds("/tags"), json={"ids": list(range(1, 20, 2)), "tag": "beta", "op": "add"})
    client.put(ds("/tasks/kind"), json={"classes": ["alpha", "beta"]})
    client.post(ds("/probe/train"), json={"task": "kind"})
    n = client.post(ds("/probe/accept"), json={"task": "kind", "ids": [30, 31, 32]}).json()["tagged"]
    assert client.get(ds("/tags/undo")).json()["next"] == f"Accepted {n} predictions of kind"
    client.post(ds("/tags/undo"))
    assert sum(t["count"] for t in client.get(ds("/tags")).json()) == 20  # only the hand-made tags
    assert client.get(ds("/tags/undo")).json()["depth"] == 2
    client.post(ds("/tags/rename"), json={"old": "alpha", "new": "a"})
    assert client.get(ds("/tags/undo")).json() == {"next": None, "depth": 0}


# --- text search over image embeddings -----------------------------------------------------------------------------------


class StubEncoder:
    """Stands in for `TextQueryEncoder`: a query is the axis its first word names ("a0" -> axis 0), so no model is loaded."""

    def __init__(self, dim=8):
        self.dim, self.calls = dim, []

    def encode(self, queries):
        self.calls.append(list(queries))
        out = np.zeros((len(queries), self.dim), dtype=np.float32)
        for i, q in enumerate(queries):
            out[i, int(q.split()[0][1:])] = 1.0
        return out


@pytest.fixture
def search_client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    out = tmp_path / "pics"
    out.mkdir()
    n = 200
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 8)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    pl.DataFrame({"id": range(n), "value": [f"{i}.jpg" for i in range(n)], "source": "pics"}).write_parquet(out / "items.parquet")
    (out / "meta.json").write_text(json.dumps({"modality": "image", "source": ["pics"], "column": "image"}))
    np.save(out / "emb-siglip2-base-256.npy", X)
    np.save(out / "emb-dinov2-base.npy", X)
    stub = StubEncoder()
    monkeypatch.setattr(server, "_encoders", {"siglip2-base-256": stub})
    server._datasets.clear()
    api = TestClient(server.app)
    api.X, api.stub = X, stub
    return api


def test_text_search_ranks_by_cosine_and_returns_the_top_k(search_client):
    r = search_client.post("/api/datasets/pics/search", json={"model": "siglip2-base-256", "queries": [" a0 cat "], "k": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "siglip2-base-256" and body["queries"] == ["a0 cat"]  # stripped
    assert body["ids"] == np.argsort(-search_client.X[:, 0], kind="stable")[:7].tolist()
    assert body["sims"] == sorted(body["sims"], reverse=True) and len(body["sims"]) == 7
    assert np.allclose(body["sims"], search_client.X[body["ids"], 0], atol=1e-4)


def test_text_search_averages_phrasings_and_k_can_exceed_the_items(search_client):
    url = "/api/datasets/pics/search"
    r = search_client.post(url, json={"model": "siglip2-base-256", "queries": ["a0 x", "a1 y"], "k": 2000}).json()
    q = (np.eye(8)[0] + np.eye(8)[1]) / np.sqrt(2)
    assert len(r["ids"]) == 200 and r["ids"][:5] == np.argsort(-(search_client.X @ q), kind="stable")[:5].tolist()
    assert search_client.stub.calls[-1] == ["a0 x", "a1 y"]


def test_text_search_errors(search_client):
    url = "/api/datasets/pics/search"
    assert search_client.post(url, json={"model": "dinov2-base", "queries": ["a0"]}).status_code == 400  # no text tower
    assert "text tower" in search_client.post(url, json={"model": "dinov2-base", "queries": ["a0"]}).json()["detail"]
    assert search_client.post(url, json={"model": "siglip2-base-256", "queries": ["a0", "  "]}).status_code == 400
    assert search_client.post(url, json={"model": "siglip2-base-256", "queries": []}).status_code == 422
    assert search_client.post(url, json={"model": "siglip2-base-256", "queries": ["a0"] * 9}).status_code == 422
    assert search_client.post(url, json={"model": "siglip2-base-256", "queries": ["a0"], "k": 2001}).status_code == 422
    assert search_client.post("/api/datasets/nope/search", json={"queries": ["a0"]}).status_code == 404
    assert search_client.post(url, json={"model": "missing", "queries": ["a0"]}).status_code in (400, 404)


def test_text_search_is_for_image_datasets_and_lists_the_text_capable_embeddings(client, search_client):
    assert client.post(ds("/search"), json={"model": "fake", "queries": ["a0"]}).status_code == 400  # the toy dataset holds texts
    assert search_client.get("/api/datasets/pics").json()["text_models"] == ["siglip2-base-256"]


def test_siglip_text_is_lowercased_and_padded_to_64_but_open_clip_and_clip_are_not():
    seen = {}

    class Tok:
        def __call__(self, texts, **kw):
            seen.update(texts=texts, **kw)
            return {}

    enc = embedders.TextQueryEncoder.__new__(embedders.TextQueryEncoder)
    enc.tokenizer, enc.siglip = Tok(), True
    enc.tokenize(["A Photo OF a Dog"])
    assert seen["texts"] == ["a photo of a dog"] and seen["padding"] == "max_length" and seen["max_length"] == 64
    enc.siglip = False
    enc.tokenize(["A Dog"])
    assert seen["texts"] == ["A Dog"] and seen["padding"] is True


def test_only_models_with_a_text_tower_can_encode_queries():
    assert all(embedders.has_text_tower(k) for k in ("siglip2-base-256", "siglip2-so400m", "clip-l", "bioclip-2"))
    assert not any(embedders.has_text_tower(k) for k in ("dinov2-base", "dinov3-large", "siglip2-base-256-caption", "bge-small"))
    with pytest.raises(ValueError, match="no text tower"):
        embedders.TextQueryEncoder("dinov2-base")
