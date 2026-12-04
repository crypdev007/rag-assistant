from app.config import Settings
from evals.run_eval import HERE, evaluate, to_markdown


def test_eval_harness_runs_offline_and_hybrid_is_not_worse_than_vector():
    settings = Settings(_env_file=None, llm_provider="fake", embedding_provider="fake", embedding_dim=256)
    results = {r.mode: r for r in evaluate(settings, HERE / "dataset.jsonl", ["vector", "hybrid"], 5, False)}
    hit = {m: sum(r.hits) / len(r.hits) for m, r in results.items()}
    assert hit["hybrid"] >= hit["vector"]
    assert hit["hybrid"] >= 0.8
    assert "| hybrid |" in to_markdown(list(results.values()), settings, 5)
