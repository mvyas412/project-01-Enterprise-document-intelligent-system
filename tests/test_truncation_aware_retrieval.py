import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.runnables import RunnableLambda
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from app.ai_module.document_chat import NO_DOCUMENT_EVIDENCE
from app.ai_module.lexical_index import reciprocal_rank_fusion
from app.ai_module.reranking import LocalCrossEncoder
from app.ai_module.retrieval import LOCAL_EMBEDDING_PROFILE
from app.ai_module.schemas import AskRequest
from app.config.config import Settings
from app.services.document_workflows import PortalService


QUESTION = "Based on the uploaded document, when is interim relief provided? Include citations."
PAYMENT = "Interim payments are issued before claims are settled."


def passage(name, text=None, *, page=1):
    return {
        "chunk_id": name,
        "sha256": sha256(name.encode()).hexdigest(),
        "document": f"{name}.pdf",
        "page": page,
        "text": text if text is not None else f"{name} guidance",
        "score": 0.7,
    }


def local_encoder(rerank):
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer.enable_truncation(max_length=32)
    tokenizer.enable_padding(pad_id=1, pad_token="[PAD]")
    return SimpleNamespace(rerank=rerank, model=SimpleNamespace(tokenizer=tokenizer, tokenize=tokenizer.encode_batch))


@pytest.fixture
def search_case(tmp_path, monkeypatch):
    def create(dense, keyword, logits=None, *, provider="local"):
        settings = Settings(storage_dir=tmp_path, embedding_provider="fastembed", retrieval_reranker=provider)
        portal = PortalService(settings)
        sid = portal.create_session("owner")["session_id"]
        manifest = portal.warehouse.owned(sid, "owner")
        manifest["embedding_profile"] = LOCAL_EMBEDDING_PROFILE
        manifest["vector_backend"] = "chroma"
        passages = {hit["chunk_id"]: hit for hit in [*dense, *keyword]}
        manifest["documents"] = [
            {"name": hit["document"], "sha256": hit["sha256"], "pages": hit["page"], "chunks": 1}
            for hit in passages.values()
        ]
        portal.warehouse.save_manifest(manifest)
        monkeypatch.setattr(portal.index, "_search_chroma", lambda *args: dense)
        monkeypatch.setattr(portal.index, "_sync_lexical", lambda *args: SimpleNamespace(search=lambda *args: keyword))

        by_text = {hit["text"]: (logits or {}).get(name, -8.0) for name, hit in passages.items()}
        rerank = Mock(side_effect=lambda question, texts, **kwargs: [by_text[text] for text in texts])
        if provider == "local":
            portal.index.reranker._encoder = local_encoder(rerank)
        return portal, sid, rerank

    return create


def test_truncation_uses_the_loaded_pair_tokenizer_without_mutating_it(tmp_path):
    reranker = LocalCrossEncoder("synthetic", tmp_path)
    reranker._encoder = local_encoder(Mock())
    tokenizer = reranker._encoder.model.tokenizer
    tokenizer_config = tokenizer.to_str()
    long_passage = "a " * 40
    long_single_token = "x" * 1400

    assert reranker.truncated_passages(QUESTION, [long_single_token, long_passage]) == {1}
    assert reranker.truncated_passages("two words", ["a " * 27, "b " * 28]) == {1}
    long_query = "q " * 80
    assert tokenizer.encode(long_query, "short").overflowing
    assert reranker.truncated_passages(long_query, ["short"]) == set()
    assert tokenizer.to_str() == tokenizer_config


def test_supplements_keep_survivor_order_and_respect_top_k_and_cache(search_case):
    survivor = passage("overview")
    earlier = passage("first", "a " * 60 + PAYMENT, page=2)
    later = passage("second", "b " * 60 + "Review takes five days.", page=3)
    portal, sid, rerank = search_case(
        [earlier, survivor, later], [earlier, later, survivor], {"overview": 2.0, "first": -8.0, "second": -4.0}
    )

    full = portal.index.search(sid, "owner", QUESTION, k=4)
    assert [hit["chunk_id"] for hit in full] == ["overview", "first"]
    assert [hit["text"] for hit in full] == [survivor["text"], earlier["text"]]
    assert [hit["score"] for hit in full] == pytest.approx([0.880797, 0.000335])
    assert portal.index.search(sid, "owner", QUESTION, k=4) == full
    assert rerank.call_count == 1
    assert portal.index.search(sid, "owner", QUESTION, k=2) == full[:2]
    assert portal.index.search(sid, "owner", QUESTION, k=1) == full[:1]


def test_empty_completed_local_rerank_can_keep_two_truncated_passages(search_case):
    first = passage("overview", "a " * 60 + "An overview of the affected area.")
    second = passage("claims", "b " * 60 + PAYMENT, page=2)
    portal, sid, _ = search_case([first, second], [first, second])

    assert [hit["chunk_id"] for hit in portal.index.search(sid, "owner", QUESTION)] == ["overview", "claims"]


@pytest.mark.parametrize("condition", ["keyword-only", "dense-only", "keyword-rank-three", "fused-rank-four", "fits"])
def test_each_supplement_gate_is_required(search_case, condition):
    target = passage("target", "fits" if condition == "fits" else "a " * 65 + PAYMENT)
    leader = passage("leader")
    overlap_a = passage("overlap-a")
    overlap_b = passage("overlap-b")
    dense, keyword = [target], [target]
    if condition == "keyword-only":
        dense = []
    elif condition == "dense-only":
        keyword = []
    elif condition == "keyword-rank-three":
        keyword = [leader, overlap_a, target]
    elif condition == "fused-rank-four":
        dense = [leader, overlap_a, overlap_b, *[passage(f"dense-{n}") for n in range(6)], target]
        keyword = [leader, target, overlap_a, overlap_b]
        assert reciprocal_rank_fusion(dense, keyword)[3]["chunk_id"] == "target"

    portal, sid, _ = search_case(dense, keyword)
    assert portal.index.search(sid, "owner", QUESTION, k=4) == []


def test_sufficient_survivors_leave_completed_local_results_unchanged(search_case):
    candidate = passage("truncated", "a " * 60 + PAYMENT)
    first, second = passage("first"), passage("second")
    portal, sid, _ = search_case([candidate, first, second], [candidate, first, second], {"first": 1.0, "second": 2.0})
    hits = portal.index.search(sid, "owner", QUESTION)
    assert [hit["chunk_id"] for hit in hits] == ["second", "first"]


def test_unavailable_reranker_keeps_uncached_fused_fallback(search_case):
    candidate, other = passage("truncated", "a " * 60 + PAYMENT), passage("other")
    dense, keyword = [other, candidate], [candidate]
    portal, sid, rerank = search_case(dense, keyword)
    rerank.side_effect = RuntimeError("Reranker unavailable")
    expected = [{**hit, "score": round(hit["score"], 6)} for hit in reciprocal_rank_fusion(dense, keyword)]
    assert portal.index.search(sid, "owner", QUESTION) == expected
    portal.index._retry_reranker_at = 0
    assert portal.index.search(sid, "owner", QUESTION) == expected
    assert rerank.call_count == 2


def test_unavailable_truncation_check_keeps_the_original_local_survivor(search_case):
    rejected = passage("truncated", "a " * 60 + PAYMENT)
    survivor = passage("overview")
    portal, sid, _ = search_case([rejected, survivor], [rejected, survivor], {"overview": 2.0})
    inspect_truncation = Mock(side_effect=RuntimeError("Tokenizer unavailable"))
    portal.index.reranker.truncated_passages = inspect_truncation

    hits = portal.index.search(sid, "owner", QUESTION)
    assert hits == [{**survivor, "score": 0.880797}]
    inspect_truncation.assert_called_once_with(QUESTION, [rejected["text"]])


def test_nonlocal_reranker_still_uses_its_original_score_filter(search_case):
    candidate = passage("truncated", "a " * 60 + PAYMENT)
    portal, sid, _ = search_case([candidate], [candidate], provider="cohere")
    portal.index.reranker.score = Mock(return_value=[0.02])
    assert portal.index.search(sid, "owner", QUESTION) == []
    portal.index.reranker.score.assert_called_once_with(QUESTION, [candidate["text"]])


@pytest.mark.parametrize("source_ids", [[2], [99]], ids=["valid-citation", "invalid-citation"])
def test_streamed_answer_receives_the_original_supplemented_passage(search_case, source_ids):
    survivor = passage("overview")
    decisive = passage("claims", "a " * 70 + PAYMENT, page=2)
    portal, sid, _ = search_case([survivor, decisive], [decisive, survivor], {"overview": 2.0})

    def answer(prompt):
        evidence = json.loads(prompt.to_messages()[-2].content.split("\n", 1)[1])
        assert [item["text"] for item in evidence] == [survivor["text"], decisive["text"]]
        assert evidence[1] == {"id": 2, "document": "claims.pdf", "page": 2, "text": decisive["text"]}
        return json.dumps({"answer": PAYMENT, "source_ids": source_ids})

    portal.document_chat.models._model = RunnableLambda(answer)
    events = list(portal.chat_stream(sid, "owner", AskRequest(question=QUESTION)))
    reply = events[-1]["response"]
    if source_ids == [2]:
        assert reply["answer"] == PAYMENT
        assert [(hit["document"], hit["page"], hit["sha256"]) for hit in reply["sources"]] == [
            ("claims.pdf", 2, decisive["sha256"])
        ]
    else:
        assert reply["answer"] == NO_DOCUMENT_EVIDENCE
        assert reply["sources"] == []
