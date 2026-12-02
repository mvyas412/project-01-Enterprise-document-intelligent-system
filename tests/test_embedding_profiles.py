import os
from dataclasses import replace
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError

from app.ai_module.document_ingestion import (
    HuggingFaceCreditsUnavailable,
    HuggingFaceEmbeddings,
    LocalHuggingFaceEmbeddings,
    Page,
    ParsedDocument,
    make_embedder,
)
from app.config.config import Settings
from app.services.document_workflows import PortalService


LOCAL_PROFILE = "huggingface-local-fastembed:BAAI/bge-small-en-v1.5"
HOSTED_PROFILE = "huggingface-hosted:BAAI/bge-small-en-v1.5"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "false")
    return Settings(storage_dir=tmp_path, huggingface_token="test-hf-token", retrieval_reranker="none")


@pytest.fixture
def hosted_vectors(monkeypatch):
    feature_extraction = Mock(side_effect=lambda texts, **kwargs: np.tile([1.0, 0.0], (len(texts), 1)))
    monkeypatch.setattr(InferenceClient, "feature_extraction", feature_extraction)
    return feature_extraction


@pytest.fixture
def local_vectors(monkeypatch):
    embed_documents = Mock(side_effect=lambda texts: [[0.0, 1.0] for _ in texts])
    embed_query = Mock(return_value=[0.0, 1.0])
    monkeypatch.setattr(LocalHuggingFaceEmbeddings, "embed_documents", embed_documents)
    monkeypatch.setattr(LocalHuggingFaceEmbeddings, "embed_query", embed_query)
    return embed_documents, embed_query


def document(filename, content):
    return ParsedDocument(filename, content.encode(), [Page(1, content)])


def payment_required():
    request = httpx.Request("POST", "https://example.test/feature-extraction")
    return HfHubHTTPError("Payment required", response=httpx.Response(402, request=request))


def saved_index(portal, sid):
    folder = portal.warehouse.path(sid)
    files = {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    collection = portal.index._client().get_collection(f"session-{sid}", embedding_function=None)
    rows = collection.get(include=["documents", "metadatas", "embeddings"])
    rows["embeddings"] = rows["embeddings"].tolist()
    return files, rows


def test_default_embedding_provider_is_hosted_and_requires_a_token():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-groq-key"}, clear=True):
        with pytest.raises(ValueError, match="HF_TOKEN"):
            Settings.from_env()
        os.environ["HF_TOKEN"] = "test-hf-token"
        settings = Settings.from_env()

    embedder = make_embedder(settings)
    assert settings.embedding_provider == "huggingface"
    assert isinstance(embedder, HuggingFaceEmbeddings)
    assert embedder.client.provider == "hf-inference"
    assert embedder.client.model == "BAAI/bge-small-en-v1.5"


def test_fastembed_without_token_persists_and_reopens_a_local_index(settings, hosted_vectors, local_vectors):
    with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "fastembed", "GROQ_API_KEY": "test-groq-key"}, clear=True):
        configured = Settings.from_env()
    assert not configured.huggingface_token
    configured = replace(configured, storage_dir=settings.storage_root, retrieval_reranker="none")
    first = document("first.txt", "The first policy applies to orchards.")
    later = document("later.txt", "The second policy applies to gardens.")
    embed_documents, embed_query = local_vectors

    with patch.object(HuggingFaceEmbeddings, "__init__", side_effect=AssertionError("Hosted client created")):
        portal = PortalService(configured)
        assert isinstance(portal.embedder, LocalHuggingFaceEmbeddings)
        assert portal.index.local_embedder is portal.embedder
        sid = portal.create_session("owner")["session_id"]
        assert portal.ingest(sid, "owner", [first])["added_documents"] == 1
        assert portal.warehouse.owned(sid, "owner")["embedding_profile"] == LOCAL_PROFILE

        restarted = PortalService(configured)
        assert restarted.index.search(sid, "owner", "orchards")[0]["document"] == "first.txt"
        embed_query.assert_called_once_with("orchards")
        assert restarted.ingest(sid, "owner", [later])["added_documents"] == 1
        assert restarted.warehouse.owned(sid, "owner")["embedding_profile"] == LOCAL_PROFILE

    assert embed_documents.call_count == 2
    hosted_vectors.assert_not_called()


def test_http_402_on_empty_hosted_index_preserves_existing_local_fallback(settings, hosted_vectors, local_vectors):
    hosted_vectors.side_effect = payment_required()
    embed_documents, embed_query = local_vectors
    portal = PortalService(settings)
    sid = portal.create_session("owner")["session_id"]
    assert portal.ingest(sid, "owner", [document("policy.txt", "Orchard policy")])["added_documents"] == 1
    embed_documents.assert_called_once_with(["Orchard policy"])
    assert portal.warehouse.owned(sid, "owner")["embedding_profile"] == LOCAL_PROFILE

    local_settings = replace(settings, embedding_provider="fastembed", huggingface_token="")
    for configured in (settings, local_settings):
        restarted = PortalService(configured)
        assert restarted.index.search(sid, "owner", "policy")[0]["document"] == "policy.txt"

    assert embed_query.call_count == 2
    hosted_vectors.assert_called_once()


def test_http_402_on_populated_hosted_index_keeps_the_hosted_profile(settings, hosted_vectors, local_vectors):
    portal = PortalService(settings)
    sid = portal.create_session("owner")["session_id"]
    portal.ingest(sid, "owner", [document("existing.txt", "Existing policy")])
    assert portal.warehouse.owned(sid, "owner")["embedding_profile"] == HOSTED_PROFILE
    before = saved_index(portal, sid)
    hosted_vectors.side_effect = payment_required()

    with pytest.raises(HuggingFaceCreditsUnavailable):
        portal.ingest(sid, "owner", [document("new.txt", "New policy")])

    assert saved_index(portal, sid) == before
    local_vectors[0].assert_not_called()


@pytest.mark.parametrize("unlabeled", [False, True], ids=["hosted", "legacy-unlabeled"])
def test_fastembed_rejects_incompatible_populated_indexes_without_writes(settings, hosted_vectors, local_vectors, unlabeled):
    hosted = PortalService(settings)
    sid = hosted.create_session("owner")["session_id"]
    hosted.ingest(sid, "owner", [document("policy.txt", "Orchard policy")])
    manifest = hosted.warehouse.owned(sid, "owner")
    if unlabeled:
        del manifest["embedding_profile"]
        hosted.warehouse.save_manifest(manifest)
    before = saved_index(hosted, sid)

    local = PortalService(replace(settings, embedding_provider="fastembed", huggingface_token=""))
    with pytest.raises(HTTPException, match="original embedding provider") as upload_error:
        local.ingest(sid, "owner", [document("new.txt", "New policy")])
    with pytest.raises(HTTPException, match="original embedding provider") as query_error:
        local.index.search(sid, "owner", "policy")
    assert upload_error.value.status_code == query_error.value.status_code == 409
    assert saved_index(hosted, sid) == before
    hosted_vectors.assert_called_once()
    for operation in local_vectors:
        operation.assert_not_called()

    restarted = PortalService(settings)
    assert restarted.index.search(sid, "owner", "policy")[0]["document"] == "policy.txt"
    assert hosted_vectors.call_count == 2
