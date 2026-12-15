"""Tests for deterministic local embedder, Azure OpenAI embedder, and cosine math."""

import httpx
import pytest

from pgvector_rls_rag_kit.embeddings import (
    AzureOpenAIEmbedder,
    DeterministicHashEmbedder,
    build_embedder_from_env,
    cosine_similarity,
)


def test_deterministic_embedder_consistency_and_similarity() -> None:
    embedder = DeterministicHashEmbedder(dimensions=8)
    assert embedder.provider_name == "deterministic"
    assert embedder.dimensions == 8

    vec1 = embedder.embed("PostgreSQL pgvector HNSW cosine search")
    vec2 = embedder.embed("PostgreSQL pgvector HNSW cosine search")
    vec_related = embedder.embed("PostgreSQL pgvector HNSW index")
    vec_empty = embedder.embed("   !!!   ")

    assert len(vec1) == 8
    assert vec1 == vec2
    assert vec_empty == [0.0] * 8
    assert cosine_similarity(vec1, vec2) == pytest.approx(1.0, abs=1e-5)
    assert cosine_similarity(vec1, vec_related) > 0.5

    with pytest.raises(ValueError):
        DeterministicHashEmbedder(dimensions=1)


def test_cosine_similarity_edge_cases() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        cosine_similarity([], [])


def test_azure_openai_embedder_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["api-key"] == "placeholder-azure-key"
        assert "/openai/deployments/text-embedding-3-small/embeddings" in str(request.url)
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.25, 0.5, -0.25, 0.75]}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = AzureOpenAIEmbedder(
        endpoint="https://demo-resource.openai.azure.com",
        api_key="placeholder-azure-key",
        deployment="text-embedding-3-small",
        dimensions=4,
        http_client=client,
    )
    assert embedder.provider_name == "azure_openai"
    assert embedder.dimensions == 4
    assert embedder.embed("hello azure") == [0.25, 0.5, -0.25, 0.75]


def test_azure_openai_embedder_validation_errors() -> None:
    with pytest.raises(ValueError):
        AzureOpenAIEmbedder(
            endpoint="http://insecure.openai.azure.com",
            api_key="key",
            deployment="dep",
        )
    with pytest.raises(ValueError):
        AzureOpenAIEmbedder(
            endpoint="https://demo.openai.azure.com",
            api_key="",
            deployment="dep",
        )
    with pytest.raises(ValueError):
        AzureOpenAIEmbedder(
            endpoint="https://demo.openai.azure.com",
            api_key="key",
            deployment="",
        )

    bad_client = httpx.Client(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"data": []}))
    )
    bad_embedder = AzureOpenAIEmbedder(
        endpoint="https://demo.openai.azure.com",
        api_key="key",
        deployment="dep",
        dimensions=4,
        http_client=bad_client,
    )
    with pytest.raises(ValueError):
        bad_embedder.embed("missing data")

    wrong_dim_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})
        )
    )
    wrong_dim = AzureOpenAIEmbedder(
        endpoint="https://demo.openai.azure.com",
        api_key="key",
        deployment="dep",
        dimensions=4,
        http_client=wrong_dim_client,
    )
    with pytest.raises(ValueError):
        wrong_dim.embed("wrong dims")


def test_build_embedder_from_env() -> None:
    default_emb = build_embedder_from_env({})
    assert isinstance(default_emb, DeterministicHashEmbedder)
    assert default_emb.dimensions == 8

    azure_emb = build_embedder_from_env(
        {
            "EMBEDDING_PROVIDER": "azure_openai",
            "EMBEDDING_DIMENSIONS": "8",
            "AZURE_OPENAI_ENDPOINT": "https://demo.openai.azure.com",
            "AZURE_OPENAI_API_KEY": "placeholder-key",
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "text-embedding-3-small",
        }
    )
    assert isinstance(azure_emb, AzureOpenAIEmbedder)
    assert azure_emb.dimensions == 8

    with pytest.raises(ValueError):
        build_embedder_from_env({"EMBEDDING_PROVIDER": "unknown-provider"})
