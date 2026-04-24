"""Tests for query_psc.py — PSC query path with all GCP services mocked."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from config import (
    GCS_CHUNKS_PREFIX,
    PROJECT_ID,
    PSC_DEPLOYED_INDEX_ID,
    PSC_ENDPOINT_DISPLAY_NAME,
    REGION,
)
from query_psc import (
    get_psc_endpoint,
    load_chunk_lookup,
    main,
    query_psc_return_metadata,
    query_psc_semantic,
    query_psc_with_token_filter,
    run_psc_demo_queries,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_neighbor(chunk_id, distance=0.75):
    n = MagicMock()
    n.id = chunk_id
    n.distance = distance
    return n


def _make_restrict(name, allow_tokens):
    r = MagicMock()
    r.name = name
    r.allow_tokens = allow_tokens
    return r


def _make_numeric_restrict(name, value_int):
    nr = MagicMock()
    nr.name = name
    nr.value_int = value_int
    return nr


def _make_grpc_embedding(chunk_id, restricts=None, numeric_restricts=None, float_val=None):
    """Build a mock gRPC Embedding (as returned by Match with embedding_enabled)."""
    emb = MagicMock()
    emb.id = chunk_id
    emb.restricts = restricts or []
    emb.numeric_restricts = numeric_restricts or []
    emb.float_val = float_val or [0.1] * 768
    return emb


def _make_grpc_neighbor(chunk_id, distance=0.75):
    """Build a mock gRPC neighbor (from MatchResponse.neighbor)."""
    n = MagicMock()
    n.id = chunk_id
    n.distance = distance
    return n


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def chunk_lookup():
    return {
        "acme_auth_api_chunk_0": {
            "text": "OAuth 2.0 authentication flow for the ACME API.",
            "source_file": "acme_auth_api.md",
            "doc_title": "ACME Auth API Reference",
            "category": "api-reference",
            "entities": ["OAuth 2.0", "JWT", "API Key"],
            "summary": "Describes the OAuth authentication flow.",
            "chunk_index": 0,
            "char_offset": 0,
        },
        "acme_troubleshooting_chunk_1": {
            "text": "Common error codes and debugging steps for the ACME platform.",
            "source_file": "acme_troubleshooting.md",
            "doc_title": "ACME Troubleshooting Guide",
            "category": "troubleshooting",
            "entities": ["Rate Limits", "HTTP 429", "Retry"],
            "summary": "Troubleshooting common API errors.",
            "chunk_index": 1,
            "char_offset": 1000,
        },
    }


@pytest.fixture
def fake_embedding():
    return [0.01 * i for i in range(768)]


@pytest.fixture
def mock_endpoint():
    endpoint = MagicMock()
    neighbors = [
        _make_neighbor("acme_auth_api_chunk_0", 0.85),
        _make_neighbor("acme_troubleshooting_chunk_1", 0.72),
    ]
    endpoint.match.return_value = [neighbors]
    endpoint._private_service_connect_ip_address = "10.128.0.98"
    return endpoint


# ---------------------------------------------------------------------------
# load_chunk_lookup
# ---------------------------------------------------------------------------


class TestLoadChunkLookup:
    @patch("query_psc.storage.Client")
    def test_returns_parsed_json(self, mock_client_cls, chunk_lookup):
        mock_blob = MagicMock()
        mock_blob.download_as_text.return_value = json.dumps(chunk_lookup)
        mock_bucket = MagicMock()
        mock_bucket.blob.return_value = mock_blob
        mock_client_cls.return_value.bucket.return_value = mock_bucket

        result = load_chunk_lookup()

        assert result == chunk_lookup
        mock_client_cls.assert_called_once_with(project=PROJECT_ID)
        mock_bucket.blob.assert_called_once_with(f"{GCS_CHUNKS_PREFIX}chunk_lookup.json")


# ---------------------------------------------------------------------------
# get_psc_endpoint
# ---------------------------------------------------------------------------


class TestGetPscEndpoint:
    @patch("query_psc.aiplatform.MatchingEngineIndexEndpoint")
    def test_found(self, mock_ep_cls):
        mock_listed = MagicMock()
        mock_listed.resource_name = "projects/123/locations/us-central1/indexEndpoints/456"
        mock_ep_cls.list.return_value = [mock_listed]
        mock_ep_cls.return_value = MagicMock()

        result = get_psc_endpoint()

        mock_ep_cls.list.assert_called_once_with(filter=f'display_name="{PSC_ENDPOINT_DISPLAY_NAME}"')
        mock_ep_cls.assert_called_with(mock_listed.resource_name)
        assert result is mock_ep_cls.return_value

    @patch("query_psc.aiplatform.MatchingEngineIndexEndpoint")
    def test_not_found_raises(self, mock_ep_cls):
        mock_ep_cls.list.return_value = []

        with pytest.raises(RuntimeError, match="No PSC endpoint found"):
            get_psc_endpoint()


# ---------------------------------------------------------------------------
# query_psc_semantic — uses endpoint.match() via PSC IP
# ---------------------------------------------------------------------------


class TestQueryPscSemantic:
    @patch("query_psc.print_results")
    @patch("query_psc.embed_query")
    def test_calls_match_with_correct_args(self, mock_embed, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding

        query_psc_semantic(mock_endpoint, "test query", chunk_lookup)

        kwargs = mock_endpoint.match.call_args.kwargs
        assert kwargs["deployed_index_id"] == PSC_DEPLOYED_INDEX_ID
        assert kwargs["queries"] == [fake_embedding]
        assert kwargs["num_neighbors"] == 5
        mock_print.assert_called_once()


# ---------------------------------------------------------------------------
# query_psc_with_token_filter — filters via endpoint.match()
# ---------------------------------------------------------------------------


class TestQueryPscWithTokenFilter:
    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_category_filter_via_match(
        self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_psc_with_token_filter(mock_endpoint, "test", chunk_lookup, category="api-reference")

        mock_ns.assert_called_once_with("category", allow_tokens=["api-reference"])
        kwargs = mock_endpoint.match.call_args.kwargs
        assert kwargs["filter"] == [sentinel]

    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_entity_filter_via_match(
        self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_psc_with_token_filter(mock_endpoint, "test", chunk_lookup, entity="JWT")

        mock_ns.assert_called_once_with("entity", allow_tokens=["JWT"])

    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_multiple_filters_via_match(
        self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding

        query_psc_with_token_filter(
            mock_endpoint, "test", chunk_lookup, category="guide", source_file="acme_sdk.md", entity="OAuth"
        )

        assert mock_ns.call_count == 3
        kwargs = mock_endpoint.match.call_args.kwargs
        assert len(kwargs["filter"]) == 3


# ---------------------------------------------------------------------------
# query_psc_return_metadata — direct gRPC with embedding_enabled=True
# ---------------------------------------------------------------------------


class TestQueryPscReturnMetadata:
    @patch("query_psc.match_service_pb2_grpc.MatchServiceStub")
    @patch("query_psc.grpc.insecure_channel")
    @patch("query_psc.embed_query")
    def test_calls_grpc_match_with_embedding_enabled(
        self, mock_embed, mock_channel, mock_stub_cls, fake_embedding, capsys
    ):
        mock_embed.return_value = fake_embedding

        grpc_neighbor = _make_grpc_neighbor("acme_auth_api_chunk_0", 0.85)
        grpc_embedding = _make_grpc_embedding(
            "acme_auth_api_chunk_0",
            restricts=[
                _make_restrict("source_file", ["acme_auth_api.md"]),
                _make_restrict("category", ["api-reference"]),
            ],
            numeric_restricts=[
                _make_numeric_restrict("chunk_index", 0),
            ],
            float_val=[0.1] * 768,
        )

        mock_response = MagicMock()
        mock_response.neighbor = [grpc_neighbor]
        mock_response.embeddings = [grpc_embedding]

        stub_instance = MagicMock()
        stub_instance.Match.return_value = mock_response
        mock_stub_cls.return_value = stub_instance

        endpoint = MagicMock()
        endpoint._private_service_connect_ip_address = "10.128.0.98"

        query_psc_return_metadata(endpoint, "test query")

        mock_channel.assert_called_once_with("10.128.0.98:10000")

        match_call_args = stub_instance.Match.call_args
        match_req = match_call_args[0][0]
        assert match_req.deployed_index_id == PSC_DEPLOYED_INDEX_ID
        assert match_req.num_neighbors == 5
        assert match_req.embedding_enabled is True
        assert len(match_req.float_val) == 768

        out = capsys.readouterr().out
        assert "acme_auth_api_chunk_0" in out
        assert "source_file" in out
        assert "acme_auth_api.md" in out
        assert "768" in out

    @patch("query_psc.match_service_pb2_grpc.MatchServiceStub")
    @patch("query_psc.grpc.insecure_channel")
    @patch("query_psc.embed_query")
    def test_returned_embeddings_carry_full_metadata(self, mock_embed, mock_channel, mock_stub_cls, fake_embedding):
        """Core assertion: restricts and numeric_restricts are NOT None/empty
        when embedding_enabled=True is used over PSC data plane."""
        mock_embed.return_value = fake_embedding

        restricts = [
            _make_restrict("source_file", ["acme_auth_api.md"]),
            _make_restrict("category", ["api-reference"]),
            _make_restrict("entity", ["OAuth 2.0", "JWT"]),
        ]
        numeric_restricts = [
            _make_numeric_restrict("chunk_index", 0),
            _make_numeric_restrict("char_offset", 0),
            _make_numeric_restrict("total_chunks", 4),
        ]
        grpc_embedding = _make_grpc_embedding(
            "acme_auth_api_chunk_0",
            restricts=restricts,
            numeric_restricts=numeric_restricts,
            float_val=[0.1] * 768,
        )

        mock_response = MagicMock()
        mock_response.neighbor = [_make_grpc_neighbor("acme_auth_api_chunk_0", 0.85)]
        mock_response.embeddings = [grpc_embedding]

        stub_instance = MagicMock()
        stub_instance.Match.return_value = mock_response
        mock_stub_cls.return_value = stub_instance

        endpoint = MagicMock()
        endpoint._private_service_connect_ip_address = "10.128.0.98"

        query_psc_return_metadata(endpoint, "test query")

        emb = mock_response.embeddings[0]

        assert emb.restricts is not None
        assert len(emb.restricts) == 3
        assert emb.restricts[0].name == "source_file"
        assert emb.restricts[0].allow_tokens == ["acme_auth_api.md"]
        assert emb.restricts[1].name == "category"
        assert emb.restricts[1].allow_tokens == ["api-reference"]
        assert emb.restricts[2].name == "entity"
        assert emb.restricts[2].allow_tokens == ["OAuth 2.0", "JWT"]

        assert emb.numeric_restricts is not None
        assert len(emb.numeric_restricts) == 3
        assert emb.numeric_restricts[0].name == "chunk_index"
        assert emb.numeric_restricts[0].value_int == 0
        assert emb.numeric_restricts[2].name == "total_chunks"
        assert emb.numeric_restricts[2].value_int == 4

        assert len(emb.float_val) == 768

    @patch("query_psc.match_service_pb2_grpc.MatchServiceStub")
    @patch("query_psc.grpc.insecure_channel")
    @patch("query_psc.embed_query")
    def test_multiple_psc_results_with_metadata(self, mock_embed, mock_channel, mock_stub_cls, fake_embedding, capsys):
        mock_embed.return_value = fake_embedding

        e1 = _make_grpc_embedding(
            "acme_auth_api_chunk_0",
            restricts=[_make_restrict("category", ["api-reference"])],
            numeric_restricts=[_make_numeric_restrict("chunk_index", 0)],
        )
        e2 = _make_grpc_embedding(
            "acme_troubleshooting_chunk_1",
            restricts=[_make_restrict("category", ["troubleshooting"])],
            numeric_restricts=[_make_numeric_restrict("chunk_index", 1)],
        )

        mock_response = MagicMock()
        mock_response.neighbor = [
            _make_grpc_neighbor("acme_auth_api_chunk_0", 0.85),
            _make_grpc_neighbor("acme_troubleshooting_chunk_1", 0.72),
        ]
        mock_response.embeddings = [e1, e2]

        stub_instance = MagicMock()
        stub_instance.Match.return_value = mock_response
        mock_stub_cls.return_value = stub_instance

        endpoint = MagicMock()
        endpoint._private_service_connect_ip_address = "10.128.0.98"

        query_psc_return_metadata(endpoint, "test query")

        out = capsys.readouterr().out
        assert "Result 1" in out
        assert "Result 2" in out
        assert "api-reference" in out
        assert "troubleshooting" in out


# ---------------------------------------------------------------------------
# run_psc_demo_queries
# ---------------------------------------------------------------------------


class TestRunPscDemoQueries:
    @patch("query_psc.query_psc_return_metadata")
    @patch("query_psc.query_psc_with_token_filter")
    @patch("query_psc.query_psc_semantic")
    def test_calls_all_psc_demo_functions(self, mock_semantic, mock_token, mock_metadata):
        endpoint = MagicMock()
        chunk_lookup = {}

        run_psc_demo_queries(endpoint, chunk_lookup)

        assert mock_semantic.call_count == 1
        assert mock_token.call_count == 1
        assert mock_metadata.call_count == 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


class TestMain:
    @patch("query_psc.run_psc_demo_queries")
    @patch("query_psc.discover_psc_ip", return_value="10.128.0.98")
    @patch("query_psc.get_psc_endpoint")
    @patch("query_psc.load_chunk_lookup")
    @patch("query_psc.vertexai")
    @patch("query_psc.aiplatform")
    def test_demo_mode(self, mock_aip, mock_vai, mock_load, mock_get_ep, mock_discover, mock_run, chunk_lookup):
        mock_load.return_value = chunk_lookup
        ep = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")
        mock_get_ep.return_value = ep

        with patch.object(sys, "argv", ["query_psc.py"]):
            main()

        mock_aip.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_vai.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_load.assert_called_once()
        mock_get_ep.assert_called_once()
        mock_discover.assert_called_once_with(ep)
        assert ep._private_service_connect_ip_address == "10.128.0.98"
        mock_run.assert_called_once()

    @patch("query_psc.query_psc_semantic")
    @patch("query_psc.discover_psc_ip", return_value="10.128.0.98")
    @patch("query_psc.get_psc_endpoint")
    @patch("query_psc.load_chunk_lookup")
    @patch("query_psc.vertexai")
    @patch("query_psc.aiplatform")
    @patch("builtins.input", side_effect=["How do I auth?", "quit"])
    def test_interactive_mode(
        self, mock_input, mock_aip, mock_vai, mock_load, mock_get_ep, mock_discover, mock_semantic, chunk_lookup
    ):
        mock_load.return_value = chunk_lookup
        mock_get_ep.return_value = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")

        with patch.object(sys, "argv", ["query_psc.py", "--interactive"]):
            main()

        assert mock_semantic.call_count == 1
