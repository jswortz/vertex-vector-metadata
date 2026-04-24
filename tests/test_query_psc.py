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
    PSC_NETWORK,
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


def _make_neighbor(chunk_id, distance=0.75, restricts=None, numeric_restricts=None, feature_vector=None):
    n = MagicMock()
    n.id = chunk_id
    n.distance = distance
    n.restricts = restricts or []
    n.numeric_restricts = numeric_restricts or []
    n.feature_vector = feature_vector or [0.1] * 768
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
    endpoint.find_neighbors.return_value = [neighbors]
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
# query_psc_semantic — must pass psc_network
# ---------------------------------------------------------------------------


class TestQueryPscSemantic:
    @patch("query_psc.print_results")
    @patch("query_psc.embed_query")
    def test_calls_find_neighbors_with_psc_network(
        self, mock_embed, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding

        query_psc_semantic(mock_endpoint, "test query", chunk_lookup)

        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["deployed_index_id"] == PSC_DEPLOYED_INDEX_ID
        assert kwargs["queries"] == [fake_embedding]
        assert kwargs["num_neighbors"] == 5
        assert kwargs["psc_network"] == PSC_NETWORK
        assert "filter" not in kwargs
        mock_print.assert_called_once()


# ---------------------------------------------------------------------------
# query_psc_with_token_filter — filters + psc_network
# ---------------------------------------------------------------------------


class TestQueryPscWithTokenFilter:
    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_category_filter_with_psc(
        self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_psc_with_token_filter(mock_endpoint, "test", chunk_lookup, category="api-reference")

        mock_ns.assert_called_once_with("category", allow_tokens=["api-reference"])
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] == [sentinel]
        assert kwargs["psc_network"] == PSC_NETWORK

    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_entity_filter_with_psc(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_psc_with_token_filter(mock_endpoint, "test", chunk_lookup, entity="JWT")

        mock_ns.assert_called_once_with("entity", allow_tokens=["JWT"])
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["psc_network"] == PSC_NETWORK

    @patch("query_psc.print_results")
    @patch("query_psc.Namespace")
    @patch("query_psc.embed_query")
    def test_multiple_filters_with_psc(
        self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding

        query_psc_with_token_filter(
            mock_endpoint, "test", chunk_lookup, category="guide", source_file="acme_sdk.md", entity="OAuth"
        )

        assert mock_ns.call_count == 3
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert len(kwargs["filter"]) == 3
        assert kwargs["psc_network"] == PSC_NETWORK


# ---------------------------------------------------------------------------
# query_psc_return_metadata — return_full_datapoint + psc_network
# ---------------------------------------------------------------------------


class TestQueryPscReturnMetadata:
    @patch("query_psc.embed_query")
    def test_passes_return_full_datapoint_and_psc_network(self, mock_embed, fake_embedding, capsys):
        mock_embed.return_value = fake_embedding

        neighbor = _make_neighbor(
            "acme_auth_api_chunk_0",
            0.85,
            restricts=[
                _make_restrict("source_file", ["acme_auth_api.md"]),
                _make_restrict("category", ["api-reference"]),
            ],
            numeric_restricts=[
                _make_numeric_restrict("chunk_index", 0),
            ],
            feature_vector=[0.1] * 768,
        )
        endpoint = MagicMock()
        endpoint.find_neighbors.return_value = [[neighbor]]

        query_psc_return_metadata(endpoint, "test query")

        kwargs = endpoint.find_neighbors.call_args.kwargs
        assert kwargs["return_full_datapoint"] is True
        assert kwargs["psc_network"] == PSC_NETWORK
        assert kwargs["deployed_index_id"] == PSC_DEPLOYED_INDEX_ID

        out = capsys.readouterr().out
        assert "acme_auth_api_chunk_0" in out
        assert "source_file" in out
        assert "acme_auth_api.md" in out

    @patch("query_psc.embed_query")
    def test_returned_neighbor_carries_metadata_via_psc(self, mock_embed, fake_embedding):
        """Core assertion: restricts and numeric_restricts are NOT None/empty
        when return_full_datapoint=True is used over PSC."""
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
        neighbor = _make_neighbor(
            "acme_auth_api_chunk_0",
            0.85,
            restricts=restricts,
            numeric_restricts=numeric_restricts,
            feature_vector=[0.1] * 768,
        )
        endpoint = MagicMock()
        endpoint.find_neighbors.return_value = [[neighbor]]

        query_psc_return_metadata(endpoint, "test query")

        result = endpoint.find_neighbors.return_value[0][0]

        assert result.id == "acme_auth_api_chunk_0"
        assert result.distance == 0.85

        assert result.restricts is not None
        assert len(result.restricts) == 3
        assert result.restricts[0].name == "source_file"
        assert result.restricts[0].allow_tokens == ["acme_auth_api.md"]
        assert result.restricts[1].name == "category"
        assert result.restricts[1].allow_tokens == ["api-reference"]
        assert result.restricts[2].name == "entity"
        assert result.restricts[2].allow_tokens == ["OAuth 2.0", "JWT"]

        assert result.numeric_restricts is not None
        assert len(result.numeric_restricts) == 3
        assert result.numeric_restricts[0].name == "chunk_index"
        assert result.numeric_restricts[0].value_int == 0
        assert result.numeric_restricts[2].name == "total_chunks"
        assert result.numeric_restricts[2].value_int == 4

        assert len(result.feature_vector) == 768

    @patch("query_psc.embed_query")
    def test_multiple_psc_results_with_metadata(self, mock_embed, fake_embedding, capsys):
        mock_embed.return_value = fake_embedding

        n1 = _make_neighbor(
            "acme_auth_api_chunk_0",
            0.85,
            restricts=[_make_restrict("category", ["api-reference"])],
            numeric_restricts=[_make_numeric_restrict("chunk_index", 0)],
        )
        n2 = _make_neighbor(
            "acme_troubleshooting_chunk_1",
            0.72,
            restricts=[_make_restrict("category", ["troubleshooting"])],
            numeric_restricts=[_make_numeric_restrict("chunk_index", 1)],
        )
        endpoint = MagicMock()
        endpoint.find_neighbors.return_value = [[n1, n2]]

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
    @patch("query_psc.get_psc_endpoint")
    @patch("query_psc.load_chunk_lookup")
    @patch("query_psc.vertexai")
    @patch("query_psc.aiplatform")
    def test_demo_mode(self, mock_aip, mock_vai, mock_load, mock_get_ep, mock_run, chunk_lookup):
        mock_load.return_value = chunk_lookup
        mock_get_ep.return_value = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")

        with patch.object(sys, "argv", ["query_psc.py"]):
            main()

        mock_aip.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_vai.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_load.assert_called_once()
        mock_get_ep.assert_called_once()
        mock_run.assert_called_once()

    @patch("query_psc.query_psc_semantic")
    @patch("query_psc.get_psc_endpoint")
    @patch("query_psc.load_chunk_lookup")
    @patch("query_psc.vertexai")
    @patch("query_psc.aiplatform")
    @patch("builtins.input", side_effect=["How do I auth?", "quit"])
    def test_interactive_mode(
        self, mock_input, mock_aip, mock_vai, mock_load, mock_get_ep, mock_semantic, chunk_lookup
    ):
        mock_load.return_value = chunk_lookup
        mock_get_ep.return_value = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")

        with patch.object(sys, "argv", ["query_psc.py", "--interactive"]):
            main()

        assert mock_semantic.call_count == 1
