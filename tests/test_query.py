"""Tests for query.py — all GCP services are mocked."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from config import (
    DEPLOYED_INDEX_ID,
    EMBEDDING_MODEL,
    ENDPOINT_DISPLAY_NAME,
    GCS_CHUNKS_PREFIX,
    PROJECT_ID,
    REGION,
)
from query import (
    embed_query,
    get_endpoint,
    load_chunk_lookup,
    main,
    print_results,
    query_combined,
    query_pure_semantic,
    query_return_metadata,
    query_with_numeric_filter,
    query_with_token_filter,
    run_demo_queries,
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
    @patch("query.storage.Client")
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

    @patch("query.storage.Client")
    def test_preserves_nested_structures(self, mock_client_cls):
        data = {"chunk_0": {"entities": ["A", "B"], "chunk_index": 3, "nested": {"key": "val"}}}
        mock_blob = MagicMock()
        mock_blob.download_as_text.return_value = json.dumps(data)
        mock_bucket = MagicMock()
        mock_bucket.blob.return_value = mock_blob
        mock_client_cls.return_value.bucket.return_value = mock_bucket

        result = load_chunk_lookup()

        assert result["chunk_0"]["entities"] == ["A", "B"]
        assert result["chunk_0"]["chunk_index"] == 3
        assert result["chunk_0"]["nested"]["key"] == "val"


# ---------------------------------------------------------------------------
# get_endpoint
# ---------------------------------------------------------------------------


class TestGetEndpoint:
    @patch("query.aiplatform.MatchingEngineIndexEndpoint")
    def test_found(self, mock_ep_cls):
        mock_listed = MagicMock()
        mock_listed.resource_name = "projects/123/locations/us-central1/indexEndpoints/456"
        mock_ep_cls.list.return_value = [mock_listed]
        mock_ep_cls.return_value = MagicMock()

        result = get_endpoint()

        mock_ep_cls.list.assert_called_once_with(filter=f'display_name="{ENDPOINT_DISPLAY_NAME}"')
        mock_ep_cls.assert_called_with(mock_listed.resource_name)
        assert result is mock_ep_cls.return_value

    @patch("query.aiplatform.MatchingEngineIndexEndpoint")
    def test_not_found_raises(self, mock_ep_cls):
        mock_ep_cls.list.return_value = []

        with pytest.raises(RuntimeError, match="No endpoint found"):
            get_endpoint()


# ---------------------------------------------------------------------------
# embed_query
# ---------------------------------------------------------------------------


class TestEmbedQuery:
    @patch("query.TextEmbeddingInput")
    @patch("query.TextEmbeddingModel")
    def test_returns_embedding_values(self, mock_model_cls, mock_input_cls, fake_embedding):
        mock_emb = MagicMock()
        mock_emb.values = fake_embedding
        mock_model = MagicMock()
        mock_model.get_embeddings.return_value = [mock_emb]
        mock_model_cls.from_pretrained.return_value = mock_model

        result = embed_query("test query")

        assert result == fake_embedding
        assert len(result) == 768
        mock_model_cls.from_pretrained.assert_called_once_with(EMBEDDING_MODEL)
        mock_input_cls.assert_called_once_with(text="test query", task_type="RETRIEVAL_QUERY")


# ---------------------------------------------------------------------------
# print_results
# ---------------------------------------------------------------------------


class TestPrintResults:
    def test_normal_output(self, capsys, chunk_lookup):
        neighbors = [_make_neighbor("acme_auth_api_chunk_0", 0.8500)]
        print_results([neighbors], chunk_lookup, "test query", "Test Mode")
        out = capsys.readouterr().out

        assert 'Query: "test query"' in out
        assert "Mode: Test Mode" in out
        assert "0.8500" in out
        assert "acme_auth_api_chunk_0" in out
        assert "acme_auth_api.md" in out
        assert "ACME Auth API Reference" in out
        assert "api-reference" in out
        assert "OAuth 2.0, JWT, API Key" in out

    def test_empty_results_list(self, capsys, chunk_lookup):
        print_results([], chunk_lookup, "test", "Test")
        assert "No results found" in capsys.readouterr().out

    def test_empty_inner_list(self, capsys, chunk_lookup):
        print_results([[]], chunk_lookup, "test", "Test")
        assert "No results found" in capsys.readouterr().out

    def test_missing_chunk_in_lookup(self, capsys):
        neighbors = [_make_neighbor("unknown_chunk_99", 0.50)]
        print_results([neighbors], {}, "test", "Test")
        out = capsys.readouterr().out

        assert "unknown_chunk_99" in out
        assert "N/A" in out


# ---------------------------------------------------------------------------
# query_pure_semantic
# ---------------------------------------------------------------------------


class TestQueryPureSemantic:
    @patch("query.print_results")
    @patch("query.embed_query")
    def test_calls_find_neighbors_without_filters(
        self, mock_embed, mock_print, mock_endpoint, chunk_lookup, fake_embedding
    ):
        mock_embed.return_value = fake_embedding

        query_pure_semantic(mock_endpoint, "test query", chunk_lookup)

        mock_endpoint.find_neighbors.assert_called_once_with(
            deployed_index_id=DEPLOYED_INDEX_ID,
            queries=[fake_embedding],
            num_neighbors=5,
        )
        mock_print.assert_called_once()


# ---------------------------------------------------------------------------
# query_with_token_filter
# ---------------------------------------------------------------------------


class TestQueryWithTokenFilter:
    @patch("query.print_results")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_category_filter(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_with_token_filter(mock_endpoint, "test", chunk_lookup, category="api-reference")

        mock_ns.assert_called_once_with("category", allow_tokens=["api-reference"])
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] == [sentinel]

    @patch("query.print_results")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_source_file_filter(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_with_token_filter(mock_endpoint, "test", chunk_lookup, source_file="acme_auth_api.md")

        mock_ns.assert_called_once_with("source_file", allow_tokens=["acme_auth_api.md"])
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] == [sentinel]

    @patch("query.print_results")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_entity_filter(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_ns.return_value = sentinel

        query_with_token_filter(mock_endpoint, "test", chunk_lookup, entity="JWT")

        mock_ns.assert_called_once_with("entity", allow_tokens=["JWT"])

    @patch("query.print_results")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_multiple_filters(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding

        query_with_token_filter(
            mock_endpoint, "test", chunk_lookup, category="guide", source_file="acme_sdk.md", entity="OAuth"
        )

        assert mock_ns.call_count == 3
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert len(kwargs["filter"]) == 3


# ---------------------------------------------------------------------------
# query_with_numeric_filter
# ---------------------------------------------------------------------------


class TestQueryWithNumericFilter:
    @patch("query.print_results")
    @patch("query.NumericNamespace")
    @patch("query.embed_query")
    def test_with_max_chunk_index(self, mock_embed, mock_nn, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        sentinel = MagicMock()
        mock_nn.return_value = sentinel

        query_with_numeric_filter(mock_endpoint, "test", chunk_lookup, max_chunk_index=2)

        mock_nn.assert_called_once_with(name="chunk_index", value_int=2, op="LESS_EQUAL")
        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["numeric_filter"] == [sentinel]

    @patch("query.print_results")
    @patch("query.embed_query")
    def test_without_max_chunk_index(self, mock_embed, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding

        query_with_numeric_filter(mock_endpoint, "test", chunk_lookup)

        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["numeric_filter"] == []


# ---------------------------------------------------------------------------
# query_combined
# ---------------------------------------------------------------------------


class TestQueryCombined:
    @patch("query.print_results")
    @patch("query.NumericNamespace")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_both_filters(self, mock_embed, mock_ns, mock_nn, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding
        ns_sentinel = MagicMock()
        nn_sentinel = MagicMock()
        mock_ns.return_value = ns_sentinel
        mock_nn.return_value = nn_sentinel

        query_combined(mock_endpoint, "test", chunk_lookup, category="troubleshooting", max_chunk_index=3)

        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] == [ns_sentinel]
        assert kwargs["numeric_filter"] == [nn_sentinel]

    @patch("query.print_results")
    @patch("query.Namespace")
    @patch("query.embed_query")
    def test_category_only(self, mock_embed, mock_ns, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding

        query_combined(mock_endpoint, "test", chunk_lookup, category="guide")

        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] is not None
        assert kwargs["numeric_filter"] is None

    @patch("query.print_results")
    @patch("query.embed_query")
    def test_no_filters(self, mock_embed, mock_print, mock_endpoint, chunk_lookup, fake_embedding):
        mock_embed.return_value = fake_embedding

        query_combined(mock_endpoint, "test", chunk_lookup)

        kwargs = mock_endpoint.find_neighbors.call_args.kwargs
        assert kwargs["filter"] is None
        assert kwargs["numeric_filter"] is None


# ---------------------------------------------------------------------------
# query_return_metadata
# ---------------------------------------------------------------------------


class TestQueryReturnMetadata:
    @patch("query.embed_query")
    def test_return_full_datapoint_and_output(self, mock_embed, fake_embedding, capsys):
        mock_embed.return_value = fake_embedding

        neighbor = _make_neighbor(
            "acme_auth_api_chunk_0",
            0.85,
            restricts=[
                _make_restrict("source_file", ["acme_auth_api.md"]),
                _make_restrict("category", ["api-reference"]),
                _make_restrict("entity", ["OAuth 2.0", "JWT"]),
            ],
            numeric_restricts=[
                _make_numeric_restrict("chunk_index", 0),
                _make_numeric_restrict("char_offset", 0),
            ],
            feature_vector=[0.1] * 768,
        )
        endpoint = MagicMock()
        endpoint.find_neighbors.return_value = [[neighbor]]

        query_return_metadata(endpoint, "test query")

        kwargs = endpoint.find_neighbors.call_args.kwargs
        assert kwargs["return_full_datapoint"] is True
        assert kwargs["num_neighbors"] == 5

        out = capsys.readouterr().out
        assert "acme_auth_api_chunk_0" in out
        assert "0.8500" in out
        assert "source_file" in out
        assert "acme_auth_api.md" in out
        assert "category" in out
        assert "api-reference" in out
        assert "chunk_index" in out
        assert "768" in out

    @patch("query.embed_query")
    def test_returned_neighbor_carries_metadata(self, mock_embed, fake_embedding):
        """Verify the mock mirrors the real SDK: restricts and numeric_restricts
        are populated on each MatchNeighbor when return_full_datapoint=True."""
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

        query_return_metadata(endpoint, "test query")

        result = endpoint.find_neighbors.return_value[0][0]

        assert result.id == "acme_auth_api_chunk_0"
        assert result.distance == 0.85

        assert len(result.restricts) == 3
        assert result.restricts[0].name == "source_file"
        assert result.restricts[0].allow_tokens == ["acme_auth_api.md"]
        assert result.restricts[1].name == "category"
        assert result.restricts[1].allow_tokens == ["api-reference"]
        assert result.restricts[2].name == "entity"
        assert result.restricts[2].allow_tokens == ["OAuth 2.0", "JWT"]

        assert len(result.numeric_restricts) == 3
        assert result.numeric_restricts[0].name == "chunk_index"
        assert result.numeric_restricts[0].value_int == 0
        assert result.numeric_restricts[1].name == "char_offset"
        assert result.numeric_restricts[1].value_int == 0
        assert result.numeric_restricts[2].name == "total_chunks"
        assert result.numeric_restricts[2].value_int == 4

        assert len(result.feature_vector) == 768

    @patch("query.embed_query")
    def test_multiple_results_with_metadata(self, mock_embed, fake_embedding, capsys):
        """Verify multiple neighbors each carry their own metadata."""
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

        query_return_metadata(endpoint, "test query")

        out = capsys.readouterr().out
        assert "Result 1" in out
        assert "Result 2" in out
        assert "api-reference" in out
        assert "troubleshooting" in out
        assert "acme_auth_api_chunk_0" in out
        assert "acme_troubleshooting_chunk_1" in out


# ---------------------------------------------------------------------------
# run_demo_queries
# ---------------------------------------------------------------------------


class TestRunDemoQueries:
    @patch("query.query_return_metadata")
    @patch("query.query_combined")
    @patch("query.query_with_numeric_filter")
    @patch("query.query_with_token_filter")
    @patch("query.query_pure_semantic")
    def test_calls_all_demo_functions(self, mock_semantic, mock_token, mock_numeric, mock_combined, mock_metadata):
        endpoint = MagicMock()
        chunk_lookup = {}

        run_demo_queries(endpoint, chunk_lookup)

        assert mock_semantic.call_count == 1
        assert mock_token.call_count == 3
        assert mock_numeric.call_count == 1
        assert mock_combined.call_count == 1
        assert mock_metadata.call_count == 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


class TestMain:
    @patch("query.run_demo_queries")
    @patch("query.get_endpoint")
    @patch("query.load_chunk_lookup")
    @patch("query.vertexai")
    @patch("query.aiplatform")
    def test_demo_mode(self, mock_aip, mock_vai, mock_load, mock_get_ep, mock_run, chunk_lookup):
        mock_load.return_value = chunk_lookup
        mock_get_ep.return_value = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")

        with patch.object(sys, "argv", ["query.py"]):
            main()

        mock_aip.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_vai.init.assert_called_once_with(project=PROJECT_ID, location=REGION)
        mock_load.assert_called_once()
        mock_get_ep.assert_called_once()
        mock_run.assert_called_once()

    @patch("query.query_pure_semantic")
    @patch("query.get_endpoint")
    @patch("query.load_chunk_lookup")
    @patch("query.vertexai")
    @patch("query.aiplatform")
    @patch("builtins.input", side_effect=["How do I auth?", "quit"])
    def test_interactive_mode(
        self, mock_input, mock_aip, mock_vai, mock_load, mock_get_ep, mock_semantic, chunk_lookup
    ):
        mock_load.return_value = chunk_lookup
        mock_get_ep.return_value = MagicMock(resource_name="projects/123/locations/us-central1/indexEndpoints/456")

        with patch.object(sys, "argv", ["query.py", "--interactive"]):
            main()

        assert mock_semantic.call_count == 1
        mock_semantic.assert_called_once()
