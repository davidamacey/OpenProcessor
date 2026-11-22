"""Fixtures of the OpenSearch lifecycle tests."""

from __future__ import annotations

import pytest

from tests.opensearch.fake_cluster import FakeCluster, FakeGlobalClient


@pytest.fixture
def cluster() -> FakeCluster:
    return FakeCluster()


@pytest.fixture
def global_client(cluster: FakeCluster) -> FakeGlobalClient:
    return FakeGlobalClient(cluster)
