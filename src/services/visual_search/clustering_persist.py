"""The files the FAISS cluster indexes left on disk.

The clustering service that wrote them is gone (the record clusters by runs); the face purge still
names and removes what an upgraded deployment may hold under ``index_dir``.
"""

from pathlib import Path

from src.config.cluster_index import ClusterIndex


def index_files(index_dir: Path, index_name: ClusterIndex) -> tuple[Path, ...]:
    """Every file one index owns on disk: the saved index and metadata, and the temp names a
    save writes before renaming (a crash mid-save leaves them behind)."""
    name = index_name.value
    return (
        index_dir / f'{name}.index',
        index_dir / f'{name}.meta.json',
        index_dir / f'{name}.index.tmp',
        index_dir / f'{name}.meta.tmp.json',
    )
