"""ProteomicsLoader."""

from pathlib import Path

from celery.data.loaders.proteomics_loader import ProteomicsLoader


def test_proteomics_tsv(tmp_path: Path) -> None:
    p = tmp_path / "p.tsv"
    p.write_text("a\tb\tc\n1\t2.0\t3.0\n", encoding="utf-8")
    v = ProteomicsLoader(p).load().to_expression_vector(max_proteins=8)
    assert v.shape == (8,)
