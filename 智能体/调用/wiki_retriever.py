from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


CASE_ID_PATTERN = re.compile(r"案例编号[：:]\s*(SYN-\d+)")


@dataclass(frozen=True)
class WikiDocument:
    case_id: str
    source_file: str
    text: str


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_pdf(path: Path) -> WikiDocument:
    reader = PdfReader(path)
    text = _normalize_text("\n".join(page.extract_text() or "" for page in reader.pages))
    if not text:
        raise ValueError(f"Wiki PDF没有可提取文字：{path}")
    match = CASE_ID_PATTERN.search(text)
    case_id = match.group(1) if match else path.stem.split("_")[0]
    return WikiDocument(case_id=case_id, source_file=path.name, text=text)


def build_query(
    current: dict[str, Any],
    standard_lab: tuple[float, float, float],
    current_cmc: float,
) -> str:
    deviations = {
        axis: float(current[axis]) - target
        for axis, target in zip(("L", "a", "b"), standard_lab)
    }
    directions = [
        "偏亮" if deviations["L"] > 0 else "偏暗",
        "偏红" if deviations["a"] > 0 else "偏绿",
        "偏黄" if deviations["b"] > 0 else "偏蓝",
    ]
    largest_axis = max(deviations, key=lambda axis: abs(deviations[axis]))
    lightness = "高明度" if standard_lab[0] >= 70 else "中明度" if standard_lab[0] >= 45 else "低明度"
    return (
        f"喷油调色员工决策记录 {lightness} {' '.join(directions)} "
        f"最大偏差{largest_axis}轴 当前Lab L{current['L']:.2f} a{current['a']:.2f} b{current['b']:.2f} "
        f"目标Lab L{standard_lab[0]:.2f} a{standard_lab[1]:.2f} b{standard_lab[2]:.2f} "
        f"目标偏差 dL{deviations['L']:+.2f} da{deviations['a']:+.2f} db{deviations['b']:+.2f} "
        f"CMC{current_cmc:.3f} 决策原因 调整后 结果复盘"
    )


class WikiRetriever:
    """Small local RAG index for the synthetic employee-record PDFs."""

    def __init__(self, documents: list[WikiDocument]):
        if not documents:
            raise ValueError("LLM Wiki中没有可用PDF")
        self.documents = documents
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            min_df=1,
            sublinear_tf=True,
            norm="l2",
        )
        self.matrix = self.vectorizer.fit_transform(document.text for document in documents)

    @classmethod
    def from_directory(cls, directory: Path) -> "WikiRetriever":
        if not directory.is_dir():
            raise FileNotFoundError(f"找不到LLM Wiki目录：{directory}")
        paths = sorted(directory.glob("*.pdf"))
        if not paths:
            raise ValueError(f"LLM Wiki目录中没有PDF：{directory}")
        return cls([_extract_pdf(path) for path in paths])

    def retrieve(
        self,
        current: dict[str, Any],
        standard_lab: tuple[float, float, float],
        current_cmc: float,
        *,
        top_k: int = 5,
        max_chars: int = 2600,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        query = build_query(current, standard_lab, current_cmc)
        query_vector = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vector.T).toarray().ravel()
        count = min(top_k, len(self.documents))
        ranked_indices = np.argsort(-scores, kind="stable")[:count]
        return [
            {
                "case_id": self.documents[index].case_id,
                "similarity": round(float(scores[index]), 6),
                "source_file": self.documents[index].source_file,
                "content": self.documents[index].text[:max_chars],
            }
            for index in ranked_indices
        ]

    def __len__(self) -> int:
        return len(self.documents)
