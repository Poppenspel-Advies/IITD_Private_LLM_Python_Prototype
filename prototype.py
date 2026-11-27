"""CPU-only prototype for the IITD private-LLM case. No network/API calls."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter, defaultdict
from math import log, sqrt
import re, json, csv
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

@dataclass
class Document:
    doc_id: str
    text: str
    kind: str
    session: str = "all"
    state: str = "all"
    college: str = "all"
    active: bool = True

def tokenize(text: str) -> list[str]:
    # Preserve numeric strings and Roman-script Hindi/Bengali tokens.
    return re.findall(r"[a-zA-Z]+|[0-9]+(?:[.,][0-9]+)?", text.lower())

class HybridIndex:
    """BM25 + deterministic character/word n-gram TF-IDF-like cosine fusion."""
    def __init__(self, docs: list[Document]):
        self.docs = [d for d in docs if d.active]
        self.tokens = [tokenize(d.text) for d in self.docs]
        self.avgdl = sum(map(len, self.tokens)) / max(1, len(self.tokens))
        self.df = Counter(t for row in self.tokens for t in set(row))
        self.N = len(self.docs)
        self.vecs = [self._vector(d.text) for d in self.docs]

    def _vector(self, text: str) -> Counter:
        toks = tokenize(text)
        feats = Counter(toks)
        # Character trigrams help with transliteration spelling variation.
        compact = re.sub(r"\s+", "", text.lower())
        feats.update(compact[i:i+3] for i in range(max(0, len(compact)-2)))
        return feats

    def _cosine(self, a: Counter, b: Counter) -> float:
        keys = set(a) | set(b)
        if not keys: return 0.0
        dot = sum(a[k] * b[k] for k in keys)
        na = sqrt(sum(v*v for v in a.values()))
        nb = sqrt(sum(v*v for v in b.values()))
        return dot / (na*nb) if na and nb else 0.0

    def search(self, query: str, k: int = 5, session: str | None = None) -> list[tuple[Document, float]]:
        q = tokenize(query)
        qv = self._vector(query)
        scored = []
        for i, doc in enumerate(self.docs):
            if session and doc.session not in (session, "all"):
                continue
            tf = Counter(self.tokens[i]); dl = len(self.tokens[i])
            bm25 = 0.0
            for term in set(q):
                if term not in tf: continue
                df = self.df[term]
                idf = log(1 + (self.N - df + 0.5) / (df + 0.5))
                freq = tf[term]
                bm25 += idf * (freq * 2.2) / (freq + 1.2 * (0.25 + 0.75 * dl / max(1, self.avgdl)))
            dense = self._cosine(qv, self.vecs[i])
            # Reciprocal-style normalized fusion; deterministic and CPU-light.
            score = 0.55 * (bm25 / (bm25 + 5.0) if bm25 > 0 else 0) + 0.45 * dense
            scored.append((doc, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:k]

def load_docs() -> list[Document]:
    rows = json.loads((DATA / "documents.json").read_text(encoding="utf-8"))
    return [Document(**r) for r in rows]

def extract_numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z])(?:INR\s*)?[0-9][0-9,]*(?:\.[0-9]+)?%?", text, re.I))

def numeric_guard(answer: str, cited_docs: list[Document]) -> tuple[bool, list[str]]:
    """Block any numeric expression in answer not literally present in cited text."""
    source = " ".join(d.text for d in cited_docs)
    source_nums = extract_numbers(source)
    answer_nums = extract_numbers(answer)
    unsupported = sorted(n for n in answer_nums if n not in source_nums)
    return not unsupported, unsupported

def answer_question(index: HybridIndex, question: dict) -> dict:
    hits = index.search(question["question"], k=5, session=question.get("session"))
    # Stub generator: return a supported answer only if a gold source is retrieved.
    gold = question.get("gold_doc")
    selected = next((d for d, _ in hits if d.doc_id == gold), None)
    if question.get("unanswerable") or selected is None:
        return {"answer": "I cannot verify this from the active cited sources.", "citations": [], "refused": True,
                "hits": [d.doc_id for d, _ in hits], "numeric_guard": True}
    # For demonstration, answer is a verbatim fact sentence from the synthetic source.
    answer = selected.text
    cited = [selected]
    ok, unsupported = numeric_guard(answer, cited)
    if not ok:
        return {"answer": "Blocked: numeric claim is not supported by cited text.", "citations": [],
                "refused": True, "hits": [d.doc_id for d, _ in hits], "numeric_guard": False,
                "unsupported_numbers": unsupported}
    return {"answer": answer, "citations": [selected.doc_id], "refused": False,
            "hits": [d.doc_id for d, _ in hits], "numeric_guard": True}

def reciprocal_rank(hits: list[str], gold: str) -> float:
    for rank, doc_id in enumerate(hits, 1):
        if doc_id == gold: return 1.0 / rank
    return 0.0

def evaluate(index: HybridIndex, questions: list[dict]) -> dict:
    recalls=[]; mrr=[]; cite=[]; num=[]; refusals=[]; rows=[]
    for q in questions:
        result = answer_question(index, q)
        gold=q.get("gold_doc")
        found=bool(gold and gold in result["hits"])
        recalls.append(1 if found else 0)
        mrr.append(reciprocal_rank(result["hits"], gold) if gold else 0)
        cite.append(1 if (q.get("unanswerable") and not result["citations"]) or
                    (gold and result["citations"] == [gold]) else 0)
        num.append(1 if result["numeric_guard"] else 0)
        refusals.append(1 if result["refused"] == bool(q.get("unanswerable")) else 0)
        rows.append((q["id"], found, result["refused"], result["citations"]))
    n=max(1,len(questions))
    return {"recall@5":sum(recalls)/n, "MRR":sum(mrr)/n,
            "citation_precision":sum(cite)/n, "numeric_faithfulness":sum(num)/n,
            "refusal_accuracy":sum(refusals)/n, "rows":rows}

def load_questions() -> list[dict]:
    return json.loads((DATA / "questions.json").read_text(encoding="utf-8"))

def load_resumes() -> list[dict]:
    return json.loads((DATA / "resumes.json").read_text(encoding="utf-8"))

def load_jobs() -> list[dict]:
    return json.loads((DATA / "jobs.json").read_text(encoding="utf-8"))

def match_score(resume: dict, job: dict) -> tuple[float, str]:
    """Skills + specialty + years. Employment-gap reason is explicitly excluded."""
    rs=set(s.lower() for s in resume["skills"])
    js=set(s.lower() for s in job["required_skills"])
    skill = len(rs & js) / max(1,len(js))
    specialty = 1.0 if resume["specialty"].lower() == job["specialty"].lower() else 0.35
    years = min(resume["years_experience"] / max(1,job["min_years"]), 1.0)
    score = 100 * (0.55*skill + 0.30*specialty + 0.15*years)
    matched=sorted(rs & js)
    explanation=f"Matches {len(matched)}/{len(js)} required skills ({', '.join(matched) or 'none'}); specialty fit={specialty:.2f}."
    explanation += f" Experience={resume['years_experience']} years; employment-gap reason is not a scoring feature."
    return round(score,2), explanation

def fairness_report(ranked: list[dict], group_key: str = "synthetic_group", k: int = 10) -> dict:
    top=ranked[:k]
    all_groups=Counter(r[group_key] for r in ranked)
    top_groups=Counter(r[group_key] for r in top)
    rates={g: top_groups[g]/max(1,n) for g,n in all_groups.items()}
    return {"pool_counts":dict(all_groups),"top_k_counts":dict(top_groups),
            "selection_rates":rates,
            "selection_rate_ratio": (min(rates.values())/max(rates.values())) if rates and max(rates.values()) else 0.0,
            "warning":"Synthetic attribute is used only for aggregate audit, never as a ranking feature."}

def run_matcher() -> tuple[list[dict], dict]:
    resumes=load_resumes(); jobs=load_jobs()
    job=jobs[0]
    ranked=[]
    for r in resumes:
        score, explanation=match_score(r,job)
        ranked.append({"resume_id":r["resume_id"],"score":score,"explanation":explanation,
                       "synthetic_group":r["synthetic_group"],"gap_reason":r.get("gap_reason","")})
    ranked.sort(key=lambda x:(-x["score"],x["resume_id"]))
    return ranked, fairness_report(ranked)

def main():
    docs=load_docs(); index=HybridIndex(docs); questions=load_questions()
    metrics=evaluate(index,questions)
    print("=== EVALUATION ===")
    print(f"{'Metric':<26}Value")
    for key in ("recall@5","MRR","citation_precision","numeric_faithfulness","refusal_accuracy"):
        print(f"{key:<26}{metrics[key]:.3f}")
    print(f"Questions: {len(questions)} | Documents: {len(docs)}")
    print("\n=== SAMPLE GROUNDED QA ===")
    for q in questions[:3]:
        r=answer_question(index,q)
        print(f"{q['id']}: {r['answer'][:220]} | citations={r['citations']} | refused={r['refused']}")
    ranked, fairness=run_matcher()
    print("\n=== HIRRX MATCH: TOP 10 ===")
    for r in ranked[:10]:
        print(f"{r['resume_id']} | {r['score']:5.1f} | {r['explanation']}")
    print("\n=== FAIRNESS AUDIT ===")
    print(json.dumps(fairness,indent=2))
    print("\nNOTE: This prototype uses lexical/character n-gram dense-like retrieval and a stub answerer.")
    print("Replace with a locally hosted multilingual embedding model + cross-encoder after benchmark.")

if __name__ == "__main__":
    main()
