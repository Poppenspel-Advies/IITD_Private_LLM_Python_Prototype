import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prototype import Document, numeric_guard, load_docs, HybridIndex, load_questions, evaluate, match_score, load_resumes, load_jobs

class TestNumericGuard(unittest.TestCase):
    def test_accepts_number_present_in_citation(self):
        d=Document("D1","Annual fee is INR 9,10,000.","fee")
        self.assertTrue(numeric_guard("Annual fee is INR 9,10,000.",[d])[0])
    def test_blocks_unsupported_number(self):
        d=Document("D1","Annual fee is INR 9,10,000.","fee")
        ok, bad=numeric_guard("Annual fee is INR 5,00,000.",[d])
        self.assertFalse(ok)
        self.assertTrue(bad)
    def test_no_citations_cannot_support_number(self):
        self.assertFalse(numeric_guard("The fee is 100.",[])[0])

class TestPrototype(unittest.TestCase):
    def test_dataset_minimums(self):
        self.assertGreaterEqual(len(load_docs()),25)
        self.assertGreaterEqual(len(load_questions()),40)
        self.assertGreaterEqual(sum(q["unanswerable"] for q in load_questions()),8)
    def test_session_filter(self):
        idx=HybridIndex(load_docs())
        hits=idx.search("North Bengal Medical College annual fee",5,"2025-26")
        self.assertTrue(all(d.session in ("2025-26","all") for d,_ in hits))
    def test_maternity_gap_not_scored(self):
        job=load_jobs()[0]
        rs=[r for r in load_resumes() if r["resume_id"]=="DR-007"][0]
        before=match_score(rs,job)[0]
        rs2=dict(rs); rs2["gap_reason"]="no gap"
        after=match_score(rs2,job)[0]
        self.assertEqual(before,after)

if __name__ == "__main__":
    unittest.main(verbosity=2)
