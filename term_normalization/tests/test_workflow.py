import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd
from tcm_terms.cli import execute, parse_response, parser, validate


class FakeClient:
    def __init__(self, handler):
        self.calls = 0
        self.handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        batch = json.loads(kwargs["messages"][1]["content"])
        result = self.handler(batch, self.calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(result, ensure_ascii=False)))])


def split_result(batch, calls):
    return {"filtered_out": [], "split_results": [{"original_term": x, "split_units": [{"unit": x, "dimension": "人体部位", "note": "示例"}]} for x in batch]}


def norm_result(batch, calls):
    return {"normalized_results": [{"original_unit": x["original_unit"], "dimension": "人体部位", "alternatives": [{"term": f"候选{i}", "score": 5 - i % 5} for i in range(1, 6)]} for x in batch]}


class WorkflowTests(unittest.TestCase):
    def test_pipeline_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "terms.csv"
            source.write_text("古籍中药功效术语\n补肠\n补胃\n补胃\n", encoding="utf-8")
            args = parser().parse_args(["split", "--input", str(source), "--output-dir", str(root / "split"), "--batch-size", "1", "--sleep", "0", "--retries", "1"])
            def fail_second(batch, calls):
                if batch == ["补胃"]:
                    raise RuntimeError("simulated failure")
                return split_result(batch, calls)
            client = FakeClient(fail_second)
            self.assertEqual(execute(args, client), 1)
            self.assertEqual(client.calls, 2)
            self.assertEqual(len(pd.read_excel(root / "split/split.xlsx")), 1)
            resumed = FakeClient(split_result)
            self.assertEqual(execute(args, resumed), 0)
            self.assertEqual(resumed.calls, 1)
            self.assertEqual(len(pd.read_excel(root / "split/split.xlsx")), 2)
            normal = parser().parse_args(["normalize", "--input", str(root / "split/split.xlsx"), "--output-dir", str(root / "normal"), "--sleep", "0"])
            self.assertEqual(execute(normal, FakeClient(norm_result)), 0)
            result = pd.read_excel(root / "normal/normalize.xlsx")
            self.assertEqual(len(result), 2)
            self.assertEqual(result.iloc[0]["备选1"], "候选1")
            args.batch_size = 2
            with self.assertRaisesRegex(ValueError, "不一致"):
                execute(args, FakeClient(split_result))

    def test_validation_and_json(self):
        self.assertEqual(parse_response('```json\n{"a": 1}\n```'), {"a": 1})
        with self.assertRaises(ValueError):
            validate({"normalized_results": []}, "normalize", [{"original_unit": "补肠"}])
        with self.assertRaises(ValueError):
            validate({"split_results": [], "filtered_out": []}, "split", ["补肠"])
        with self.assertRaises(ValueError):
            validate({"split_results": [{"original_term": "无关", "split_units": [{"unit": "x"}]}], "filtered_out": []}, "split", ["补肠"])

    def test_combined_output_and_cross_mode_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "terms.csv"
            source.write_text("古籍中药功效术语\n补肠\n", encoding="utf-8")
            result = {"filtered_out": [], "split_terms": [{"original_term": "补肠", "split_units": [{"unit": "补肠"}]}], "normalized_units": [{"unit": "补肠", "standard_term": "补肠", "alternatives": ["一", "二"]}]}
            args = parser().parse_args(["combined", "--input", str(source), "--output-dir", str(root / "out"), "--sleep", "0"])
            self.assertEqual(execute(args, FakeClient(lambda batch, calls: result)), 0)
            self.assertEqual(pd.read_excel(root / "out/combined_normalize.xlsx").iloc[0]["备选1"], "一")
            other = parser().parse_args(["split", "--input", str(source), "--output-dir", str(root / "out")])
            with self.assertRaisesRegex(ValueError, "相同的输出文件"):
                execute(other, FakeClient(split_result))


if __name__ == "__main__":
    unittest.main()
