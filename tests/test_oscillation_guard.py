"""重规划防震荡测试：同一参数来回调整时要么换方向，要么提前收手。

覆盖三件事：
1. 与历史完全相同的方案会被识别为「重复」；
2. 同一模型参数被来回推（如树深 12→10→8→10）会被识别为「震荡」；
3. 命中震荡时能换出一个合法且没试过的参数方向；换不出来时整条 run 提前停止，
   在 trace 里留下 plan_stalled、在 summary 里留下 stop_reason。
"""
import json
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from autolab.agent.graph import _escape_plan, _plan_record, _stall_reason, run_agent
from autolab.config import load_task_config, load_whitelist
from autolab.schemas import ExperimentPlan, TaskSpec


def _plan(kind: str, params: dict, ops=None) -> ExperimentPlan:
    return ExperimentPlan.from_dict(
        {
            "plan_id": "p_test",
            "source": "attribution",
            "ops": ops or [{"op": "onehot", "params": {"max_categories": 20}}, {"op": "scale_standard"}],
            "model": {"kind": kind, "params": params},
            "eval": {"n_splits": 5, "seed": 42},
        }
    )


class StallReasonTest(unittest.TestCase):
    def test_repeat_plan_detected(self):
        plan = _plan("random_forest", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 1})
        executed = [_plan_record(plan, 1)]
        reason, evidence = _stall_reason(plan.copy_with_id("attribution"), executed)
        self.assertIn("完全相同", reason)
        self.assertEqual(evidence["kind"], "repeat")
        self.assertEqual(evidence["repeat_of_round"], 1)

    def test_oscillation_detected(self):
        executed = [
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 1}), 1),
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2}), 2),
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3}), 3),
        ]
        candidate = _plan("random_forest", {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5})
        reason, evidence = _stall_reason(candidate, executed)
        self.assertIn("max_depth", reason)
        self.assertEqual(evidence["kind"], "oscillation")
        self.assertEqual(evidence["param"], "max_depth")

    def test_no_stall_when_param_moves_forward(self):
        executed = [
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 8}), 1),
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 10}), 2),
        ]
        candidate = _plan("random_forest", {"n_estimators": 300, "max_depth": 14})
        reason, evidence = _stall_reason(candidate, executed)
        self.assertEqual(reason, "")
        self.assertEqual(evidence, {})

    def test_escape_changes_untried_direction(self):
        task = TaskSpec.from_dict(load_task_config("t1_demo"))
        whitelist = load_whitelist()
        current = _plan("random_forest", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 1})
        executed = [
            _plan_record(current, 1),
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2}), 2),
            _plan_record(_plan("random_forest", {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 5}), 3),
        ]
        escaped = _escape_plan(current, executed, task, whitelist)
        self.assertIsNotNone(escaped)
        self.assertEqual(escaped.model["kind"], "random_forest")
        self.assertNotEqual(escaped.fingerprint(), current.fingerprint())
        self.assertTrue(escaped.notes.startswith("振荡规避"))


class _TempWorkspaceCase(unittest.TestCase):
    """跑完整 run_agent 的用例共用：临时轨迹/报告/DB 目录。"""

    def setUp(self):
        # 用工作区内的临时目录：Windows 沙箱下系统 temp 目录可能不可写。
        self.tmp = tempfile.mkdtemp(prefix=".tmp_stall_", dir=os.getcwd())
        self.traces = pathlib.Path(self.tmp) / "traces"
        self.reports = pathlib.Path(self.tmp) / "reports"
        self.db_path = os.path.join(self.tmp, "test.sqlite3")
        self.patches = [
            mock.patch("autolab.config.TRACE_DIR", self.traces),
            mock.patch("autolab.config.REPORT_DIR", self.reports),
            mock.patch("autolab.config.DB_PATH", self.db_path),
        ]
        self._started = []
        for patcher in self.patches:
            self._started.append(patcher.start())
        from autolab.store import db
        db.init_db(self.db_path)

    def tearDown(self):
        for patcher in self.patches:
            patcher.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)


class StallStopsRunTest(_TempWorkspaceCase):
    """归因一直给出同一个方案时，不应该空转到最大轮次。"""

    def test_identical_replan_stops_early(self):
        from autolab.agent import graph

        original_replan = graph.replan

        def always_same_plan(plan, causes, task):
            return plan.copy_with_id("attribution")

        with mock.patch.object(graph, "replan", side_effect=always_same_plan):
            summary = run_agent(
                TaskSpec.from_dict(load_task_config("t1_demo")),
                use_llm=False,
                max_rounds=5,
                recipe_lookup=False,
                transfer_lookup=False,
            )
        self.assertIsNotNone(original_replan)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["rounds_used"], 1)
        self.assertTrue(summary["stop_reason"])
        self.assertIn("完全相同", summary["stop_reason"])

        trace_path = summary["trace_path"]
        nodes = []
        with open(trace_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    nodes.append(json.loads(line)["node"])
        self.assertIn("plan_stalled", nodes)
        self.assertIn("done", nodes)


class StagnationStopTest(_TempWorkspaceCase):
    """阈值不可能达到时，连续几轮没有提升就应该提前停止，而不是耗满轮次。"""

    def test_stagnation_stops_before_max_rounds(self):
        config = dict(load_task_config("t1_demo"))
        config["threshold"] = 0.99  # 故意设成达不到，逼出多轮不提升
        summary = run_agent(
            TaskSpec.from_dict(config),
            use_llm=False,
            max_rounds=8,
            recipe_lookup=False,
            transfer_lookup=False,
        )
        self.assertFalse(summary["passed"])
        self.assertLess(summary["rounds_used"], 8)
        self.assertTrue(summary["stop_reason"])
        self.assertIn("没有提升", summary["stop_reason"])
        self.assertEqual(summary["stop_evidence"]["kind"], "stagnation")

        nodes = []
        with open(summary["trace_path"], encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    nodes.append(json.loads(line)["node"])
        self.assertIn("plan_stalled", nodes)
        self.assertIn("done", nodes)

        report = pathlib.Path(summary["report_md"]).read_text(encoding="utf-8")
        self.assertIn("提前停止", report)


if __name__ == "__main__":
    unittest.main()
