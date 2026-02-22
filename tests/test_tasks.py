"""Tests for benchmark tasks."""
from quantnet.tasks import get_task, list_tasks, TASKS


class TestTasks:
    def test_registry_populated(self):
        assert len(TASKS) >= 5

    def test_get_task(self):
        t = get_task("config_parsing")
        assert t is not None
        assert len(t.samples) >= 5

    def test_get_unknown(self):
        assert get_task("nonexistent") is None

    def test_list_all_tasks(self):
        tasks = list_tasks()
        assert len(tasks) >= 5

    def test_list_by_category(self):
        parsing = list_tasks("parsing")
        assert all(t.category == "parsing" for t in parsing)

    def test_all_tasks_have_samples(self):
        for task in TASKS.values():
            assert len(task.samples) >= 5, f"Task {task.name} has too few samples"

    def test_all_tasks_have_metric(self):
        for task in TASKS.values():
            assert task.metric in ("accuracy", "f1", "exact_match", "bleu")

    def test_task_len(self, config_task):
        assert len(config_task) == len(config_task.samples)
