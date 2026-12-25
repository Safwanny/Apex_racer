from unittest.mock import Mock

from apex import load


def test_nested_worker_keeps_inherited_niceness(monkeypatch):
    process = Mock()
    monkeypatch.setattr(load.psutil, "WINDOWS", False)
    monkeypatch.setattr(load.psutil, "Process", lambda: process)
    for inherited in (10, 15, 19):
        process.nice.reset_mock()
        process.nice.return_value = inherited
        load.low_priority()
        process.nice.assert_called_once_with()
    process.nice.return_value = 0
    load.low_priority(15)
    process.nice.assert_called_with(15)
