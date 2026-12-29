"""Tests for the crash-restart supervisor."""

from rfdetr_nano_resolution.supervise import run_with_restarts


def _runner(codes, ckpt, calls):
    def run(resume):
        calls.append(resume)
        ckpt.write_text("x")  # training writes a checkpoint before crashing
        return codes[len(calls) - 1]

    return run


def test_crash_then_success_resumes(tmp_path):
    ckpt, calls = tmp_path / "last.ckpt", []
    assert run_with_restarts(_runner([-11, 139, 0], ckpt, calls), ckpt, 5) == 0
    assert calls == [False, True, True]  # first attempt fresh, then resumed


def test_gives_up_after_max_restarts(tmp_path):
    ckpt, calls = tmp_path / "last.ckpt", []
    assert run_with_restarts(_runner([-11] * 10, ckpt, calls), ckpt, 2) == 1
    assert len(calls) == 3


def test_does_not_retry_ordinary_errors(tmp_path):
    ckpt, calls = tmp_path / "last.ckpt", []
    assert run_with_restarts(_runner([1, 0], ckpt, calls), ckpt, 5) == 1
    assert len(calls) == 1


def test_old_checkpoint_is_not_resumed(tmp_path):
    ckpt, calls = tmp_path / "last.ckpt", []
    ckpt.write_text("old run")

    def run(resume):
        calls.append(resume)
        return 0

    assert run_with_restarts(run, ckpt, 5) == 0
    assert calls == [False]


def test_crash_before_a_new_checkpoint_is_not_retried(tmp_path):
    ckpt, calls = tmp_path / "last.ckpt", []
    ckpt.write_text("old run")

    def run(resume):
        calls.append(resume)
        return -11  # crashes before saving anything

    assert run_with_restarts(run, ckpt, 5) == 1
    assert calls == [False]
