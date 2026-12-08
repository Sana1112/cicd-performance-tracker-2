from mlkit import plots


def test_confusion_figure_is_saved(tmp_path):
    path = tmp_path / "confusion.png"
    plots.confusion_figure([0, 1, 1, 0], [0, 1, 0, 0], path)
    assert path.exists()


def test_accuracy_bars_are_saved(tmp_path):
    path = tmp_path / "bars.png"
    plots.accuracy_bars(["a", "b"], [0.8, 0.9], path)
    assert path.stat().st_size > 0


def test_plot_file_is_a_png(tmp_path):
    path = tmp_path / "bars.png"
    plots.accuracy_bars(["a"], [0.5], path)
    assert path.read_bytes()[:4] == b"\x89PNG"
