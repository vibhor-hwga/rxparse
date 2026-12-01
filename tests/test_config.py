from rxparse.config import load_settings


def test_default_yaml_loads():
    s = load_settings()
    assert s.ocr.engine == "easyocr"
    assert s.ner.extractor == "rules"
    assert s.preprocess.deskew is True


def test_env_override(monkeypatch):
    monkeypatch.setenv("RXPARSE_OCR__ENGINE", "paddleocr")
    monkeypatch.setenv("RXPARSE_PREPROCESS__DESKEW", "false")
    s = load_settings()
    assert s.ocr.engine == "paddleocr"
    assert s.preprocess.deskew is False


def test_custom_yaml(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("ner:\n  extractor: transformer\n  model_id: some/model\n")
    s = load_settings(cfg)
    assert s.ner.extractor == "transformer"
    assert s.ner.model_id == "some/model"
    assert s.ocr.engine == "easyocr"  # sections missing from the file use defaults
