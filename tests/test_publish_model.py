import sys
import types

import pytest
import torch

from src import publish_model
from src.publish_model import example_folders, upload_examples


class FakeApi:
    def __init__(self):
        self.uploads = []

    def upload_folder(self, folder_path, path_in_repo, repo_id, **kwargs):
        self.uploads.append((path_in_repo, repo_id, kwargs))


def make_images(app_dir, *folders):
    for name in folders:
        (app_dir / name / "Apple___healthy").mkdir(parents=True)
        (app_dir / name / "Apple___healthy" / "0.jpg").write_bytes(b"jpg")


def test_example_folders_finds_both_folders(tmp_path):
    make_images(tmp_path, "examples", "class_examples")
    assert example_folders(tmp_path) == [tmp_path / "examples", tmp_path / "class_examples"]


def test_example_folders_stops_if_a_folder_is_missing(tmp_path):
    make_images(tmp_path, "examples")
    with pytest.raises(SystemExit, match="make_app_assets"):
        example_folders(tmp_path)


def test_example_folders_stops_if_a_folder_is_empty(tmp_path):
    make_images(tmp_path, "examples")
    (tmp_path / "class_examples").mkdir()
    with pytest.raises(SystemExit, match="class_examples"):
        example_folders(tmp_path)


def test_upload_examples_sends_only_jpgs_and_replaces_old_images(tmp_path):
    make_images(tmp_path, "examples", "class_examples")
    api = FakeApi()
    upload_examples(api, "user/plant-model", example_folders(tmp_path))
    assert [(name, repo) for name, repo, _ in api.uploads] == [
        ("examples", "user/plant-model"),
        ("class_examples", "user/plant-model"),
    ]
    for _, _, kwargs in api.uploads:
        assert kwargs["allow_patterns"] == "*.jpg"
        assert kwargs["delete_patterns"] == "*"


def test_main_checks_the_images_before_uploading_anything(monkeypatch, tmp_path):
    created = []
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = lambda: created.append("api")
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(publish_model, "APP_DIR", tmp_path)  # no images here
    with pytest.raises(SystemExit, match="make_app_assets"):
        publish_model.main(["--repo-id", "user/plant-model", "--checkpoint", "missing.pt", "--with-examples"])
    assert created == []  # stopped before the model or README were uploaded


def test_main_without_the_flag_does_not_need_the_images(monkeypatch, tmp_path):
    calls = []

    class FakeHfApi:
        def create_repo(self, *args, **kwargs):
            calls.append("create_repo")

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
            calls.append(path_in_repo)

        def upload_folder(self, **kwargs):
            calls.append(kwargs["path_in_repo"])

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setattr(publish_model, "APP_DIR", tmp_path)  # no images here
    checkpoint = tmp_path / "model.pt"
    torch.save({"arch": "cnn", "val_acc": 0.99, "model_kwargs": {}, "img_size": 128,
                "class_names": ["Apple___healthy"]}, checkpoint)
    publish_model.main(["--repo-id", "user/plant-model", "--checkpoint", str(checkpoint)])
    assert calls == ["create_repo", "cnn.pt", "README.md"]  # model and card only, no image folders


def test_card_explains_pretrained_false_on_resnet18():
    note = publish_model.architecture_note("resnet18", {"pretrained": False, "freeze_backbone": False})
    assert "Fine-tuned from ImageNet weights" in note


def test_card_has_no_note_for_other_models():
    assert publish_model.architecture_note("cnn", {}) == ""
    assert publish_model.architecture_note("resnet18", {"pretrained": True}) == ""



def test_main_puts_the_note_on_the_resnet18_card(monkeypatch, tmp_path):
    cards = {}

    class FakeHfApi:
        def create_repo(self, *args, **kwargs):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
            if path_in_repo == "README.md":
                cards["text"] = path_or_fileobj.decode()

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    checkpoint = tmp_path / "resnet18.pt"
    torch.save({"arch": "resnet18", "val_acc": 0.99, "img_size": 128, "class_names": ["Apple___healthy"],
                "model_kwargs": {"num_classes": 1, "pretrained": False, "freeze_backbone": False}}, checkpoint)
    publish_model.main(["--repo-id", "user/plant-model", "--checkpoint", str(checkpoint)])
    assert "pretrained=False, freeze_backbone=False). Fine-tuned from ImageNet weights" in cards["text"]
