# Copyright (c) 2026 Massachusetts Institute of Technology
# SPDX-License-Identifier: MIT
import os
from pathlib import Path

import equine as eq
import pytest
import torch

from equine_webapp.tests.utils import post_graphql, upload
from equine_webapp.utils import SERVER_CONFIG

START_TRAINING = """
    mutation Test {
      startTraining(episodes: 1, sampleFilenames: ["train.csv"], embedModelName: "embed", newModelName: "trained", trainModelType: "EquineGP") {
        success
      }
    }
"""


@pytest.fixture()
def model_file(client):
    """The place of the trained model, which has an older model"""
    upload(client, "uploadFile", "train.csv", b"a,b,labels\n" + b"1,2,0\n-1,3,1\n4,-2,2\n" * 40)
    folder = Path(SERVER_CONFIG.MODEL_FOLDER_PATH)
    torch.jit.script(torch.nn.Linear(2, 3)).save(folder / "embed.jit")
    (folder / "trained.eq").write_bytes(b"older model")
    yield folder / "trained.eq"
    (folder / "embed.jit").unlink()
    (folder / "trained.eq").unlink()


@pytest.mark.parametrize("fails", [False, True])
def test_a_trained_model_replaces_an_older_one_once_it_is_complete(client, model_file, monkeypatch, fails):
    seen, save = [], eq.EquineGP.save

    def watched_save(model, path):
        save(model, path)
        seen.append(model_file.read_bytes())
        if fails:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(eq.EquineGP, "save", watched_save)
    files = sorted(os.listdir(model_file.parent))
    response = post_graphql(client, START_TRAINING)
    assert seen == [b"older model"] and sorted(os.listdir(model_file.parent)) == files
    if fails:
        assert "No space left" in response["errors"][0]["message"] and model_file.read_bytes() == b"older model"
    else:
        assert response["data"]["startTraining"]["success"]
        assert eq.load_equine_model(str(model_file)).num_outputs == 3
