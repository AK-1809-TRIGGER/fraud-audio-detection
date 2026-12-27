# Audio deepfake detection — inference integration experiment

**Status:** learning/integration adaptation of an existing public implementation, not a newly authored or independently trained deep learning model. The original project references [mlvanguards/fraud-audio-detection](https://github.com/mlvanguards/fraud-audio-detection) and the [Hyperplane article](https://thehyperplane.substack.com/p/audio-deepfake-fraud-detection-system). The existing MIT license credits Hyperplane (2025); retain that attribution. The exact upstream revision, scope of local modifications and permission to redistribute the included model and audio samples still need verification.

## Repository contents

| Area | Existing source |
| --- | --- |
| Interface | `src/main.py` (Streamlit upload interface for WAV/FLAC audio) |
| API | `api/api.py` (`POST /predict`, multipart field `file`) |
| Inference model | ResNet18 + bidirectional GRU + attention pooling in `src/models.py` and `models/CRNNWithAttn.py` |
| Preprocessing | Resampling to 16 kHz, segmentation, mel spectrograms and decibel conversion |
| Dependencies | `pyproject.toml`, `uv.lock`, and `api/requirement.txt` |

The repository uses existing model weights. No accuracy, precision, recall, training accomplishment, or real-world impact is claimed: no independent evaluation of the adapted version has been reproduced.

## Local run prerequisites (not independently tested)

The Streamlit entry point expects Python 3.11+, uv, PyTorch 2.7.0, TorchAudio 2.7.0, TorchVision 0.22.0, SoundFile, Streamlit, and a compatible trusted checkpoint. The API additionally requires FastAPI, Uvicorn and python-multipart. Dependency declarations for the API should be reconciled with all its imports before running.

After verification of the license, data permissions and trusted model checkpoint, the repository's existing Streamlit launch procedure is `uv sync` followed by `uv run streamlit run src/main.py` from the repository root.

Do not publicly expose the current API. Before deployment, review upload validation, temporary-file handling, resource limits, model compatibility and calibration. Do not use real or personal audio without appropriate permission.

## Limitations

The existing inference labels are experimental predictions, not proof of authenticity or fraud. The classifier has not been independently validated on current unseen voice generators or real-world conditions. The project should not be used for enforcement, automated access decisions, or other consequential decisions without independent validation.

## License and attribution

The original `LICENSE` file remains unchanged (MIT, copyright 2025 Hyperplane). The license text does not establish the separate rights to model checkpoints, datasets or audio samples. Review these rights before redistribution.
