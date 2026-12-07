# PlantCare AI - Streamlit deployment

Upload these files to the **root** of your GitHub repository:
- `app.py`
- `predict.py`
- `disease_info.py`
- `class_names.json`
- `requirements.txt`

The trained model is downloaded automatically from the public GitHub Release `v1.0`
when the app first runs. Do not upload the large `.pth` model into the GitHub source folder.

In Streamlit Community Cloud, select this repository, branch `main`, and main file path `app.py`.
