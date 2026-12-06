# JobPick — AI-Powered Fake Job & Scam Detection

Built by **Sahil Kumar** | GitHub: [Sahil-K-Y/Fake-job-detector](https://github.com/Sahil-K-Y/Fake-job-detector)

Streamlit web application for detecting potentially fraudulent job postings, recruitment messages, and job-poster screenshots using a fine-tuned **DistilBERT** classifier and **EasyOCR**.

## Project Files

The trained model file `model.safetensors` must be placed in the project root, alongside `app.py`, `config.json`, and the tokenizer files. The model is approximately 268 MB and must be uploaded with Git LFS.

## Run Locally

```bash
python -m venv venv
pip install -r requirements.txt
streamlit run app.py
```

## Upload the Model with Git LFS

After copying `model.safetensors` into the cloned repository folder:

```bash
git lfs install
git add model.safetensors
git commit -m "Add trained DistilBERT model"
git push origin main
```

The repository already contains `.gitattributes` configured to track `*.safetensors` and `*.bin` with Git LFS.
