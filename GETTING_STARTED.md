# AI Service — Folder Guide and Runbook

This guide explains what is in the **ai-service** folder and how to run it on a Mac, step by step, even if you do not write code.

---

## What this project does (plain language)

- **Purpose**: A small **web service** that accepts email **text** and answers whether the model thinks it is **phishing** or **safe**, plus a **confidence** score (how sure the model is).
- **How it works**: A **machine learning model** was trained on many labeled emails. That trained “brain” is saved as files on disk. A Python program loads those files and exposes a **web API** so a browser or another app can send text and get an answer back as JSON.

You do **not** need the internet for the AI prediction itself once everything is installed—the model runs on your computer.

---

## How the pieces fit together

```mermaid
flowchart LR
  subgraph offline [Offline optional]
    Raw[Raw CSVs in data]
    Prep[prepare_data.py]
    Train[train.py]
    Artifacts[model.pkl and vectorizer.pkl]
    Raw --> Prep --> Train --> Artifacts
  end
  subgraph runtime [When the service runs]
    App[app.py FastAPI]
    Artifacts --> App
    Client[Browser or another app] -->|HTTP POST| App
    App -->|JSON prediction| Client
  end
```

- **Optional path** (only if you want to rebuild data or retrain): raw spreadsheets → clean and merge → train → new files in `model/`.
- **Everyday path** (what most people need): start the server → open a browser or connect an app → send text → get `prediction` and `confidence`.

---

## What each part of the folder is for

| Location | What it is |
|----------|------------|
| **`app.py`** | The **live service**. It loads the trained model and vectorizer, and defines two web addresses: a simple health check (`GET /`) and the prediction endpoint (`POST /predict`). You start this with **uvicorn** (see below). |
| **`requirements.txt`** | The official list of Python libraries this project needs. Use this file when installing dependencies (`pip install -r requirements.txt`). |
| **`model/`** | **Saved model files** used at runtime: `model.pkl` (the classifier), `vectorizer.pkl` (turns text into numbers the model understands), and `evaluation_report.txt` (how accurate the model was on a held-out test set—about 96% in the last report). |
| **`data/`** | **Training pipeline**: scripts to clean raw datasets and train the model, plus CSV data files and small text reports (`cleaning_report.txt`). Scripts are meant to be run from the **project root** folder (`ai-service/`), not from inside `data/`. |
| **`venv/`** | A **virtual environment**: a private copy of Python packages for this project. It may already exist on your machine; if not, you create it once (see setup). |
| **`.gitignore`** | Tells Git what not to track (for example `venv/` and often `data/*.csv`). If someone gets the project without the CSV files, they need the raw data or a shared `cleaned_dataset.csv` before they can run training. |

**Important:** Commands like `python data/prepare_data.py` and `python data/train.py` expect your **current folder in Terminal** to be **`ai-service`** (the same folder that contains `app.py`). If you `cd` into `data/` and run them, paths will break.

---

## Prerequisites

1. **A Mac** (this runbook matches a typical macOS setup).
2. **Python 3** installed. Check by opening **Terminal** (Spotlight: type `Terminal`, press Enter) and running:

   ```bash
   python3 --version
   ```

   You should see something like `Python 3.11` or `3.12`. If the command fails, install Python from [python.org/downloads](https://www.python.org/downloads/) and try again.

3. **Terminal** is the app where you type commands. The **project folder** is wherever you put **ai-service**—for example `Desktop/Anthony Project/ai-service`. Adjust the path below if yours is different.

---

## One-time setup (new computer or fresh copy of the folder)

1. Open **Terminal**.

2. Go to the project folder (replace the path if yours differs):

   ```bash
   cd "/Users/YOUR_USERNAME/Desktop/Anthony Project/ai-service"
   ```

3. Create a virtual environment (only if `venv` does not exist yet):

   ```bash
   python3 -m venv venv
   ```

4. **Activate** the virtual environment. You should do this every time you open a new Terminal window to work on this project:

   ```bash
   source venv/bin/activate
   ```

   When it works, your prompt often starts with `(venv)`.

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Confirm the model files exist (the service will not start without them):

   ```bash
   ls model/model.pkl model/vectorizer.pkl
   ```

   If you see “No such file,” you need either to restore those files from a backup or run the optional training section below after you have the data files.

---

## Run the AI service (main steps — what “running the whole thing” means)

1. Open **Terminal**, go to the **ai-service** folder, and activate the venv:

   ```bash
   cd "/Users/YOUR_USERNAME/Desktop/Anthony Project/ai-service"
   source venv/bin/activate
   ```

2. Start the server:

   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8000
   ```

3. Leave this window open while the service runs. You should see log lines indicating the server is listening (often on port `8000`).

4. **Test in a browser**
   - Open: [http://127.0.0.1:8000](http://127.0.0.1:8000)  
     You should see a short JSON message that the AI service is running.
   - Open: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)  
     This is an interactive API page. Expand **POST /predict**, click **Try it out**, put example JSON in the body, for example:

     ```json
     {"text": "Your account has been suspended. Click here to verify."}
     ```

     Then **Execute**. The response should include `"prediction"` (`PHISHING` or `SAFE`) and `"confidence"` (a number between 0 and 1).

5. **Stop the server:** click the Terminal window and press **Control+C**.

---

## Optional: rebuild data and retrain the model

Use this only if you have the CSV data (or obtain `cleaned_dataset.csv`) and want to regenerate `model.pkl` and `vectorizer.pkl`.

1. From the **ai-service** root, with `venv` activated:

   ```bash
   python data/prepare_data.py
   python data/train.py
   ```

2. This **overwrites** `model/model.pkl`, `model/vectorizer.pkl`, and `model/evaluation_report.txt`.

**Note:** Raw or cleaned CSVs are often large and may not be included when the project is copied from Git. Collaborators may need the same data files or a shared `cleaned_dataset.csv` to train.

---

## Optional: test prediction without starting the web server

From the project root, with `venv` activated:

```bash
python data/test.py
```

This loads the saved model and prints a sample prediction in Terminal (useful for quick checks).

---

## Troubleshooting

| What you see | What to try |
|--------------|-------------|
| `ModuleNotFoundError` or missing package | Activate `venv` with `source venv/bin/activate`, then run `pip install -r requirements.txt` again. |
| Error about missing `model.pkl` or `vectorizer.pkl` | Restore those files or run **Optional: rebuild data and retrain** if you have the data. |
| `Address already in use` or port in use | Another program is using port 8000. Quit that program, or start uvicorn on another port, for example: `uvicorn app:app --reload --host 0.0.0.0 --port 8001` and open `http://127.0.0.1:8001` instead. |
| Wrong folder | Make sure `pwd` in Terminal shows the folder that **contains** `app.py` (the **ai-service** root). |

---

## Quick reference — commands at a glance

```bash
cd "/path/to/ai-service"
source venv/bin/activate
pip install -r requirements.txt          # one-time or after updates
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Browser: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for **POST /predict**.
