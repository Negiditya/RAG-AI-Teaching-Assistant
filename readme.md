# RAG AI Teaching Assistant (Local LLM + Ollama)

This project implements a complete Retrieval-Augmented Generation (RAG)
pipeline on top of course video data.

It converts videos into structured subtitles, generates embeddings,
retrieves relevant chunks using cosine similarity, and uses a local LLM
(Llama 3.2 via Ollama) to answer user questions with video references
and timestamps.

------------------------------------------------------------------------

## 🚀 Features

-   Video → MP3 conversion using ffmpeg
-   Audio transcription using Whisper (large-v2)
-   Subtitle chunk merging
-   Embedding generation using Ollama (`mxbai-embed-large`)
-   Vector search using cosine similarity
-   Answer generation using `llama3.2`
-   Fully local (no paid APIs required)

------------------------------------------------------------------------

## 🛠 Tech Stack

-   Python
-   Whisper
-   Ollama
-   Llama 3.2
-   mxbai-embed-large (embeddings)
-   Pandas
-   Scikit-learn
-   Joblib
-   NumPy
-   Requests

------------------------------------------------------------------------

## 📂 Project Structure

videos/              # Raw course videos
audios/              # Extracted MP3 files
jsons/               # Whisper transcription output
new_jsons/           # Merged subtitle chunks
embeddings.joblib    # Final vector store


video_to_mp3.py\
mp3_to_json.py\
merge_chunks.py\
preprocess_json.py\
process_incoming.py

------------------------------------------------------------------------

## ⚙️ Prerequisites

-   Python 3.9+
-   ffmpeg installed
-   Ollama installed and running

Install Ollama: https://ollama.com/

Pull required models:

    ollama pull llama3.2
    ollama pull mxbai-embed-large

------------------------------------------------------------------------

## 🧠 How It Works

### Step 1 -- Add Videos

Place course videos inside:

    videos/

### Step 2 -- Convert Videos to MP3

    python video_to_mp3.py

Audio files will be saved in:

    audios/

### Step 3 -- Convert MP3 to JSON (Transcription)

    python mp3_to_json.py

Creates subtitle JSON files inside:

    jsons/

### Step 4 -- Merge Subtitle Chunks

    python merge_chunks.py

Outputs processed files into:

    new_jsons/

### Step 5 -- Generate Embeddings

⚠️ Make sure Ollama is running before this step.

    python preprocess_json.py

Creates:

    embeddings.joblib

### Step 6 -- Ask Questions

    python process_incoming.py

The system:

- Creates embedding for the query
- Retrieves top relevant chunks
- Generates an answer using Llama 3.2
- Guides the user to specific videos and timestamps


------------------------------------------------------------------------

## 🏗 Architecture Overview

Videos\
↓\
Audio Extraction (ffmpeg)\
↓\
Whisper Transcription\
↓\
Chunk Merging\
↓\
Embedding Creation\
↓\
Cosine Similarity Search\
↓\
LLM Response Generation