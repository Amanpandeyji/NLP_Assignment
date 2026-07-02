# The Ghost in the Machine

This project is a single Jupyter notebook that builds an authorship-style detection pipeline from two Dickens novels, generates synthetic comparison text, and evaluates three detectors plus explainability and adversarial search.

## What the notebook does

- Loads and cleans the two source PDFs from `c:/Users/asus/Downloads/`
- Extracts topic labels from the Dickens corpus
- Generates synthetic text with Gemini when available, and falls back to deterministic local generation when quota or connectivity prevents API use
- Builds a combined dataset and computes fingerprint-style features
- Trains three detectors:
  - Tier A: Random Forest on numeric fingerprints
  - Tier B: TF-IDF + MLP fallback when the transformer stack is unavailable in the notebook kernel
  - Tier C: transformer-style path when available, otherwise a sklearn fallback classifier
- Runs explainability and a simple adversarial GA loop
- Includes a personal essay / SOP scoring placeholder cell

## Architecture

The notebook is organized as a linear experiment pipeline:

1. Ingestion and cleaning
  - Reads the two Dickens PDFs from the local Downloads folder.
  - Cleans OCR noise, headers, and page artifacts.
  - Splits the corpus into sentence and paragraph-level samples.

2. Topic extraction and synthetic generation
  - Uses TF-IDF plus NMF to derive topic labels from the Dickens text.
  - Generates paired synthetic corpora for `human_topic` and `dickens_style`.
  - Falls back to deterministic local generation when Gemini quota or API access is unavailable.

3. Feature engineering
  - Computes authorship-style fingerprint features such as TTR, hapax count, punctuation density, lexical richness, and readability.
  - Uses spaCy when available and heuristic fallbacks when the notebook kernel cannot load the native stack.

4. Detector stack
  - Tier A: Random Forest over numeric fingerprints.
  - Tier B: TF-IDF embeddings with an MLP fallback when the transformer stack is unavailable.
  - Tier C: transformer path when the environment supports it, otherwise a sklearn text classifier fallback.

5. Analysis and attack simulation
  - Produces explainability output with SHAP or a text occlusion fallback.
  - Runs a genetic-algorithm-style evasion loop against Tier C.

The design intentionally favors robustness over a single fragile high-end dependency chain, so the notebook can still execute on a restricted Windows kernel.

## How to run

1. Open `ghost_in_the_machine.ipynb`
2. Run the setup cells at the top first
3. Keep `RUN_FULL_PIPELINE = True` if you want the fallback Tier C training and GA section to execute
4. Set `GEMINI_API_KEY` in your environment if you want Gemini generation instead of the local fallback


