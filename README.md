# OSHA 1926 STEM Classification Project

## Project Overview
The goal of this project is to automatically parse OSHA construction regulations (29 CFR 1926) and classify them into relevant STEM (Science, Technology/Engineering, Mathematics) disciplines. The resulting classifications serve as a foundation for developing educational lesson plans that explain the scientific, mathematical, and engineering principles behind occupational safety requirements.

The project relies on a custom Python scraper and a local Large Language Model (LLM) to extract regulatory text and map it to specific disciplines such as Physics, Chemistry, Biology, Environmental Science, Health/Medical Science, Materials Science, Technology/Engineering, and Mathematics.

## Project Evolution & Methodology

The project was developed iteratively in collaboration with subject matter experts (Dr. Luciana Debs), undergoing three primary phases of refinement:

### Phase 1: Paragraph-Level Parsing
* **Initial Approach:** The original script was designed to scrape and classify regulations at the granular, paragraph level (e.g., parsing `1926.52(a)`, `1926.52(b)` individually).
* **Outcome:** While this provided high granularity, the expert review identified that lesson plans are more meaningful when they cover a topic holistically. 

### Phase 2: Section-Level Aggregation
* **Shift in Scope:** Based on feedback, the architecture was fundamentally changed to analyze entire standard numbers (e.g., `1926.52 - Occupational noise exposure` as a single unit). 
* **Implementation:** The scraper was updated to extract all relevant paragraph blocks under a standard number, stitch them together, and feed the aggregated text (truncated to 4000 characters to manage context windows) into the LLM for a comprehensive section-level classification.

### Phase 3: Model Calibration & Hard Filtering
* **Accuracy Challenges:** Initial section-level classifications achieved ~72% agreement with manual expert reviews. Patterns of misclassification emerged: the model was improperly classifying `[Reserved]` sections, overly general administrative rules, and rules that merely referenced other OSHA chapters.
* **Resolution:** 
  1. **Deterministic Filtering:** Hardcoded logic (`_is_reserved_or_empty`) was added to instantly classify `[Reserved]` or empty sections as "Does not fit" without consulting the LLM.
  2. **Few-Shot Prompting:** The LLM's system prompt was heavily refined to include explicit rules (e.g., "Physical quantities always mean Physics"). Furthermore, the expert's annotated feedback ("Dr. Debs" column) was directly embedded into the prompt as ground-truth examples to calibrate the model's judgment.
  3. **Subpart Enrichment:** A Subpart mapping system was added to categorize sections under their broader regulatory subparts in the final output.

## Technical Implementation

The system is contained entirely within `osha-scraper.py` and operates without relying on paid, cloud-based LLM APIs.

### 1. Web Scraping
* Uses `requests` and `BeautifulSoup` to navigate the OSHA 1926 index.
* Dynamically maps standard sections to their parent Subparts.
* Extracts the relevant `field--name-field-standard-paragraph-body-p` blocks from each regulation page, handling inconsistencies in OSHA's web formatting with fallback logic.

### 2. AI Classification Pipeline
* **Engine:** Powered locally by Ollama using the `qwen2.5:7b` model. This allows for free, limitless, and batched processing.
* **Batching:** Processes sections in batches of 5 to balance speed without overwhelming the model's context window.
* **Prompt Engineering:** The LLM acts as a "STEM curriculum designer". The prompt strictly enforces multi-labeling (allowing a section to be both Physics and Health Science, for instance) and forces a strict JSON array output.

### 3. Caching and Export
* **Caching (`osha_cache.json`):** Web requests and classification results are cached locally. This allows the script to be run in different modes (e.g., `--reclassify` to re-run the LLM on existing text after tweaking a prompt, or `--rebuild` to just generate the Excel file).
* **Excel Generation:** Uses `pandas` and `openpyxl` to compile the results into `OSHA_1926_STEM_Classification.xlsx`. The final sheet includes `Section` (with an embedded deep-link to the OSHA website), `Subpart`, `Heading`, an excerpt `Clause Text`, and the resulting `STEM Classification`.