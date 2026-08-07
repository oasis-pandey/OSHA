import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re
import json
import os
import sys
from openpyxl.styles import Font

# Where we cache the fully scraped + classified data so a re-run (or an
# accidental overwrite of the .xlsx by Excel) never costs a full re-scrape.
CACHE_FILE = 'osha_cache.json'
OUTPUT_FILE = 'OSHA_1926_STEM_Classification.xlsx'

# ==========================================
# 1. LOCAL MODEL CONFIGURATION (OLLAMA)
# ==========================================
# We run a small model locally via Ollama, so there are no API keys, no quotas,
# and no rate limits. Ollama exposes a local HTTP server on port 11434.
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b"   # stronger reasoning for nuanced multi-label STEM classification

# How many paragraphs to classify per request. The local model has no quota, but
# smaller batches keep each prompt focused and parse reliably.
BATCH_SIZE = 5

# Fail fast with a friendly message if Ollama isn't running.
try:
    requests.get("http://localhost:11434/api/tags", timeout=5)
except requests.exceptions.RequestException:
    print("ERROR: Cannot reach Ollama at http://localhost:11434.")
    print("Make sure Ollama is installed and running:")
    print("  1. brew install ollama")
    print("  2. ollama serve        (starts the local server)")
    print(f"  3. ollama pull {OLLAMA_MODEL}")
    exit(1)

CATEGORIES = [
    "Science - Biology",
    "Science - Chemistry",
    "Science - Physics",
    "Science - Environmental / Earth Science",
    "Science - Health / Medical Science",
    "Science - Materials Science",
    "Technology/Engineering",
    "Mathematics",
    "Does not fit",
]

# A shared HTTP session so we reuse connections across the hundreds of page
# fetches we do (one request per 1926 section page).
SESSION = requests.Session()
SESSION.headers.update({'User-Agent': 'Mozilla/5.0'})


# ==========================================
# 2. THE AI CLASSIFICATION FUNCTION (BATCHED)
# ==========================================
def classify_stem_batch(texts):
    """Classify a list of regulation-section texts in a single API call.

    Returns a list of category strings, one per input text (same order).
    On failure, returns "Error in classification" for every item in the batch.
    """
    # Build a numbered list so the model can map answers back to each section.
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(texts))

    prompt = f"""
    You are a STEM curriculum designer. Below is a numbered list of OSHA
    construction regulation sections (29 CFR 1926). Your job is NOT to summarize
    what the rule requires administratively. Instead, for each section ask:

        "If I were teaching, which STEM disciplines could I use to explain the
         science, engineering, or math BEHIND this requirement?"

    A single paragraph very often draws on MORE THAN ONE discipline, and you should
    label ALL that genuinely apply. Use ONLY these exact category names:

    - Science - Biology               (the body, physiology, how substances/organisms harm us, hygiene, vermin, first aid)
    - Science - Chemistry             (reactions, corrosion, combustion, acids/caustics, lead/toxic compounds, ozone, fuels)
    - Science - Physics               (ANY physical quantity or threshold: sound/dBA, force/load in lb or N, pressure, voltage/current, heat/temperature, concentration like ug/m3, mechanics, radiation, electromagnetic waves)
    - Science - Environmental / Earth Science  (soil/angle of repose, groundwater, atmosphere, contamination, drinking water)
    - Science - Health / Medical Science       (exposure limits and their medical effects, dosimetry, occupational health)
    - Science - Materials Science     (properties/behavior of rope, metal, insulation, fibers, concrete under conditions)
    - Technology/Engineering          (how a system/device works or is designed: compressors, welders, GFCI, guardrails, shoring, extinguishers, tools, jacks, hydraulics, power-transmission)
    - Mathematics                     (ONLY when an actual calculation/formula/equation, averaging, ratio, or statistical method must be performed -- NOT merely because a number appears and NOT for general engineering judgment)

    BE GENEROUS AND MULTI-DISCIPLINARY. Most paragraphs that describe ANY physical,
    chemical, biological, material, or engineered phenomenon carry at least one STEM
    label, and it is normal and expected to list 2-3 disciplines. Do NOT collapse to a
    single label out of caution. When you are torn between a STEM label and "Does not
    fit", choose the STEM label.

    CRITICAL RULE -- PHYSICAL QUANTITIES ALWAYS MEAN PHYSICS:
    Whenever a paragraph states a physical quantity or threshold with units -- a
    concentration (ug/m3, ppm, mg/m3), a force or load (lb, N), a pressure (psi),
    a voltage or current (V, A), a temperature (F, C), a sound level (dB/dBA), a
    distance/dimension that matters mechanically, or a flow/velocity -- you MUST
    include "Science - Physics", because explaining what that measure means is
    physics. Do NOT substitute "Mathematics" for this; Mathematics is only for when
    a calculation or formula must actually be carried out (e.g. averaging exposures
    over 8 hours, computing a ratio). A paragraph can be BOTH Physics and Mathematics.

    CRITICAL RULE -- "DOES NOT FIT" SCENARIOS (apply strictly):
    1. RESERVED SECTIONS: If the heading says "[Reserved]" or the text is empty or
       trivially short (just repeating the heading), it has NO content to classify.
       Always label it "Does not fit".
    2. CROSS-REFERENCES ONLY: If a section's primary content is merely referencing
       or incorporating another CFR part, OSHA standard, or consensus standard by
       reference (e.g., "shall comply with 29 CFR 1910.134", "see ANSI Z87.1"),
       without itself describing any phenomenon, classify as "Does not fit".
       Examples: respiratory protection that just says "comply with 1910.134",
       hazard communication that just points to 1910.1200, foot protection that
       just incorporates ANSI standards.
    3. TOO GENERAL / ADMINISTRATIVE: If the text discusses employer obligations,
       training requirements, safety provisions, rules of construction, or scope
       in PURELY general terms without naming any specific physical, chemical,
       biological, or material phenomenon, classify as "Does not fit". Examples:
       "Safety training and education" that only says employers shall instruct
       employees; "General safety and health provisions" that only state employer
       duties; "Rules of construction" that define regulatory interpretation.
    4. MARKINGS / LABELS ONLY: If a section is about labeling, marking, or tagging
       requirements without describing the underlying science of the hazard,
       classify as "Does not fit".

    CRITICAL RULE -- MATHEMATICS PRECISION:
    Do NOT assign "Mathematics" merely because a section involves numbers, thresholds,
    or engineering specifications. Mathematics applies ONLY when the section requires
    performing an actual calculation, applying a formula, computing an average, or
    using a ratio/statistical method. For example, electrical safety sections that
    state voltage thresholds are Physics + Engineering, NOT Mathematics.

    GUIDANCE (apply these patterns -- note how many list MULTIPLE disciplines):
    - Exposure limit stated as a concentration (e.g. 50 ug/m3) -> Physics (the measure)
      PLUS Health / Medical Science or Biology (the effect on the body), PLUS Chemistry
      when a specific compound is named (lead, ozone, silica, etc.).
    - Noise / decibel rules -> Physics (sound) PLUS Health / Medical Science (hearing damage).
    - A machine, circuit, or protective device (compressor, welder, GFCI/electrical
      receptacle, extinguisher) -> Technology/Engineering PLUS Physics, and PLUS
      Chemistry when combustion/reactions are involved (welding, fire, fuels).
    - Material behaving differently with temperature, load, age, or environment
      (rope temperature ranges, sling load limits, insulation) -> Science - Materials
      Science PLUS Science - Physics.
    - Corrosion or material degradation -> Science - Chemistry PLUS Science - Materials
      Science PLUS Technology/Engineering. (Corrosion is NEVER "Does not fit".)
    - Arc welding / cutting -> Science - Chemistry PLUS Science - Physics PLUS Technology/Engineering.
    - Toxic/harmful substances, hygiene, vermin, harmful plants/animals, first aid ->
      Biology and/or Health / Medical Science, PLUS Chemistry for the substance itself.
    - Soil stability / angle of repose, groundwater, contamination, oxygen-deficient
      atmospheres -> Environmental / Earth Science, often PLUS Physics or Chemistry,
      PLUS Technology/Engineering for shoring/bracing/sloping.
    - A force or load stated in pounds/newtons a structure must withstand (guardrails,
      midrails, anchors) -> Science - Physics PLUS Technology/Engineering. This is a
      structural/mechanics matter -- do NOT label it Health / Medical Science.
    - Fire protection / prevention -> Technology/Engineering PLUS Science - Chemistry
      (combustion) PLUS Science - Physics (heat transfer, temperatures).
    - LP-Gas, compressed gas, air receivers -> Technology/Engineering PLUS Science -
      Chemistry (gas properties, combustion) PLUS Science - Physics (pressure, temperature).
    - Nonionizing radiation (lasers, RF, microwaves) -> Science - Physics (electromagnetic
      radiation) PLUS Science - Chemistry if applicable.
    - Woodworking tools, hand tools, power tools -> Technology/Engineering PLUS
      Science - Physics (forces, mechanics, RPM, cutting action).
    - Jacks (lever, ratchet, screw, hydraulic), mechanical power-transmission ->
      Technology/Engineering PLUS Science - Physics (mechanical advantage, forces,
      hydraulics, power transmission).
    - Lead exposure -> Science - Physics (concentrations) PLUS Science - Health /
      Medical Science (health effects) PLUS Science - Chemistry (the compound) PLUS
      Technology/Engineering (engineering controls, ventilation).
    - Working over/near water -> Technology/Engineering (rescue boats, life jackets)
      PLUS Science - Physics (buoyancy, currents).
    - Storage requirements involving stacking, weight limits, or material
      compatibility -> Science - Physics PLUS Technology/Engineering.
    - Definitions sections that describe physical/chemical/engineering properties
      (e.g., flash point, fire point, boiling point) -> the relevant STEM disciplines.

    HUMAN-REVIEWED CORRECTIONS (use these as ground truth for calibration):
    The following sections were reviewed by a human expert. Use them to calibrate
    your judgment on similar sections:

    SHOULD BE "Does not fit" (model previously over-classified):
    - 1926.16 "Rules of construction" -> Does not fit (too general, regulatory interpretation)
    - 1926.20 "General safety and health provisions" -> Does not fit (too general, employer duties)
    - 1926.21 "Safety training and education" -> Does not fit (too general, no specific phenomenon)
    - 1926.33 "Access to employee exposure and medical records" -> Does not fit (references other standards)
    - 1926.59 "Hazard Communication" -> Does not fit (references 1910.1200)
    - 1926.96 "Occupational foot protection" -> Does not fit (references ANSI standards)
    - 1926.103 "Respiratory protection" -> Does not fit (references 1910.134)
    - 1926.200 "Accident prevention signs and tags" -> Does not fit (about markings/signage)
    - 1926.407 "Hazardous (classified) locations" -> Does not fit (about markings/classification labels)

    SHOULD HAVE STEM LABELS (model previously missed -- look for similar patterns):
    - 1926.60 "Methylenedianiline" -> Science - Health / Medical Science; Science - Chemistry
    - 1926.150 "Fire protection" -> Technology/Engineering; Science - Chemistry; Science - Physics
    - 1926.153 "Liquefied petroleum gas" -> Technology/Engineering; Science - Chemistry; Science - Physics
    - 1926.155 "Definitions applicable to this subpart" (fire-related definitions like flash point) -> Technology/Engineering; Science - Chemistry; Science - Physics
    - 1926.304 "Woodworking tools" -> Technology/Engineering; Science - Physics
    - 1926.305 "Jacks-lever and ratchet, screw, and hydraulic" -> Technology/Engineering; Science - Physics
    - 1926.306 "Air receivers" -> Technology/Engineering; Science - Physics
    - 1926.307 "Mechanical power-transmission apparatus" -> Technology/Engineering; Science - Physics
    - 1926.406 "Specific purpose equipment and installations" -> Science - Physics; Technology/Engineering

    CORRECT BUT MISSING ADDITIONAL LABELS (add the noted disciplines):
    - Nonionizing radiation sections -> MUST include Science - Physics (electromagnetic radiation)
    - Lead sections -> SHOULD include Technology/Engineering (engineering controls)
    - Arc welding / cutting -> SHOULD include Science - Chemistry AND Technology/Engineering
    - Fire prevention -> SHOULD include Technology/Engineering
    - Welding ventilation -> SHOULD include Science - Chemistry (fumes, gases)
    - Hand tools -> SHOULD include Science - Physics (forces, mechanics)
    - Electrical general requirements -> Physics and Engineering, but NOT Mathematics
      unless an actual formula is present

    Use "Does not fit" (and nothing else) ONLY for sections that are purely
    administrative with NO teachable science behind them -- recordkeeping, employer
    duty/penalty/responsibility statements, scope/applicability, cross-references to
    other sections, markings/labels only, and pure definitions that merely name a term
    or cite an authority WITHOUT describing any physical, chemical, biological, or
    material phenomenon.

    Sections:
    {numbered}

    Respond with ONLY a JSON object mapping each section number (as a string) to a
    JSON ARRAY of the applying category names, ordered most-relevant first.
    Example: {{"0": ["Science - Physics", "Science - Health / Medical Science"], "1": ["Does not fit"]}}
    Use the category names EXACTLY as written above -- never invent new names and never
    echo the section text. Include every number from 0 to {len(texts) - 1}.
    """

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",   # ask Ollama to return valid JSON
                # temperature 0 -> deterministic, repeatable multi-label output.
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        response.raise_for_status()
        # Ollama wraps the model's text in a "response" field; that text is our JSON.
        result = json.loads(response.json()["response"])
        # Map back in order; each value may be a single label or a list of labels.
        return [_clean_labels(result.get(str(i))) for i in range(len(texts))]
    except Exception as e:
        print(f"Local model error on batch: {e}")
        return ["Error in classification"] * len(texts)


# Set of allowed labels for fast validation; anything the model invents is dropped.
_ALLOWED = set(CATEGORIES)


def _clean_labels(raw):
    """Normalize the model's answer into a clean, de-duplicated label string.

    Accepts either a single string or a list. Keeps only labels that exactly match
    an allowed category (guarding against the model inventing names or echoing
    paragraph text), preserves order, and joins multiple labels with '; '.
    """
    if raw is None:
        return "Does not fit"
    items = raw if isinstance(raw, list) else [raw]

    kept = []
    for item in items:
        label = str(item).strip()
        if label in _ALLOWED and label != "Does not fit" and label not in kept:
            kept.append(label)

    if not kept:
        return "Does not fit"
    return "; ".join(kept)


# ==========================================
# 3. HELPERS
# ==========================================
def first_sentences(text, max_sentences=3):
    """Return roughly the first 2-3 sentences of a section as a short excerpt.

    We never invent text: this is a pure truncation of the wording scraped from
    the OSHA page. If the paragraph is short, it is returned unchanged.
    """
    text = re.sub(r'\s+', ' ', text).strip()
    # Split on sentence-ending punctuation followed by whitespace.
    sentences = re.split(r'(?<=[.!?])\s+', text)
    excerpt = " ".join(sentences[:max_sentences]).strip()
    return excerpt


def get_index_sections():
    """Scrape the 1926 index page for the list of sections and their page URLs.

    Returns a dict mapping section_num -> {'heading', 'url'} (deduplicated).
    """
    print("Fetching OSHA 1926 Index...")
    url = "https://www.osha.gov/laws-regs/regulations/standardnumber/1926"
    response = SESSION.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')

    sections = {}
    for link in soup.find_all('a', href=True):
        href = link['href']
        text = link.get_text().strip()

        # Look for links that represent specific 1926 sections
        # (e.g., "1926.50 - Medical services").
        if '1926' in href and re.search(r'1926\.[0-9a-zA-Z]+', text):
            match = re.match(r'(1926\.[0-9a-zA-Z]+)\s*(?:-|\n)?\s*(.*)', text)
            if match:
                section_num = match.group(1)
                heading = match.group(2).strip()
                section_url = ("https://www.osha.gov" + href
                               if href.startswith('/') else href)
                # Keep the first occurrence of each section.
                sections.setdefault(section_num, {
                    'heading': heading,
                    'url': section_url,
                })
    return sections


def get_subpart_mapping():
    """Fetch the 1926 index page and build a section_num -> subpart name mapping.

    The index page lists subpart headers (e.g. '1926 Subpart A - General')
    followed by their constituent sections. We walk the links in order and
    assign each section to the most recently seen subpart.
    """
    print("Fetching subpart mapping from OSHA 1926 index...")
    url = "https://www.osha.gov/laws-regs/regulations/standardnumber/1926"
    response = SESSION.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')

    current_subpart = None
    mapping = {}

    for link in soup.find_all('a', href=True):
        text = link.get_text().strip()
        # Subpart header link (e.g. "1926 Subpart K - Electrical")
        subpart_match = re.match(
            r'1926\s+Subpart\s+([A-Z]+)\s*[-\u2013]\s*(.*)', text
        )
        if subpart_match:
            letter = subpart_match.group(1)
            name = subpart_match.group(2).strip()
            current_subpart = f'Subpart {letter} - {name}'
            continue

        # Section link under current subpart
        section_match = re.match(r'(1926\.\d+[a-zA-Z]?)\s*[-\u2013]', text)
        if section_match and current_subpart:
            mapping[section_match.group(1)] = current_subpart

    print(f"  Mapped {len(mapping)} sections to subparts.")
    return mapping


def get_section_paragraphs(section_num, heading, section_url):
    """Fetch a single section page and return one row for the entire section.

    Each row carries the exact section number (e.g. "1926.52"), the section
    heading, a 2-3 sentence excerpt of the section text (verbatim from OSHA),
    the full text (used only for classification), and a link URL to the section.
    """
    try:
        response = SESSION.get(section_url, timeout=60)
        response.raise_for_status()
    except Exception as e:
        print(f"  Could not fetch {section_num}: {e}")
        return []

    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Try to extract the standard paragraphs and join them
    blocks = soup.find_all('div', class_='paragraph--type--regulations-standard-number')
    texts = []
    for block in blocks:
        body = block.find('div', class_='field--name-field-standard-paragraph-body-p')
        if body:
            texts.append(body.get_text(' ', strip=True))
    
    full_text = " ".join(texts)
    
    if not full_text:
        # Fallback for pages that might just have body text
        body = soup.find('div', class_='field--name-body')
        full_text = body.get_text(' ', strip=True) if body else heading

    # Truncate to first 4000 characters so we don't blow up the LLM context on huge sections
    full_text = full_text[:4000]

    return [{
        'Section': section_num,
        'Heading': heading,
        'Clause Text': first_sentences(full_text) or heading,
        'STEM Classification': None,
        '_url': section_url,
        '_full_text': full_text,
    }]


# ==========================================
# 4. THE SCRAPER
# ==========================================
def scrape_osha_and_export():
    sections = get_index_sections()
    print(f"Found {len(sections)} unique sections. Fetching each page...")

    data_list = []
    for i, (section_num, info) in enumerate(sections.items(), start=1):
        print(f"  [{i}/{len(sections)}] {section_num} - {info['heading'][:50]}")
        data_list.extend(
            get_section_paragraphs(section_num, info['heading'], info['url'])
        )
        time.sleep(0.2)   # be polite to the OSHA server

    print(f"\nCollected {len(data_list)} sections. Running AI classification "
          f"in batches of {BATCH_SIZE}...")

    # Classify in batches. We classify on the FULL paragraph text for accuracy,
    # even though only the short excerpt is stored in the sheet.
    for start in range(0, len(data_list), BATCH_SIZE):
        chunk = data_list[start:start + BATCH_SIZE]
        texts = [row['_full_text'] for row in chunk]

        batch_num = start // BATCH_SIZE + 1
        total_batches = (len(data_list) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"Classifying batch {batch_num}/{total_batches} "
              f"(sections {start + 1}-{start + len(chunk)})...")

        classifications = classify_stem_batch(texts)
        for row, stem_class in zip(chunk, classifications):
            row['STEM Classification'] = stem_class

        time.sleep(0.2)

    # Cache the finished data so we can rebuild the .xlsx instantly later
    # (e.g. if Excel overwrites it) without re-scraping or re-classifying.
    with open(CACHE_FILE, 'w') as f:
        json.dump(data_list, f)
    print(f"Cached results to {CACHE_FILE}")

    write_excel(data_list)


# ==========================================
# 5. EXPORT TO EXCEL (with embedded hyperlinks)
# ==========================================
def write_excel(data_list):
    """Write the section rows to Excel with the link embedded in the
    Section cell (no separate URL column). Includes a Subpart column."""
    if not data_list:
        print("No sections to write. The webpage structure might have changed.")
        return

    print("\nSaving data to Excel...")

    # Keep the deep-link URLs aside, then drop the helper columns from the sheet.
    urls = [row['_url'] for row in data_list]

    # Ensure every row has a Subpart key (may be missing in older caches).
    for row in data_list:
        row.setdefault('Subpart', '')

    df = pd.DataFrame(data_list)[
        ['Section', 'Subpart', 'Heading', 'Clause Text', 'STEM Classification']
    ]

    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sheet1')

        # Embed the link directly in the Section cell (no separate URL column).
        ws = writer.sheets['Sheet1']
        link_font = Font(color="0563C1", underline="single")
        for excel_row, url in enumerate(urls, start=2):  # row 1 is the header
            cell = ws.cell(row=excel_row, column=1)        # column A = "Section"
            cell.hyperlink = url
            cell.font = link_font

        # Light touch on column widths for readability.
        ws.column_dimensions['A'].width = 18
        ws.column_dimensions['B'].width = 45
        ws.column_dimensions['C'].width = 40
        ws.column_dimensions['D'].width = 80
        ws.column_dimensions['E'].width = 30

    print(f"Done! File saved successfully as: {OUTPUT_FILE}")


def _is_reserved_or_empty(row):
    """Check if a section is [Reserved] or has no meaningful content.

    These sections are deterministically classified as 'Does not fit' without
    sending them to the model, preventing hallucinated STEM labels on empty content.
    """
    heading = (row.get('Heading') or '').strip()
    full_text = (row.get('_full_text') or '').strip()

    # Heading explicitly says [Reserved]
    if '[Reserved]' in heading or '[reserved]' in heading:
        return True

    # No meaningful text content (empty or trivially short)
    if len(full_text) < 20:
        return True

    return False


def _enrich_with_subparts(data_list):
    """Add Subpart info to each cached row by fetching the index page mapping.

    Only hits the OSHA index page (not individual section pages), so this is
    very fast. Idempotent -- safe to call multiple times.
    """
    mapping = get_subpart_mapping()
    enriched = 0
    for row in data_list:
        section = row.get('Section', '')
        subpart = mapping.get(section, '')
        if subpart:
            row['Subpart'] = subpart
            enriched += 1
    print(f"  Enriched {enriched}/{len(data_list)} sections with subpart info.")


def reclassify_from_cache():
    """Re-run ONLY the classification step over cached paragraph text.

    Reuses the scraped `_full_text` already in the cache so we never re-hit the
    OSHA site -- handy after changing the classification prompt. Updates the cache
    and rewrites the .xlsx.

    Pre-filters [Reserved] and empty sections deterministically before sending
    the remaining sections to the model for classification.
    """
    if not os.path.exists(CACHE_FILE):
        print(f"No cache found at {CACHE_FILE}; run a full scrape first.")
        return
    with open(CACHE_FILE) as f:
        data_list = json.load(f)

    # --- Phase 0: Enrich with subpart info ---
    _enrich_with_subparts(data_list)

    # --- Phase 1: Pre-filter [Reserved] / empty sections ---
    pre_filtered = 0
    to_classify = []  # list of (original_index, row) for items needing model
    for i, row in enumerate(data_list):
        if _is_reserved_or_empty(row):
            row['STEM Classification'] = 'Does not fit'
            pre_filtered += 1
        else:
            to_classify.append((i, row))

    print(f"Pre-filtered {pre_filtered} [Reserved]/empty sections as 'Does not fit'.")
    print(f"Sending {len(to_classify)} sections to the model for classification "
          f"in batches of {BATCH_SIZE}...")

    # --- Phase 2: Classify the remaining sections via the model ---
    total_batches = (len(to_classify) + BATCH_SIZE - 1) // BATCH_SIZE
    for start in range(0, len(to_classify), BATCH_SIZE):
        chunk = to_classify[start:start + BATCH_SIZE]
        texts = [row['_full_text'] for _, row in chunk]
        print(f"Classifying batch {start // BATCH_SIZE + 1}/{total_batches} "
              f"(sections {start + 1}-{start + len(chunk)})...")
        classifications = classify_stem_batch(texts)
        for (orig_idx, row), stem_class in zip(chunk, classifications):
            row['STEM Classification'] = stem_class

    with open(CACHE_FILE, 'w') as f:
        json.dump(data_list, f)
    print(f"Updated cache written to {CACHE_FILE}")
    write_excel(data_list)


def rebuild_from_cache():
    """Rebuild the .xlsx from the cached data only -- no network, no model.

    Also enriches rows with subpart info (fetches only the index page).
    """
    if not os.path.exists(CACHE_FILE):
        print(f"No cache found at {CACHE_FILE}; run a full scrape first.")
        return
    with open(CACHE_FILE) as f:
        data_list = json.load(f)
    print(f"Rebuilding Excel from {CACHE_FILE} ({len(data_list)} sections)...")
    _enrich_with_subparts(data_list)
    # Save enriched cache back
    with open(CACHE_FILE, 'w') as f:
        json.dump(data_list, f)
    write_excel(data_list)


# Run the script
if __name__ == "__main__":
    # `python osha-scraper.py --rebuild` rebuilds the .xlsx from cache instantly.
    if '--rebuild' in sys.argv:
        rebuild_from_cache()
    elif '--reclassify' in sys.argv:
        # Re-run classification over the cached scrape (no network scrape).
        reclassify_from_cache()
    else:
        scrape_osha_and_export()
