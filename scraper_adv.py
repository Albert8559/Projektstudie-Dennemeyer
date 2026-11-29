import asyncio
import hashlib
import json
import os
import random
import re
from datetime import datetime
from urllib.parse import quote_plus

import pandas as pd
from playwright.async_api import async_playwright

# =========================
# CONFIG
# =========================
OUTPUT_FILE = "patent_litigation_enriched_3.csv"
RAW_TEXT_DIR = "raw_opinions"
DEBUG_FOLDER = "debug_failures"

MAX_CONCURRENT_SCRAPE = 1
MAX_CONCURRENT_ENRICH = 1
RETRIES = 3

# Configure search queries cleanly (e.g., separate marking vs general patent baseline)
SEARCH_QUERY = '"Patent Marking" OR "35 U.S.C. 287" OR "virtual marking"'
# SEARCH_QUERY = (
#     '"patent infringement" AND ("35 U.S.C. 271" OR "35 U.S.C. 284" OR "claim construction" OR "reasonable royalty" OR "lost profits") '
#     'NOT ("patent marking" OR "virtual marking" OR "false marking" OR "35 U.S.C. 287" OR "section 287" OR "287(a)" OR "35 U.S.C. 292")'
# ) 
CASE_NAME_FILTER = ""  # Optional, e.g. "Siemens" or "" for all firms
NUM_PAGES = 5
BASE_URL = "https://www.courtlistener.com"

for folder in (DEBUG_FOLDER, RAW_TEXT_DIR):
    os.makedirs(folder, exist_ok=True)


# =========================
# NLP HELPERS
# =========================

# Common legal abbreviations whose periods should NOT split sentences
ABBREV_PATTERN = re.compile(
    r'\b(v|vs|Inc|Corp|Co|Ltd|LLC|LLP|LP|PLC|GmbH|Grp|Indus|Tech|Sys|'
    r'U\.S\.C|U\.S|C\.F\.R|F\.2d|F\.3d|F\.4th|F\.Supp|Supp|Fed|Cir|App|App\'x|'
    r'Pat|No|Nos|Art|Sec|Para|Stat|Fig|e\.g|i\.e|et al|Id|id|cf|See|Jan|Feb|'
    r'Mar|Apr|Aug|Sept|Oct|Nov|Dec)\.',
    re.IGNORECASE
)

MONEY_RE = re.compile(
    r'\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(billion|million|thousand))?\b',
    re.IGNORECASE
)

PATENT_BLOCK_RE = re.compile(
    r'(?:U\.?S\.?\s+Patent|Patent|Pat\.)\s+(?:No\.|Nos\.|Number)?\s*([^.;\n]{4,120})',
    re.IGNORECASE
)
PATENT_NUM_RE = re.compile(r'\b((?:RE|PP|D|H|T)?\d{1,2},\d{3},\d{3})\b')

CORP_SUFFIX_RE = re.compile(
    r'\b(inc|corp|corporation|co|llc|llp|lp|ltd|limited|gmbh|ag|sa|bv|nv|plc|'
    r'grp|group|indus|industries|tech|technologies|systems|holdings|pharma|'
    r'pharmaceuticals|semiconductor|automotive|labs|laboratories|enterprises)\b',
    re.IGNORECASE
)


def split_legal_sentences(text: str) -> list[str]:
    """Sentence splitter that avoids breaking on legal citations and abbreviations."""
    protected = ABBREV_PATTERN.sub(lambda m: m.group(0).replace('.', '<DOT>'), text)
    # Protect decimals like $14.5 or 35 U.S.C. § 287(a)
    protected = re.sub(r'(\d)\.(\d)', r'\1<DOT>\2', protected)
    raw_sents = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'\(§])', protected)
    return [s.replace('<DOT>', '.').strip() for s in raw_sents if len(s.strip()) > 10]


def parse_money_value(match: re.Match) -> float | None:
    """Convert matched '$14.5 million' or '$14,615,881.68' into numeric USD."""
    try:
        whole = match.group(1).replace(',', '')
        frac = match.group(2) or ''
        num_str = f"{whole}.{frac}" if frac else whole
        val = float(num_str)
        mult = (match.group(3) or '').lower()
        if mult == 'thousand':
            val *= 1e3
        elif mult == 'million':
            val *= 1e6
        elif mult == 'billion':
            val *= 1e9
        return val
    except Exception:
        return None


def extract_disposition_section(text: str) -> str:
    """Extract the holding/conclusion section where final dispositions usually live."""
    markers = [
        r'\n\s*(?:CONCLUSION|DISPOSITION|ORDER|HOLDING|SUMMARY)\s*\n',
        r'IT IS (?:HEREBY )?ORDERED',
        r'FOR THE FOREGOING REASONS',
        r'ACCORDINGLY,\s+(?:IT IS|THE COURT)',
    ]
    for pat in markers:
        matches = list(re.finditer(pat, text, re.IGNORECASE))
        if matches:
            start = matches[-1].start()
            return text[start:]
    # Fallback: final 20% of the opinion
    cutoff = int(len(text) * 0.80)
    return text[cutoff:]


def classify_procedural_posture(text_lower: str) -> str:
    """Distinguish merits rulings from interlocutory/procedural orders."""
    head = text_lower[:4000]
    if any(k in head for k in ["appeal from the united states district court", "on appeal from", "petition for review"]):
        return "appellate"
    if any(k in head for k in ["jury verdict", "judgment as a matter of law", "jmol", "post-trial", "new trial"]):
        return "trial_post_trial"
    if "bench trial" in head or "findings of fact and conclusions of law" in head:
        return "bench_trial"
    if "summary judgment" in head:
        return "summary_judgment"
    if any(k in head for k in ["claim construction", "markman"]):
        return "claim_construction"
    if any(k in head for k in ["motion to dismiss", "12(b)(6)", "rule 12"]):
        return "motion_to_dismiss"
    if any(k in head for k in ["motion to compel", "protective order", "discovery", "motion in limine"]):
        return "discovery_or_limine"
    if any(k in head for k in ["attorney's fees", "attorneys' fees", "285", "sanctions"]):
        return "fees_or_sanctions"
    return "other"


def extract_party_features(case_name: str) -> dict:
    """Separate plaintiff/defendant corporate status instead of a single symmetric flag."""
    out = {
        "plaintiff_name": None,
        "defendant_name": None,
        "plaintiff_is_corp": None,
        "defendant_is_corp": None,
        "is_corporation_all": None,
    }
    if not case_name:
        return out
    clean = re.sub(r'\s*\([^)]*\d{4}[^)]*\)\s*$', '', case_name).strip()
    parts = re.split(r'\s+v\.?\s+|\s+vs\.?\s+', clean, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        p, d = parts[0].strip(), parts[1].strip()
        out["plaintiff_name"] = p
        out["defendant_name"] = d
        p_corp = 1 if CORP_SUFFIX_RE.search(p) else 0
        d_corp = 1 if CORP_SUFFIX_RE.search(d) else 0
        out["plaintiff_is_corp"] = p_corp
        out["defendant_is_corp"] = d_corp
        out["is_corporation_all"] = 1 if (p_corp and d_corp) else 0
    return out


def analyze_legal_content(text: str, court: str = "") -> dict:
    """
    Upgraded legal NLP extractor targeting the paper's econometric limitations:
    - Context-filtered damages vs. fees/per-unit/sought/cited amounts
    - Disposition-weighted outcome + procedural posture
    - Granular 35 U.S.C. § 287 / VPM / § 292 marking classification
    - Patent numbers, willfulness, enhanced damages, injunction, § 101, NPE, Orange Book
    """
    text_lower = text.lower()
    disposition = extract_disposition_section(text)
    disp_lower = disposition.lower()
    posture = classify_procedural_posture(text_lower)

    # 1. OUTCOME (Weighted toward disposition section, avoiding procedural false positives)
    win_phrases = [
        "judgment for plaintiff", "judgment is entered in favor of plaintiff",
        "plaintiff prevailed", "finding of infringement", "infringes the",
        "claims are not invalid", "defendant is liable", "motion for summary judgment of infringement is granted",
        "denying defendant's motion for summary judgment", "awarding plaintiff",
        "jury found infringement", "judgment on the verdict in favor of plaintiff"
    ]
    loss_phrases = [
        "judgment for defendant", "judgment is entered in favor of defendant",
        "defendant prevailed", "dismissed with prejudice", "dismissed in its entirety",
        "granting defendant's motion for summary judgment",
        "summary judgment of non-infringement", "summary judgment of noninfringement",
        "summary judgment of invalidity", "claims are invalid",
        "fails to state a claim", "no infringement", "does not infringe"
    ]

    # Weight disposition section 3x higher than full body
    win_score = sum(3 for p in win_phrases if p in disp_lower) + sum(1 for p in win_phrases if p in text_lower)
    loss_score = sum(3 for p in loss_phrases if p in disp_lower) + sum(1 for p in loss_phrases if p in text_lower)

    outcome = None
    if win_score > loss_score:
        outcome = 1
    elif loss_score > win_score:
        outcome = 0
    elif posture == "appellate":
        # Appellate holdings only map to plaintiff win if we know who appealed
        if re.search(r'plaintiff.{0,40}appeal', text_lower[:5000]):
            if "reversed" in disp_lower or "vacated" in disp_lower:
                outcome = 1
            elif "affirmed" in disp_lower:
                outcome = 0
        elif re.search(r'defendant.{0,40}appeal', text_lower[:5000]):
            if "affirmed" in disp_lower:
                outcome = 1
            elif "reversed" in disp_lower or "vacated" in disp_lower:
                outcome = 0

    # 2. STRUCTURED MONETARY EXTRACTION (Separating awarded damages from noise)
    sentences = split_legal_sentences(text)
    damages_candidates = []
    fee_candidates = []
    royalty_rates = []
    sought_amounts = []

    cite_noise_re = re.compile(r'\b(F\.\d+d|F\.\s*Supp|U\.S\.|S\.\s*Ct\.|WL\s+\d+)\b')
    award_verbs_re = re.compile(
        r'\b(award(?:ed|s)?|enter(?:ed)?\s+judgment|verdict\s+of|damages\s+of|'
        r'reasonable\s+royalty\s+of|lost\s+profits\s+of|total\s+damages|entitled\s+to)\b',
        re.IGNORECASE
    )
    deny_seek_re = re.compile(
        r'\b(seek(?:s|ing)?|request(?:s|ed)?|claim(?:s|ed)?|demanded|alleged|denied|reject(?:s|ed)?|vacat(?:e|ed))\b',
        re.IGNORECASE
    )
    per_unit_re = re.compile(r'\b(per\s+unit|per\s+article|per\s+device|per\s+product|royalty\s+rate)\b', re.IGNORECASE)
    fee_re = re.compile(r'\b(attorney(?:\'s|s\')?\s+fees?|sanctions?|costs?\s+of|filing\s+fee)\b', re.IGNORECASE)

    for sent in sentences:
        if not MONEY_RE.search(sent):
            continue
        # Skip prior-case citations (usually contain reporter citations + 'v.')
        if cite_noise_re.search(sent) and " v. " in sent:
            continue

        matches = [parse_money_value(m) for m in MONEY_RE.finditer(sent)]
        vals = [v for v in matches if v is not None and v > 0]
        if not vals:
            continue

        s_lower = sent.lower()
        if per_unit_re.search(sent):
            royalty_rates.extend(vals)
        elif fee_re.search(sent) and "damage" not in s_lower:
            if award_verbs_re.search(sent):
                fee_candidates.extend(vals)
        elif "damage" in s_lower or "verdict" in s_lower or "royalty" in s_lower or "lost profit" in s_lower:
            if deny_seek_re.search(sent) and not award_verbs_re.search(sent):
                sought_amounts.extend(vals)
            elif award_verbs_re.search(sent):
                # Filter out § 292 $500 statutory penalty mentions
                filtered = [v for v in vals if not (v == 500.0 and "292" in sent)]
                damages_candidates.extend(filtered)

    # Prefer the largest clearly awarded damages figure (or None if only fees/sought)
    payment_amount = max(damages_candidates) if damages_candidates else None
    payment_found = 1 if payment_amount is not None else 0

    # 3. GRANULAR PATENT MARKING (§ 287 / VPM / § 292)
    mentions_287 = 1 if re.search(r'(?:35\s+u\.?s\.?c\.?\s*§?\s*287|§\s*287\b|patent\s+marking)', text_lower) else 0
    mentions_292 = 1 if re.search(r'(?:35\s+u\.?s\.?c\.?\s*§?\s*292|§\s*292\b|false\s+marking|qui\s+tam)', text_lower) else 0
    vpm_used = 1 if re.search(r'(?:virtual\s+(?:patent\s+)?marking|publicly\s+accessible\s+website|internet\s+address)', text_lower) else 0

    failure_to_mark = bool(re.search(
        r'(?:fail(?:ed|ure)\s+to\s+mark|did\s+not\s+mark|unmarked\s+(?:product|article)|'
        r'pre-?suit\s+damages\s+(?:are\s+)?barred|lack\s+of\s+constructive\s+notice)',
        text_lower
    ))
    compliant_marking = bool(re.search(
        r'(?:complied\s+with\s+(?:§|section)\s*287|properly\s+marked|constructive\s+notice\s+(?:via|through|by)\s+marking|'
        r'consistently\s+marked|substantially\s+all.{0,30}marked)',
        text_lower
    ))

    if mentions_292 and not mentions_287:
        marking_status = "false_marking_292"
    elif failure_to_mark and not compliant_marking:
        marking_status = "failure_to_mark"
    elif vpm_used:
        marking_status = "virtual_marking_vpm"
    elif compliant_marking:
        marking_status = "compliant_physical"
    elif mentions_287:
        marking_status = "287_discussed_ambiguous"
    else:
        marking_status = "none"

    # 4. PATENT NUMBERS (for PatentsView quality/CPC linkage)
    patents = set()
    for block in PATENT_BLOCK_RE.findall(text):
        for pnum in PATENT_NUM_RE.findall(block):
            patents.add(pnum.replace(',', '').upper())
    patent_list = sorted(patents)

    # 5. PAPER-RELEVANT LEGAL & STRATEGIC CONTROLS
    willfulness_alleged = 1 if "willful infringement" in text_lower or "willfully infringed" in text_lower else 0
    willfulness_found = 1 if re.search(r'(?:found|finding|verdict\s+of)\s+willful\s+infringement|infringement\s+was\s+willful', text_lower) else 0
    enhanced_damages = 1 if re.search(r'(?:enhanced\s+damages|treble\s+damages|§\s*284.{0,40}enhanc)', text_lower) else 0
    injunction_granted = 1 if re.search(r'(?:permanent\s+injunction\s+(?:is\s+)?granted|ebay\s+factors.{0,80}grant)', text_lower) else 0

    invalidity_raised = 1 if any(k in text_lower for k in ["invalidity", "obviousness", "anticipation", "35 u.s.c. § 101", "§ 102", "§ 103", "§ 112"]) else 0
    section_101_alice = 1 if ("alice corp" in text_lower or "abstract idea" in text_lower or "§ 101" in text_lower) else 0
    ptab_ipr_mentioned = 1 if any(k in text_lower for k in ["inter partes review", "ptab", "patent trial and appeal board"]) else 0

    npe_indicator = 1 if any(k in text_lower for k in [
        "non-practicing entity", "nonpracticing entity", "patent assertion entity",
        "does not manufacture", "does not make or sell", "sole business is licensing"
    ]) else 0
    orange_book_anda = 1 if any(k in text_lower for k in ["orange book", "hatch-waxman", "anda", "abbreviated new drug application"]) else 0
    is_pro_se = 1 if "pro se" in text_lower[:3000] else 0

    return {
        "procedural_posture": posture,
        "outcome": outcome,
        "payment_found": payment_found,
        "payment_amount": payment_amount,
        "attorney_fees_awarded": max(fee_candidates) if fee_candidates else None,
        "per_unit_royalty_found": 1 if royalty_rates else 0,
        "damages_sought_max": max(sought_amounts) if sought_amounts else None,
        "mentions_287": mentions_287,
        "mentions_292": mentions_292,
        "vpm_used": vpm_used,
        "marking_status": marking_status,
        "patent_numbers": ";".join(patent_list) if patent_list else None,
        "num_patents_in_suit": len(patent_list),
        "willfulness_alleged": willfulness_alleged,
        "willfulness_found": willfulness_found,
        "enhanced_damages": enhanced_damages,
        "injunction_granted": injunction_granted,
        "invalidity_raised": invalidity_raised,
        "section_101_alice": section_101_alice,
        "ptab_ipr_mentioned": ptab_ipr_mentioned,
        "npe_indicator": npe_indicator,
        "orange_book_anda": orange_book_anda,
        "is_pro_se": is_pro_se,
        "text_length_chars": len(text),
    }


# =========================
# SCRAPER HELPERS
# =========================

def generate_urls(query: str, pages: int, case_name: str = "") -> list[str]:
    encoded_q = quote_plus(query)
    case_param = f"&case_name={quote_plus(case_name)}" if case_name else ""
    template = (
        f"{BASE_URL}/?q={encoded_q}&type=o&order_by=dateFiled+desc"
        f"&type=o&order_by=dateFiled+desc&stat_Unpublished=on&stat_Unknown=on&page={{page_num}}"
        #&stat_Published=on&stat_Unpublished=on&stat_Unknown=on&page={{page_num}}
    )
    return [template.format(page_num=i) for i in range(1, pages + 1)]


async def with_retries(coro, *args, **kwargs):
    for attempt in range(RETRIES + 1):
        try:
            return await coro(*args, **kwargs)
        except Exception as e:
            if attempt == RETRIES:
                print(f" Failed after {RETRIES} retries: {e}")
                return None
            await asyncio.sleep((2 ** attempt) + random.uniform(0.5, 1.5))


scrape_sem = asyncio.Semaphore(MAX_CONCURRENT_SCRAPE)
enrich_sem = asyncio.Semaphore(MAX_CONCURRENT_ENRICH)


async def scrape_search_page(context, url: str) -> list[dict]:
    async with scrape_sem:
        page = await context.new_page()
        results_on_page = []
        try:
            print(f"Scanning: {url}")
            await page.goto(url, timeout=80000)
            await asyncio.sleep(random.uniform(6, 8))
            await page.wait_for_selector("article", timeout=30000)

            articles = await page.locator("article").all()
            for article in articles:
                try:
                    title_elem = article.locator("h3.bottom.serif a.visitable")
                    if await title_elem.count() == 0:
                        continue
                    case_name = (await title_elem.inner_text()).strip()
                    href = await title_elem.get_attribute("href")
                    time_elem = article.locator("div.bottom div.inline-block time").first
                    date_filed = await time_elem.get_attribute("datetime") if await time_elem.count() > 0 else None
                    docket_elem = article.locator("span.meta-data-value.select-all").first
                    docket_number = (await docket_elem.inner_text()).strip() if await docket_elem.count() > 0 else None

                    data = {
                        "case_name": case_name,
                        "url": BASE_URL + href if href else None,
                        "date_filed": date_filed,
                        "docket_number": docket_number,
                    }
                    data.update(extract_party_features(case_name))
                    results_on_page.append(data)
                except Exception:
                    continue
        except Exception as e:
            print(f"Search error {url}: {e}")
        finally:
            await page.close()
        return results_on_page


async def enrich_case_details(context, case_data: dict) -> dict:
    async with enrich_sem:
        url = case_data.get("url")
        if not url:
            return case_data

        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:12]
        cache_path = os.path.join(RAW_TEXT_DIR, f"{url_hash}.json")

        # Load from local cache if already scraped
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            case_data["court"] = cached.get("court")
            case_data["judges"] = cached.get("judges")
            case_data.update(analyze_legal_content(cached["text"], cached.get("court") or ""))
            return case_data

        page = await context.new_page()
        safe_name = re.sub(r'[\\/:*?"<>|]', '-', case_data.get("case_name", "Unknown")[:30])

        try:
            print(f"[Enrich] Processing: {safe_name}...")
            await page.goto(url, timeout=60000)
            await asyncio.sleep(random.uniform(4, 7))
            await page.wait_for_load_state("domcontentloaded", timeout=45000)

            court_elem = page.locator("h4.case-court, h4.docket-court").first
            court = (await court_elem.inner_text()).strip() if await court_elem.count() > 0 else None
            case_data["court"] = court

            judges_elem = page.locator("p.judges, span.judges").first
            judges = (await judges_elem.inner_text()).strip() if await judges_elem.count() > 0 else None
            case_data["judges"] = judges

            full_text = ""
            for selector in [
                "div#opinion-content",
                "div#harvard-text",
                "div.section-opinion-content",
                "div.main-document",
                "div.opinion-text",
                "article",
            ]:
                locator = page.locator(selector).first
                if await locator.count() > 0:
                    txt = await locator.inner_text()
                    if len(txt) > 500:
                        full_text = txt
                        break

            if not full_text:
                body_txt = await page.locator("body").inner_text()
                if len(body_txt) > 1000:
                    full_text = body_txt

            if not full_text:
                ts = datetime.now().strftime("%H%M%S")
                await page.screenshot(path=f"{DEBUG_FOLDER}/{safe_name}_{ts}.png", full_page=True)
                return case_data

            # Cache raw text + metadata for reproducible NLP iteration
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"url": url, "court": court, "judges": judges, "text": full_text}, f)

            case_data.update(analyze_legal_content(full_text, court or ""))

        except Exception as e:
            print(f"[Enrich] Error on {url}: {e}")
        finally:
            await page.close()
        return case_data


# =========================
# MAIN & DEDUPLICATION
# =========================

def map_court_group(court_str: str | None) -> str:
    if not court_str:
        return "Unknown"
    c = court_str.lower()
    if "supreme court" in c:
        return "Supreme"
    if "circuit" in c or "appeals" in c:
        return "Appellate"
    if "district" in c:
        return "Federal District"
    return "Other/State"


async def main():
    urls = generate_urls(SEARCH_QUERY, NUM_PAGES, CASE_NAME_FILTER)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False, args=["--start-maximized"])
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
            timezone_id="America/New_York",
        )

        search_results = await asyncio.gather(*[with_retries(scrape_search_page, context, u) for u in urls])
        cases_to_enrich = [c for batch in search_results if batch for c in batch]
        print(f"Found {len(cases_to_enrich)} opinions. Enriching...")

        final_data = await asyncio.gather(*[with_retries(enrich_case_details, context, c) for c in cases_to_enrich])
        await browser.close()

    rows = [r for r in final_data if r]
    if not rows:
        return

    df = pd.DataFrame(rows)
    df["year"] = pd.to_datetime(df["date_filed"], errors="coerce").dt.year
    df["court_group"] = df["court"].apply(map_court_group)

    # Flag docket-level duplicates (e.g., multiple opinions for the same lawsuit)
    df["docket_clean"] = df["docket_number"].fillna("").str.strip().str.lower()
    df["is_docket_duplicate"] = df.duplicated(subset=["court", "docket_clean"], keep="first") & (df["docket_clean"] != "")

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"Saved {len(df)} rows to {OUTPUT_FILE} | Merits-damages found: {df['payment_found'].sum()}")


if __name__ == "__main__":
    asyncio.run(main())
