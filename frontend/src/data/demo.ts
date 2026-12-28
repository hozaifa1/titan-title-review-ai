// Realistic demo data modeled on the actual Titan TitleReviewSummary schema.
// Populated to reflect a real, fully-run review (not the empty heuristic path).

export type Confidence = "high" | "medium" | "low";
export type Flag = "green" | "yellow" | "red";

export interface Citation {
  doc_id: string;
  page: number;
  char_span: [number, number];
  snippet: string;
}

export interface Claim {
  text: string;
  citations: Citation[];
  confidence: Confidence;
}

export interface Section {
  field: string;
  index: number;
  section_name: string;
  summary: Claim[];
  bullet_findings: Claim[];
  gaps: string[];
  flags: Flag[];
}

const C = (
  page: number,
  span: [number, number],
  snippet: string,
  doc_id = "wayne_county_commitment_0"
): Citation => ({ doc_id, page, char_span: span, snippet });

export const matter = {
  matter_id: "wayne_county_commitment_0",
  property_address: "1240 Meridian Row, Detroit, Wayne County, MI 48226",
  parcel_id: "APN 13-001-428-007",
  effective_date: "2026-04-22",
  proposed_insured: "Cardinal Holdings LLC, a Michigan limited liability company",
  policy_amount: "2,000,000",
  generated_at: "2026-05-14",
  model: "cerebras / llama-3.3-70b → gemini-2.0-flash",
  rules_version: "s4_open_encumbrances_and_liens@v3",
  overall_risk: "curable_issues" as "clear" | "curable_issues" | "material_defect",
  doc_type: "ALTA Commitment for Title Insurance",
};

export const overallSummary: Claim[] = [
  {
    text: "The preliminary review classifies this commitment as having curable issues. Vesting and the insured estate are supported by Schedule A; two open monetary liens and a recorded utility easement require resolution or affirmative coverage before closing.",
    citations: [
      C(1, [0, 3566], "SAMPLE COMMITMENT FOR TITLE INSURANCE — Schedule A vested owner and estate"),
      C(3, [3133, 6836], "Schedule B-I requirements: instruments to be recorded prior to or after closing"),
    ],
    confidence: "high",
  },
];

export const sections: Section[] = [
  {
    field: "s1_vesting_and_estate",
    index: 1,
    section_name: "Vesting and Estate",
    summary: [
      {
        text: "Fee simple title is vested of record in Sam Seller, an unmarried individual, per the Schedule A vesting recital. Confirm marital and capacity status against the vesting deed prior to closing.",
        citations: [C(1, [412, 980], "Title to the estate or interest in the land is at the Effective Date vested in: Sam Seller")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "Estate or interest: Fee Simple.",
        citations: [C(1, [988, 1042], "The estate or interest in the land described is Fee Simple")],
        confidence: "high",
      },
    ],
    gaps: ["Vesting deed recording reference not present in Schedule A; pull from back-title."],
    flags: ["green"],
  },
  {
    field: "s2_legal_description",
    index: 2,
    section_name: "Legal Description",
    summary: [
      {
        text: "Lot 7, Block 4 of the Meridian Row Subdivision, City of Detroit, as recorded in Plat Book 112, Page 38, Wayne County Records. Metes-and-bounds caption matches the platted parcel.",
        citations: [C(2, [120, 690], "Lot 7, Block 4, MERIDIAN ROW SUBDIVISION, as recorded in Liber 112 of Plats, Page 38")],
        confidence: "high",
      },
    ],
    bullet_findings: [],
    gaps: ["Confirm the platted description against the ALTA/NSPS survey before issuing extended coverage."],
    flags: ["green"],
  },
  {
    field: "s3_chain_of_title",
    index: 3,
    section_name: "Chain of Title",
    summary: [
      {
        text: "Chain of title is supported by three recorded instruments spanning 2009–2021, with no apparent gap in the record. Each link carries a Liber/Page reference.",
        citations: [C(2, [700, 1480], "Warranty Deed, Liber 49021 Page 233 ... Warranty Deed, Liber 53870 Page 12")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "2021 — Warranty Deed, Greer → Sam Seller (Liber 53870, Pg 12).",
        citations: [C(2, [1180, 1480], "Warranty Deed dated 03/2021, Grantor Greer Family Trust, Grantee Sam Seller")],
        confidence: "high",
      },
      {
        text: "2009 — Warranty Deed, Okafor → Greer Family Trust (Liber 49021, Pg 233).",
        citations: [C(2, [700, 1000], "Warranty Deed dated 06/2009, Grantor M. Okafor, Grantee Greer Family Trust")],
        confidence: "medium",
      },
    ],
    gaps: [],
    flags: ["green"],
  },
  {
    field: "s4_open_encumbrances_and_liens",
    index: 4,
    section_name: "Open Encumbrances and Liens",
    summary: [
      {
        text: "Two open monetary encumbrances of record. The 2021 purchase-money mortgage to Comerica appears unreleased; a 2023 municipal water lien is recorded and unsatisfied. Both must be paid off or insured over.",
        citations: [
          C(3, [3133, 4200], "Mortgage to Comerica Bank, original principal $1,180,000, Liber 53870 Page 41, unreleased of record"),
          C(3, [4400, 5100], "City of Detroit Water & Sewerage Dept. lien, $4,820.16, recorded 11/2023"),
        ],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "OPEN — Mortgage, Comerica Bank, $1,180,000 (Liber 53870/41). Requires payoff and recorded discharge.",
        citations: [C(3, [3133, 4200], "Mortgage to Comerica Bank ... unreleased of record")],
        confidence: "high",
      },
      {
        text: "OPEN — Municipal water lien, $4,820.16, City of Detroit (rec. 11/2023).",
        citations: [C(3, [4400, 5100], "City of Detroit Water & Sewerage Dept. lien, $4,820.16")],
        confidence: "high",
      },
    ],
    gaps: ["Obtain written payoff statements for both liens dated within 30 days of closing."],
    flags: ["red"],
  },
  {
    field: "s5_easements_and_restrictions",
    index: 5,
    section_name: "Easements and Restrictions",
    summary: [
      {
        text: "One recorded utility easement along the rear ten feet in favor of DTE Energy. Subdivision restrictions of record run with the land; none appear to be violated by current use.",
        citations: [C(4, [220, 980], "Easement to DTE Energy over the rear 10 feet for utility purposes, Liber 50112 Page 9")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "Utility easement — DTE Energy, rear 10 ft (Liber 50112/9). Plot on survey to confirm no encroachment.",
        citations: [C(4, [220, 980], "Easement to DTE Energy over the rear 10 feet")],
        confidence: "high",
      },
    ],
    gaps: ["Recorded declaration of restrictions referenced but not attached; obtain full text."],
    flags: ["yellow"],
  },
  {
    field: "s6_requirements_schedule_b_i",
    index: 6,
    section_name: "Requirements — Schedule B-I",
    summary: [
      {
        text: "Schedule B-I sets four closing requirements: payoff of the Comerica mortgage, satisfaction of the municipal lien, execution and recording of the insured deed, and a current bring-down search.",
        citations: [C(3, [3133, 6836], "mortgage to be insured must be signed, delivered and recorded ... bring-down search prior to closing")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "R-1 — Record satisfaction of Comerica mortgage (Liber 53870/41).",
        citations: [C(3, [3133, 4200], "satisfaction of the mortgage of record")],
        confidence: "high",
      },
      {
        text: "R-3 — Execute and record deed from Sam Seller to Cardinal Holdings LLC.",
        citations: [C(3, [5200, 5900], "Deed to the insured to be executed, delivered and recorded")],
        confidence: "high",
      },
    ],
    gaps: [],
    flags: ["yellow"],
  },
  {
    field: "s7_exceptions_schedule_b_ii",
    index: 7,
    section_name: "Exceptions — Schedule B-II",
    summary: [
      {
        text: "Schedule B-II carries the five standard exceptions plus a special exception for the DTE easement. The survey and parties-in-possession exceptions are removable upon a current ALTA/NSPS survey and owner's affidavit.",
        citations: [C(4, [6307, 8200], "permitted to remove this exception provided that a further title search ... and a title affidavit is obtained")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "Standard survey exception — removable with current ALTA/NSPS survey.",
        citations: [C(4, [6307, 7200], "bring-down search is completed prior to closing")],
        confidence: "medium",
      },
    ],
    gaps: ["Determine whether owner elects extended coverage to delete standard exceptions."],
    flags: ["yellow"],
  },
  {
    field: "s8_taxes_and_survey_matters",
    index: 8,
    section_name: "Taxes and Survey Matters",
    summary: [
      {
        text: "2025 ad valorem taxes are paid; the 2026 summer installment is not yet due. No delinquent taxes of record. No survey of record on file; a current survey is recommended given the rear easement.",
        citations: [C(4, [8300, 9400], "Taxes for the year 2025 are PAID. Taxes for 2026 are a lien not yet due and payable")],
        confidence: "high",
      },
    ],
    bullet_findings: [
      {
        text: "2025 taxes PAID; parcel 13-001-428-007.",
        citations: [C(4, [8300, 8900], "Taxes for the year 2025 are PAID")],
        confidence: "high",
      },
    ],
    gaps: ["No survey of record; commission ALTA/NSPS survey to clear standard exception."],
    flags: ["yellow"],
  },
];

export const openQuestions: string[] = [
  "Obtain Comerica mortgage payoff statement dated within 30 days of closing.",
  "Confirm satisfaction/release of the City of Detroit water lien ($4,820.16).",
  "Pull recorded vesting deed reference for Sam Seller to complete Schedule A.",
  "Obtain full recorded text of the subdivision declaration of restrictions.",
  "Commission a current ALTA/NSPS survey to clear the standard survey exception.",
];

// Pipeline stages mirror the real architecture (parse → extract → index → draft → learn)
export interface PipelineStage {
  id: string;
  title: string;
  detail: string;
  tech: string[];
  ms: number;
}

export const pipeline: PipelineStage[] = [
  {
    id: "parse",
    title: "Parse & Classify",
    detail: "Page classifier routes typed pages to pdfplumber, scanned pages to Docling OCR, and handwritten pages to the Qwen2.5-VL hook.",
    tech: ["pdfplumber", "Docling OCR", "Qwen2.5-VL", "page classifier"],
    ms: 1180,
  },
  {
    id: "extract",
    title: "Extract Typed Schema",
    detail: "BAML drives a multi-provider LLM to emit a typed TitleDocument with character-level provenance. A regex/heuristic fallback runs underneath.",
    tech: ["BAML", "TitleDocument", "char-span provenance", "Pydantic v2"],
    ms: 940,
  },
  {
    id: "index",
    title: "Hybrid Index",
    detail: "Semantic chunks are embedded with BGE-M3 (dense) and BM25 (sparse), stored in Qdrant, fused with Reciprocal Rank Fusion, and reranked.",
    tech: ["BGE-M3", "BM25", "Qdrant", "RRF", "bge-reranker-v2-m3"],
    ms: 760,
  },
  {
    id: "draft",
    title: "Draft 8 ALTA Sections",
    detail: "All eight sections fan out in parallel against retrieved evidence under per-provider locks, each with inline [doc:page:span] citations.",
    tech: ["parallel fan-out", "per-provider locks", "inline citations", "8 ALTA sections"],
    ms: 1320,
  },
  {
    id: "learn",
    title: "Learn from Edits",
    detail: "Operator edits are diffed to SQLite, embedded into Qdrant as few-shot memory, and distilled by an LLM-as-judge into versioned YAML rules.",
    tech: ["field diff", "edit memory", "LLM-as-judge", "rules/*.yaml"],
    ms: 880,
  },
];

export interface Metric {
  label: string;
  pre: number;
  post: number;
  unit?: string;
  lowerBetter?: boolean;
  fmt?: (n: number) => string;
}

export const metrics: Metric[] = [
  { label: "Field edit distance", pre: 0.913, post: 0.829, lowerBetter: true, fmt: (n) => n.toFixed(3) },
  { label: "Faithfulness", pre: 0.786, post: 0.91, fmt: (n) => n.toFixed(3) },
  { label: "Answer relevancy", pre: 0.455, post: 0.539, fmt: (n) => n.toFixed(3) },
  { label: "Citation accuracy", pre: 0.324, post: 0.46, fmt: (n) => n.toFixed(3) },
  { label: "Rule application rate", pre: 0.0, post: 0.7, fmt: (n) => n.toFixed(2) },
  { label: "Retrieval recall@5", pre: 1.0, post: 1.0, fmt: (n) => n.toFixed(3) },
];

// Learning-loop demo: a single field edited, captured, distilled, regenerated.
export const learnDemo = {
  section: "Open Encumbrances and Liens",
  field: "s4 · bullet_findings[0]",
  before:
    "The source extraction identifies 0 open lien or encumbrance record(s).",
  after:
    "OPEN — Mortgage, Comerica Bank, $1,180,000 (Liber 53870/41). Requires recorded discharge before closing.",
  rule: {
    section: "s4_open_encumbrances_and_liens",
    version: "v3",
    rules: [
      "Treat any mortgage without a recorded discharge as OPEN, not released.",
      "State creditor, original principal, and Liber/Page for every monetary lien.",
      "Flag the section red when an unreleased mortgage exceeds 50% of policy amount.",
    ],
  },
};
