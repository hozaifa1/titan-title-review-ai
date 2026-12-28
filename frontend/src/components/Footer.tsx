import { Section } from "./ui";

const stack = [
  "BAML", "Qdrant", "BGE-M3", "BM25", "RRF", "bge-reranker-v2-m3",
  "Pydantic v2", "SQLite", "Docling", "pdfplumber", "Qwen2.5-VL", "Langfuse", "structlog",
];

export default function Footer() {
  return (
    <footer className="relative z-10 mt-12 border-t border-white/8">
      <Section className="py-16">
        <div className="grid gap-10 md:grid-cols-[1.4fr_1fr]">
          <div>
            <div className="flex items-center gap-3">
              <svg width="24" height="24" viewBox="0 0 32 32" fill="none">
                <circle cx="16" cy="16" r="10.5" stroke="#C9A24B" strokeWidth="1.3" />
                <path d="M16 9.5L18 14.5L23 16L18 17.5L16 22.5L14 17.5L9 16L14 14.5L16 9.5Z" fill="#E0B65C" />
              </svg>
              <span className="font-display text-xl">Titan</span>
            </div>
            <p className="mt-4 max-w-md text-[14px] leading-relaxed text-muted">
              A grounded, cited, self-improving title-review pipeline. Output is evidence the
              operator confirms — never self-certifying. Every external call has an offline
              fallback, so it works with no API key.
            </p>
            <div className="mt-5 flex flex-wrap gap-1.5">
              {stack.map((s) => (
                <span key={s} className="chip rounded border border-white/8 bg-white/[0.03] px-2 py-0.5 text-faint">
                  {s}
                </span>
              ))}
            </div>
          </div>

          <div className="flex flex-col gap-3 md:items-end">
            <div className="chip text-faint">author</div>
            <div className="font-display text-lg text-fg">S. M. Hozaifa Hossain</div>
            <a
              href="https://github.com/hozaifa1/titan-title-review-ai"
              className="text-[14.5px] text-muted transition-colors hover:text-gold"
            >
              github.com/hozaifa1/titan-title-review-ai
            </a>
            <span className="mt-4 chip text-faint">MIT Licensed · 2026</span>
          </div>
        </div>

        <div className="rule-x mt-12 mb-6" />
        <div className="flex flex-wrap items-center justify-between gap-3 text-[13px] text-faint">
          <span className="chip">titan · title-review-ai · v0.1</span>
          <span>Built for an AI Engineer assessment — grounded over generative.</span>
        </div>
      </Section>
    </footer>
  );
}
