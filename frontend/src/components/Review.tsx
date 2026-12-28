import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ChevronDown, AlertTriangle, CircleHelp, ScrollText } from "lucide-react";
import { Section, SectionHeading, FlagDot, ConfidenceBadge, flagColor, flagLabel } from "./ui";
import CitationChip from "./Citation";
import { sections, matter, overallSummary, openQuestions, type Section as Sec } from "../data/demo";

const riskMeta: Record<string, { label: string; color: string; note: string }> = {
  clear: { label: "Clear to insure", color: "var(--color-verde)", note: "No open defects identified" },
  curable_issues: { label: "Curable issues", color: "var(--color-amber)", note: "Resolvable before closing" },
  material_defect: { label: "Material defect", color: "var(--color-rust)", note: "Requires escalation" },
};

export default function Review() {
  const risk = riskMeta[matter.overall_risk];
  return (
    <Section id="review" className="py-24">
      <SectionHeading
        eyebrow="The review workspace"
        title={
          <>
            Eight ALTA sections, each <span className="gold-text italic">cited</span> and flagged.
          </>
        }
        intro="This is what an operator opens: a structured Title Review Summary where every line traces back to a document span, and the risk posture is computed from the section flags."
      />

      {/* Matter header */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
        transition={{ duration: 0.6 }}
        className="card overflow-hidden rounded-2xl"
      >
        <div className="flex flex-col gap-6 p-7 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex items-center gap-3">
              <ScrollText size={18} className="text-gold" />
              <span className="chip text-faint">{matter.matter_id}</span>
            </div>
            <h3 className="mt-3 font-display text-2xl text-fg">{matter.property_address}</h3>
            <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1.5 text-[14px] text-muted">
              <Meta label="Parcel" value={matter.parcel_id} />
              <Meta label="Effective" value={matter.effective_date} />
              <Meta label="Insured" value={matter.proposed_insured} />
              <Meta label="Policy" value={`$${matter.policy_amount}`} />
            </div>
          </div>

          {/* Risk dial */}
          <div
            className="flex shrink-0 items-center gap-4 rounded-xl border px-5 py-4"
            style={{ borderColor: `${risk.color}55`, background: `${risk.color}10` }}
          >
            <div className="relative flex h-12 w-12 items-center justify-center">
              <span
                className="absolute inset-0 rounded-full"
                style={{ boxShadow: `0 0 0 2px ${risk.color}, 0 0 20px ${risk.color}66` }}
              />
              <AlertTriangle size={18} style={{ color: risk.color }} />
            </div>
            <div>
              <div className="chip text-faint">overall risk</div>
              <div className="font-display text-lg" style={{ color: risk.color }}>
                {risk.label}
              </div>
              <div className="text-[12.5px] text-muted">{risk.note}</div>
            </div>
          </div>
        </div>

        {/* Overall summary band */}
        <div className="border-t border-white/8 bg-ink-950/40 px-7 py-5">
          {overallSummary.map((claim, i) => (
            <p key={i} className="text-[14px] leading-relaxed text-fg/90">
              {claim.text}{" "}
              {claim.citations.map((c, j) => (
                <CitationChip key={j} c={c} />
              ))}
            </p>
          ))}
          <div className="mt-3 flex items-center gap-3">
            <span className="chip text-faint">model</span>
            <span className="chip text-muted">{matter.model}</span>
            <span className="chip text-faint">·</span>
            <span className="chip text-gold/80">{matter.rules_version}</span>
          </div>
        </div>
      </motion.div>

      {/* Section list */}
      <div className="mt-6 grid gap-3">
        {sections.map((s, i) => (
          <SectionRow key={s.field} s={s} delay={i * 0.04} defaultOpen={s.index <= 1 || s.flags[0] === "red"} />
        ))}
      </div>

      {/* Open questions */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
        transition={{ duration: 0.6 }}
        className="card mt-6 rounded-2xl p-7"
      >
        <div className="flex items-center gap-3">
          <CircleHelp size={17} className="text-gold" />
          <h4 className="font-display text-lg text-fg">Open questions for client</h4>
          <span className="chip rounded-full border border-white/10 px-2 py-0.5 text-faint">
            {openQuestions.length}
          </span>
        </div>
        <ul className="mt-4 grid gap-2.5 sm:grid-cols-2">
          {openQuestions.map((q, i) => (
            <li key={i} className="flex gap-3 text-[14.5px] text-muted">
              <span className="mt-[5px] h-1.5 w-1.5 shrink-0 rounded-full bg-gold/50" />
              {q}
            </li>
          ))}
        </ul>
      </motion.div>
    </Section>
  );
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="chip text-faint">{label}</span>
      <span className="text-fg/80">{value}</span>
    </span>
  );
}

function SectionRow({ s, delay, defaultOpen }: { s: Sec; delay: number; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(!!defaultOpen);
  const flag = s.flags[0] ?? "yellow";
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-40px" }}
      transition={{ duration: 0.5, delay }}
      className="card card-hover overflow-hidden rounded-xl"
    >
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-4 px-6 py-4 text-left"
      >
        <span className="font-mono text-[13.5px] text-faint">S{s.index}</span>
        <FlagDot flag={flag} />
        <span className="flex-1 font-display text-[17px] text-fg">{s.section_name}</span>
        <span
          className="chip hidden rounded-full px-2 py-0.5 sm:inline"
          style={{ color: flagColor[flag], background: `${flagColor[flag]}14` }}
        >
          {flagLabel[flag]}
        </span>
        <span className="chip text-faint">
          {s.summary.length + s.bullet_findings.length} claims
        </span>
        <ChevronDown
          size={16}
          className="text-muted transition-transform"
          style={{ transform: open ? "rotate(180deg)" : "none" }}
        />
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.32, ease: [0.16, 1, 0.3, 1] }}
            className="overflow-hidden"
          >
            <div className="border-t border-white/8 px-6 py-5">
              {/* summary claims */}
              <div className="space-y-4">
                {s.summary.map((claim, i) => (
                  <div key={i} className="flex gap-3">
                    <span className="mt-1 h-4 w-[3px] shrink-0 rounded-full bg-gold/60" />
                    <div>
                      <p className="text-[14px] leading-relaxed text-fg/90">
                        {claim.text}{" "}
                        {claim.citations.map((c, j) => (
                          <CitationChip key={j} c={c} />
                        ))}
                      </p>
                      <div className="mt-1.5">
                        <ConfidenceBadge value={claim.confidence} />
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* bullet findings */}
              {s.bullet_findings.length > 0 && (
                <div className="mt-5">
                  <div className="chip mb-2 text-faint">findings</div>
                  <ul className="space-y-2.5">
                    {s.bullet_findings.map((b, i) => (
                      <li key={i} className="flex gap-3 text-[14.5px] leading-relaxed text-muted">
                        <span className="mt-[6px] h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: flagColor[flag] }} />
                        <span>
                          {b.text}{" "}
                          {b.citations.map((c, j) => (
                            <CitationChip key={j} c={c} />
                          ))}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* gaps */}
              {s.gaps.length > 0 && (
                <div className="mt-5 rounded-lg border border-amber/20 bg-amber/[0.05] px-4 py-3">
                  <div className="chip mb-1.5 text-amber">gaps · operator confirmation</div>
                  <ul className="space-y-1">
                    {s.gaps.map((g, i) => (
                      <li key={i} className="text-[14px] leading-relaxed text-muted">
                        — {g}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
