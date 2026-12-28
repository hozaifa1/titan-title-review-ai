import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { PencilLine, Database, Sparkles, RefreshCw, Check } from "lucide-react";
import { Section, SectionHeading } from "./ui";
import { learnDemo } from "../data/demo";

const steps = [
  { id: "edit", label: "Capture edit", icon: PencilLine, blurb: "Field-level diff → EditEvent" },
  { id: "memory", label: "Embed to memory", icon: Database, blurb: "BGE-M3 → Qdrant few-shot" },
  { id: "distill", label: "Distill rules", icon: Sparkles, blurb: "LLM-as-judge → YAML" },
  { id: "regen", label: "Regenerate", icon: RefreshCw, blurb: "Rules + few-shot injected" },
];

export default function Learning() {
  const [stage, setStage] = useState(0); // 0 = nothing, 1..4 done
  const advance = () => setStage((s) => Math.min(s + 1, 4));
  const reset = () => setStage(0);

  return (
    <Section id="learning" className="py-24">
      <SectionHeading
        eyebrow="The learning loop"
        title={
          <>
            It learns from edits — <span className="gold-text italic">retrieval, not fine-tuning</span>.
          </>
        }
        intro="When an operator corrects a field, Titan diffs it, stores the pair as few-shot memory, and distills the pattern into a versioned rule that gets injected into the next draft. Every step is inspectable."
      />

      <div className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
        {/* Edit diff card */}
        <div className="card rounded-2xl p-6">
          <div className="mb-4 flex items-center justify-between">
            <span className="chip text-faint">{learnDemo.field}</span>
            <span className="chip rounded-full border border-white/10 px-2 py-0.5 text-muted">
              {learnDemo.section}
            </span>
          </div>

          <div className="space-y-3">
            <DiffLine kind="before" text={learnDemo.before} />
            <DiffLine kind="after" text={learnDemo.after} active={stage >= 1} />
          </div>

          {/* distilled rule reveal */}
          <AnimatePresence>
            {stage >= 3 && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                className="mt-5 overflow-hidden rounded-lg border border-gold/25 bg-gold/[0.05] p-4"
              >
                <div className="mb-2 flex items-center gap-2">
                  <Sparkles size={13} className="text-gold" />
                  <span className="chip text-gold">
                    rules/{learnDemo.rule.section}.yaml · {learnDemo.rule.version}
                  </span>
                </div>
                <ul className="space-y-1.5 font-mono text-[12.5px] leading-relaxed text-muted">
                  {learnDemo.rule.rules.map((r, i) => (
                    <motion.li
                      key={i}
                      initial={{ opacity: 0, x: -6 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: 0.1 + i * 0.12 }}
                      className="flex gap-2"
                    >
                      <span className="text-gold/50">-</span>
                      {r}
                    </motion.li>
                  ))}
                </ul>
              </motion.div>
            )}
          </AnimatePresence>

          {/* regenerated badge */}
          <AnimatePresence>
            {stage >= 4 && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                className="mt-4 flex items-center gap-2 rounded-lg border border-verde/30 bg-verde/[0.07] px-4 py-3"
              >
                <Check size={15} className="text-verde" />
                <span className="text-[14.5px] text-verde">
                  Next draft regenerated with {learnDemo.rule.version} rules + few-shot memory applied.
                </span>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Step rail */}
        <div className="flex flex-col">
          <div className="relative flex-1 space-y-3">
            {steps.map((step, i) => {
              const done = stage > i;
              const current = stage === i;
              const Icon = step.icon;
              return (
                <motion.div
                  key={step.id}
                  animate={{
                    borderColor: done
                      ? "rgba(95,184,154,0.3)"
                      : current
                      ? "rgba(201,162,75,0.5)"
                      : "rgba(255,255,255,0.07)",
                    opacity: stage >= i ? 1 : 0.5,
                  }}
                  className="flex items-center gap-4 rounded-xl border bg-ink-900/50 px-5 py-4"
                >
                  <div
                    className="flex h-9 w-9 items-center justify-center rounded-full border"
                    style={{
                      borderColor: done ? "var(--color-verde)" : current ? "var(--color-gold)" : "rgba(255,255,255,0.12)",
                      background: done ? "rgba(95,184,154,0.1)" : current ? "rgba(201,162,75,0.1)" : "transparent",
                    }}
                  >
                    {done ? <Check size={15} className="text-verde" /> : <Icon size={15} className={current ? "text-gold" : "text-faint"} />}
                  </div>
                  <div className="flex-1">
                    <div className={`text-[14px] font-medium ${stage >= i ? "text-fg" : "text-muted"}`}>
                      {step.label}
                    </div>
                    <div className="chip text-faint">{step.blurb}</div>
                  </div>
                  <span className="font-mono text-[12.5px] text-faint">0{i + 1}</span>
                </motion.div>
              );
            })}
          </div>

          <div className="mt-4 flex gap-3">
            <button
              onClick={stage >= 4 ? reset : advance}
              className="flex flex-1 items-center justify-center gap-2 rounded-lg bg-gold px-4 py-3 text-[14.5px] font-medium text-ink-950 transition-all hover:bg-gold-bright"
            >
              {stage === 0 && <>Capture this edit →</>}
              {stage === 1 && <>Embed to memory →</>}
              {stage === 2 && <>Distill rules →</>}
              {stage === 3 && <>Regenerate draft →</>}
              {stage >= 4 && <><RotateIcon /> Run again</>}
            </button>
          </div>
        </div>
      </div>
    </Section>
  );
}

function RotateIcon() {
  return <RefreshCw size={14} />;
}

function DiffLine({ kind, text, active = true }: { kind: "before" | "after"; text: string; active?: boolean }) {
  const before = kind === "before";
  return (
    <motion.div
      animate={{ opacity: active ? 1 : 0.4 }}
      className="rounded-lg border px-4 py-3"
      style={{
        borderColor: before ? "rgba(217,108,79,0.22)" : "rgba(95,184,154,0.28)",
        background: before ? "rgba(217,108,79,0.05)" : "rgba(95,184,154,0.06)",
      }}
    >
      <div className="mb-1.5 flex items-center gap-2">
        <span
          className="font-mono text-[11.5px] font-bold"
          style={{ color: before ? "var(--color-rust)" : "var(--color-verde)" }}
        >
          {before ? "−" : "+"}
        </span>
        <span className="chip" style={{ color: before ? "var(--color-rust)" : "var(--color-verde)" }}>
          {before ? "operator removed" : "operator wrote"}
        </span>
      </div>
      <p className="text-[14.5px] leading-relaxed text-fg/90">{text}</p>
    </motion.div>
  );
}
