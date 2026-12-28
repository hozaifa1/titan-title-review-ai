import { useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { FileText, Check, Loader2, Play, RotateCcw } from "lucide-react";
import { Section, SectionHeading } from "./ui";
import { pipeline, matter } from "../data/demo";

type StageState = "idle" | "running" | "done";

export default function Ingest() {
  const [running, setRunning] = useState(false);
  const [active, setActive] = useState(-1);
  const [states, setStates] = useState<StageState[]>(pipeline.map(() => "idle"));
  const [log, setLog] = useState<string[]>([]);
  const timers = useRef<number[]>([]);

  const reset = () => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
    setRunning(false);
    setActive(-1);
    setStates(pipeline.map(() => "idle"));
    setLog([]);
  };

  const run = () => {
    reset();
    setRunning(true);
    let acc = 0;
    pipeline.forEach((stage, i) => {
      const startT = window.setTimeout(() => {
        setActive(i);
        setStates((s) => s.map((v, idx) => (idx === i ? "running" : v)));
        setLog((l) => [...l, `▸ ${stage.title.toLowerCase()} …`]);
      }, acc);
      timers.current.push(startT);
      acc += stage.ms;
      const endT = window.setTimeout(() => {
        setStates((s) => s.map((v, idx) => (idx === i ? "done" : v)));
        setLog((l) => [...l, `  ✓ ${stage.tech[0]} (${(stage.ms / 1000).toFixed(2)}s)`]);
        if (i === pipeline.length - 1) {
          setActive(-1);
          setRunning(false);
          setLog((l) => [...l, `── summary ready · ${matter.matter_id}`]);
        }
      }, acc);
      timers.current.push(endT);
    });
  };

  useEffect(() => () => timers.current.forEach(clearTimeout), []);

  const logRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" });
  }, [log]);

  return (
    <Section id="ingest" className="py-24">
      <SectionHeading
        eyebrow="Live ingest"
        title={
          <>
            Drop a document. Watch it become <span className="gold-text italic">evidence</span>.
          </>
        }
        intro="A title commitment, a deed, a handwritten conveyance, an ALTA survey — anything. Press run to watch the page route through parse, extract, index, draft, and learn."
      />

      <div className="grid gap-6 lg:grid-cols-[0.85fr_1.15fr]">
        {/* Document preview */}
        <div className="relative">
          <div className="parchment relative aspect-[3/3.6] overflow-hidden rounded-md p-7">
            {running && (
              <div className="scanline absolute inset-x-0 top-0 z-20 h-24 bg-gradient-to-b from-gold/30 to-transparent" />
            )}
            <div className="flex items-center justify-between border-b border-paper-ink/15 pb-3">
              <span className="font-mono text-[11.5px] uppercase tracking-[0.2em] text-paper-ink/60">
                Commitment · Wayne Co.
              </span>
              <FileText size={15} className="text-paper-ink/50" />
            </div>
            <h4 className="mt-4 font-display text-lg leading-tight text-paper-ink">
              Sample Commitment for Title Insurance
            </h4>
            <div className="mt-4 space-y-2.5">
              {[
                "SCHEDULE A — Effective Date 04/22/2026",
                "Vested owner: Sam Seller, an unmarried individual",
                "Estate or interest: Fee Simple",
                "Lot 7, Block 4 · Meridian Row Subdivision",
                "Liber 112 of Plats, Page 38 · Wayne County",
              ].map((t, i) => (
                <div key={i} className="flex gap-2">
                  <span className="font-mono text-[11.5px] text-paper-ink/40">{i + 1}.</span>
                  <span className="text-[13.5px] leading-relaxed text-paper-ink/80">{t}</span>
                </div>
              ))}
            </div>
            <div className="mt-5 space-y-1.5 opacity-55">
              {[92, 78, 85, 70, 88, 64, 80].map((w, i) => (
                <div key={i} className="h-[6px] rounded-sm bg-paper-ink/15" style={{ width: `${w}%` }} />
              ))}
            </div>
            <div className="absolute bottom-5 right-6 flex h-12 w-12 items-center justify-center rounded-full border border-gold/50 bg-paper-dim/60">
              <span className="font-mono text-[8px] tracking-widest text-paper-ink/60">SEAL</span>
            </div>
          </div>

          <div className="mt-4 flex gap-3">
            <button
              onClick={run}
              disabled={running}
              className="group flex flex-1 items-center justify-center gap-2 rounded-lg bg-gold px-4 py-3 text-[14.5px] font-medium text-ink-950 transition-all hover:bg-gold-bright disabled:opacity-50"
            >
              {running ? <Loader2 size={15} className="animate-spin" /> : <Play size={14} />}
              {running ? "Processing…" : "Run pipeline"}
            </button>
            <button
              onClick={reset}
              className="flex items-center justify-center rounded-lg border border-white/10 px-4 text-muted transition-colors hover:text-fg"
            >
              <RotateCcw size={15} />
            </button>
          </div>
        </div>

        {/* Stage tracker + console */}
        <div className="flex flex-col gap-4">
          <div className="space-y-2.5">
            {pipeline.map((stage, i) => {
              const st = states[i];
              return (
                <motion.div
                  key={stage.id}
                  animate={{
                    borderColor:
                      st === "running"
                        ? "rgba(201,162,75,0.5)"
                        : st === "done"
                        ? "rgba(95,184,154,0.3)"
                        : "rgba(255,255,255,0.07)",
                  }}
                  className="flex items-center gap-4 rounded-lg border bg-ink-900/50 px-4 py-3"
                >
                  <div className="flex h-8 w-8 items-center justify-center rounded-full border"
                    style={{
                      borderColor:
                        st === "done" ? "var(--color-verde)" : st === "running" ? "var(--color-gold)" : "rgba(255,255,255,0.12)",
                    }}
                  >
                    {st === "done" ? (
                      <Check size={15} className="text-verde" />
                    ) : st === "running" ? (
                      <Loader2 size={15} className="animate-spin text-gold" />
                    ) : (
                      <span className="font-mono text-[12.5px] text-faint">{i + 1}</span>
                    )}
                  </div>
                  <div className="flex-1">
                    <div className="flex items-center justify-between">
                      <span className={`text-[15px] font-medium ${st === "idle" ? "text-muted" : "text-fg"}`}>
                        {stage.title}
                      </span>
                      <span className="chip text-faint">
                        {st === "done" ? `${(stage.ms / 1000).toFixed(2)}s` : st === "running" ? "···" : ""}
                      </span>
                    </div>
                    {st === "running" && (
                      <motion.div
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: "auto" }}
                        className="mt-1 overflow-hidden text-[12.5px] text-gold/80"
                      >
                        {stage.tech.join(" · ")}
                      </motion.div>
                    )}
                  </div>
                </motion.div>
              );
            })}
          </div>

          {/* console */}
          <div
            ref={logRef}
            className="h-[148px] overflow-y-auto rounded-lg border border-white/8 bg-ink-950/80 p-4 font-mono text-[13px] leading-relaxed dotgrid"
          >
            <div className="text-faint">$ python -m titan.cli draft commitment.pdf --with-learning</div>
            <AnimatePresence>
              {log.map((line, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  className={line.includes("✓") ? "text-verde" : line.includes("──") ? "text-gold-bright" : "text-muted"}
                >
                  {line}
                </motion.div>
              ))}
            </AnimatePresence>
            {!log.length && <div className="mt-1 text-faint/60">awaiting run…</div>}
          </div>
        </div>
      </div>
    </Section>
  );
}
