import { motion } from "framer-motion";
import { Section, SectionHeading } from "./ui";
import { metrics } from "../data/demo";

export default function Eval() {
  return (
    <Section id="eval" className="py-24">
      <SectionHeading
        eyebrow="Evaluation"
        title={
          <>
            Paired pre / post-learning, on <span className="gold-text italic">five held-out</span> documents.
          </>
        }
        intro="The same documents get measurably closer to human gold after the system has seen 24 simulated operator edits and run one rule-distillation pass. Edit distance is the headline number."
      />

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {metrics.map((m, i) => {
          const fmt = m.fmt ?? ((n: number) => n.toFixed(2));
          const delta = m.post - m.pre;
          const improved = m.lowerBetter ? delta < 0 : delta > 0;
          const neutral = Math.abs(delta) < 1e-9;
          const max = Math.max(m.pre, m.post, 1);
          const color = neutral ? "var(--color-muted)" : improved ? "var(--color-verde)" : "var(--color-rust)";
          return (
            <motion.div
              key={m.label}
              initial={{ opacity: 0, y: 18 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: "-40px" }}
              transition={{ duration: 0.5, delay: i * 0.06 }}
              className="card card-hover rounded-xl p-6"
            >
              <div className="flex items-start justify-between">
                <span className="text-[14.5px] text-muted">{m.label}</span>
                <span
                  className="chip rounded-full px-2 py-0.5"
                  style={{ color, background: `${color}14` }}
                >
                  {neutral ? "—" : `${delta > 0 ? "+" : ""}${fmt(delta)}`}
                </span>
              </div>

              <div className="mt-4 flex items-end gap-3">
                <div>
                  <div className="chip text-faint">post</div>
                  <div className="font-display text-3xl tnum" style={{ color }}>
                    {fmt(m.post)}
                  </div>
                </div>
                <div className="pb-1.5">
                  <span className="chip text-faint">from {fmt(m.pre)}</span>
                </div>
              </div>

              {/* dual bar */}
              <div className="mt-4 space-y-1.5">
                <Bar value={m.pre / max} label="pre" color="rgba(255,255,255,0.18)" />
                <Bar value={m.post / max} label="post" color={color} />
              </div>
            </motion.div>
          );
        })}
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-x-6 gap-y-2 text-[13.5px] text-faint">
        <span className="chip text-gold">+24 edits → edit_memory</span>
        <span>·</span>
        <span>1 rule-distillation pass</span>
        <span>·</span>
        <span>5 docs: commitment · deed of trust · 1875 handwritten deed · ALTA survey · lis pendens</span>
      </div>
    </Section>
  );
}

function Bar({ value, label, color }: { value: number; label: string; color: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="chip w-7 shrink-0 text-faint">{label}</span>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/5">
        <motion.div
          initial={{ width: 0 }}
          whileInView={{ width: `${Math.max(value * 100, 3)}%` }}
          viewport={{ once: true }}
          transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
          className="h-full rounded-full"
          style={{ background: color }}
        />
      </div>
    </div>
  );
}
