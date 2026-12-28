import { motion } from "framer-motion";
import type { ReactNode } from "react";
import type { Flag, Confidence } from "../data/demo";

export const flagColor: Record<Flag, string> = {
  green: "var(--color-verde)",
  yellow: "var(--color-amber)",
  red: "var(--color-rust)",
};

export const flagLabel: Record<Flag, string> = {
  green: "Clear",
  yellow: "Review",
  red: "Defect",
};

export function FlagDot({ flag, size = 8 }: { flag: Flag; size?: number }) {
  return (
    <span
      style={{
        width: size,
        height: size,
        background: flagColor[flag],
        boxShadow: `0 0 12px ${flagColor[flag]}`,
      }}
      className="inline-block rounded-full"
    />
  );
}

export function ConfidenceBadge({ value }: { value: Confidence }) {
  const map: Record<Confidence, { c: string; w: number }> = {
    high: { c: "var(--color-verde)", w: 3 },
    medium: { c: "var(--color-amber)", w: 2 },
    low: { c: "var(--color-rust)", w: 1 },
  };
  const { c, w } = map[value];
  return (
    <span className="chip inline-flex items-center gap-1 text-faint uppercase tracking-wider">
      <span className="flex items-end gap-[2px]" style={{ height: 9 }}>
        {[1, 2, 3].map((i) => (
          <span
            key={i}
            style={{
              width: 2,
              height: 3 + i * 2,
              background: i <= w ? c : "rgba(255,255,255,0.14)",
            }}
          />
        ))}
      </span>
      {value}
    </span>
  );
}

export function SectionHeading({
  eyebrow,
  title,
  intro,
  id,
}: {
  eyebrow: string;
  title: ReactNode;
  intro?: string;
  id?: string;
}) {
  return (
    <div id={id} className="mb-12 max-w-2xl scroll-mt-24">
      <motion.div
        initial={{ opacity: 0, y: 14 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-80px" }}
        transition={{ duration: 0.6 }}
      >
        <div className="eyebrow mb-4">{eyebrow}</div>
        <h2 className="font-display text-4xl md:text-5xl font-medium leading-[1.05] text-fg">
          {title}
        </h2>
        {intro && <p className="mt-5 text-muted text-[15px] leading-relaxed">{intro}</p>}
      </motion.div>
    </div>
  );
}

export function Section({
  children,
  className = "",
  id,
}: {
  children: ReactNode;
  className?: string;
  id?: string;
}) {
  return (
    <section id={id} className={`relative z-10 mx-auto w-full max-w-6xl px-6 ${className}`}>
      {children}
    </section>
  );
}
