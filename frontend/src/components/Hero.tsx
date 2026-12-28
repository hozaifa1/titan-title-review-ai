import { motion } from "framer-motion";

const stats = [
  { k: "8", v: "ALTA sections, drafted in parallel" },
  { k: "6", v: "LLM providers, first-to-respond" },
  { k: "100%", v: "claims carry a char-span citation" },
];

const ease = [0.16, 1, 0.3, 1] as const;

export default function Hero() {
  return (
    <div id="top" className="relative z-10 mx-auto max-w-6xl px-6 pt-36 pb-20 md:pt-44">
      {/* floating seal mark */}
      <motion.div
        initial={{ opacity: 0, scale: 0.85 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 1.2, ease }}
        className="pointer-events-none absolute right-0 top-24 hidden lg:block"
      >
        <SealMark />
      </motion.div>

      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, ease }}
        className="mb-8 inline-flex items-center gap-2.5 rounded-full border border-white/10 bg-white/[0.03] px-4 py-1.5"
      >
        <span className="pulse-ring inline-block h-1.5 w-1.5 rounded-full bg-verde" />
        <span className="chip text-muted">grounded · cited · self-improving</span>
      </motion.div>

      <h1 className="font-display text-[clamp(2.8rem,8vw,6.2rem)] font-medium leading-[0.95] tracking-[-0.02em]">
        {["Title review,", "settled by"].map((line, i) => (
          <motion.span
            key={i}
            className="block"
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, delay: 0.1 + i * 0.12, ease }}
          >
            {line}
          </motion.span>
        ))}
        <motion.span
          className="gold-text block italic"
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.34, ease }}
        >
          evidence.
        </motion.span>
      </h1>

      <motion.p
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.5, ease }}
        className="mt-8 max-w-xl text-[16px] leading-relaxed text-muted"
      >
        Titan ingests messy real-estate title documents, extracts a typed schema with
        character-level provenance, retrieves the relevant passages, and drafts a cited
        ALTA-style review summary an operator can edit — then learns from every edit.
      </motion.p>

      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.62, ease }}
        className="mt-10 flex flex-wrap items-center gap-4"
      >
        <a
          href="#ingest"
          className="group relative overflow-hidden rounded-full bg-gold px-7 py-3 text-[14px] font-medium text-ink-950 transition-transform hover:scale-[1.02]"
        >
          <span className="relative z-10">Run a document →</span>
          <span className="absolute inset-0 -translate-x-full bg-gold-bright transition-transform duration-500 group-hover:translate-x-0" />
          <span className="relative z-10 hidden">.</span>
        </a>
        <a
          href="#review"
          className="rounded-full border border-white/12 px-7 py-3 text-[14px] text-fg transition-colors hover:border-gold/40 hover:text-gold-bright"
        >
          See a finished review
        </a>
      </motion.div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 1, delay: 0.85 }}
        className="mt-20 grid max-w-3xl grid-cols-1 gap-px overflow-hidden rounded-xl border border-white/8 sm:grid-cols-3"
      >
        {stats.map((s) => (
          <div key={s.v} className="bg-ink-900/60 p-6">
            <div className="font-display text-3xl text-gold-bright tnum">{s.k}</div>
            <div className="mt-2 text-[14px] leading-snug text-faint">{s.v}</div>
          </div>
        ))}
      </motion.div>
    </div>
  );
}

function SealMark() {
  return (
    <svg width="320" height="320" viewBox="0 0 320 320" fill="none" className="opacity-90">
      <defs>
        <radialGradient id="g" cx="50%" cy="40%" r="60%">
          <stop offset="0%" stopColor="#E0B65C" stopOpacity="0.25" />
          <stop offset="100%" stopColor="#C9A24B" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx="160" cy="160" r="150" fill="url(#g)" />
      <motion.g
        animate={{ rotate: 360 }}
        transition={{ duration: 90, repeat: Infinity, ease: "linear" }}
        style={{ transformOrigin: "160px 160px" }}
      >
        <circle cx="160" cy="160" r="118" stroke="#C9A24B" strokeWidth="1" opacity="0.5" strokeDasharray="2 7" />
      </motion.g>
      <circle cx="160" cy="160" r="96" stroke="#C9A24B" strokeWidth="1.2" opacity="0.7" />
      <circle cx="160" cy="160" r="70" stroke="#C9A24B" strokeWidth="0.8" opacity="0.4" />
      <path
        d="M160 96L172 142L218 154L172 166L160 212L148 166L102 154L148 142L160 96Z"
        fill="#E0B65C"
        opacity="0.85"
      />
      <text
        x="160"
        y="252"
        textAnchor="middle"
        fill="#C9A24B"
        fontFamily="JetBrains Mono, monospace"
        fontSize="10"
        letterSpacing="4"
        opacity="0.7"
      >
        T I T A N
      </text>
    </svg>
  );
}
