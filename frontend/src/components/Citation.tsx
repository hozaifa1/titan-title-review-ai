import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import type { Citation } from "../data/demo";

export default function CitationChip({ c }: { c: Citation }) {
  const [open, setOpen] = useState(false);
  return (
    <span
      className="relative inline-block"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button className="chip inline-flex items-center gap-1 rounded border border-gold/25 bg-gold/[0.08] px-1.5 py-[1px] align-middle text-gold-bright transition-colors hover:border-gold/60 hover:bg-gold/15">
        <span className="opacity-60">[</span>
        p{c.page}
        <span className="opacity-50">:</span>
        {c.char_span[0]}–{c.char_span[1]}
        <span className="opacity-60">]</span>
      </button>
      <AnimatePresence>
        {open && (
          <motion.span
            initial={{ opacity: 0, y: 6, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 6, scale: 0.98 }}
            transition={{ duration: 0.18 }}
            className="absolute bottom-full left-0 z-30 mb-2 block w-72 rounded-lg border border-gold/25 bg-ink-850 p-3 shadow-2xl"
          >
            <span className="mb-1.5 flex items-center justify-between">
              <span className="chip text-gold">{c.doc_id}</span>
              <span className="chip text-faint">page {c.page}</span>
            </span>
            <span className="block font-mono text-[12px] leading-relaxed text-muted">
              “{c.snippet}”
            </span>
            <span className="mt-2 block border-t border-white/8 pt-1.5 chip text-faint">
              char span {c.char_span[0]}–{c.char_span[1]}
            </span>
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}
