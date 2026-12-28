import { motion } from "framer-motion";
import { FileSearch, Braces, Network, FileSignature, GraduationCap } from "lucide-react";
import { Section, SectionHeading } from "./ui";
import { pipeline } from "../data/demo";

const icons = [FileSearch, Braces, Network, FileSignature, GraduationCap];

export default function Pipeline() {
  return (
    <Section id="pipeline" className="py-24">
      <SectionHeading
        eyebrow="The pipeline"
        title={
          <>
            Five stages, every claim <span className="gold-text italic">traceable</span> to a span.
          </>
        }
        intro="A page-classified ingest, typed extraction, hybrid retrieval, parallel drafting, and a learning loop — each with an offline fallback so the pipeline works with no API key."
      />

      <div className="relative">
        {/* connecting spine */}
        <div className="absolute left-0 right-0 top-[34px] hidden h-px lg:block">
          <div className="rule-x h-px w-full" />
        </div>

        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-5">
          {pipeline.map((stage, i) => {
            const Icon = icons[i];
            return (
              <motion.div
                key={stage.id}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, margin: "-60px" }}
                transition={{ duration: 0.55, delay: i * 0.08 }}
                className="card card-hover group relative rounded-xl p-5"
              >
                <div className="mb-5 flex items-center justify-between">
                  <div className="flex h-[52px] w-[52px] items-center justify-center rounded-lg border border-gold/25 bg-gold/[0.07] text-gold-bright">
                    <Icon size={22} strokeWidth={1.5} />
                  </div>
                  <span className="chip text-faint">0{i + 1}</span>
                </div>

                <h3 className="font-display text-lg font-medium text-fg">{stage.title}</h3>
                <p className="mt-2 text-[14px] leading-relaxed text-muted">{stage.detail}</p>

                <div className="mt-4 flex flex-wrap gap-1.5">
                  {stage.tech.map((t) => (
                    <span
                      key={t}
                      className="chip rounded border border-white/8 bg-white/[0.03] px-1.5 py-0.5 text-faint"
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>
    </Section>
  );
}
