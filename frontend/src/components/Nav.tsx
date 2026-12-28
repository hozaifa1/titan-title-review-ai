import { useEffect, useState } from "react";

const links = [
  { href: "#pipeline", label: "Pipeline" },
  { href: "#ingest", label: "Ingest" },
  { href: "#review", label: "Review" },
  { href: "#learning", label: "Learning" },
  { href: "#eval", label: "Evaluation" },
];

export default function Nav() {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className="fixed inset-x-0 top-0 z-50 transition-all duration-500"
      style={{
        background: scrolled ? "rgba(9,11,15,0.78)" : "transparent",
        backdropFilter: scrolled ? "blur(14px)" : "none",
        borderBottom: scrolled ? "1px solid rgba(255,255,255,0.06)" : "1px solid transparent",
      }}
    >
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
        <a href="#top" className="flex items-center gap-3">
          <svg width="26" height="26" viewBox="0 0 32 32" fill="none">
            <circle cx="16" cy="16" r="10.5" stroke="#C9A24B" strokeWidth="1.3" />
            <circle cx="16" cy="16" r="7" stroke="#C9A24B" strokeWidth="0.8" opacity="0.6" />
            <path
              d="M16 9.5L18 14.5L23 16L18 17.5L16 22.5L14 17.5L9 16L14 14.5L16 9.5Z"
              fill="#E0B65C"
            />
          </svg>
          <span className="font-display text-lg font-medium tracking-tight">Titan</span>
          <span className="chip hidden text-faint sm:inline">title-review-ai</span>
        </a>

        <nav className="hidden items-center gap-7 md:flex">
          {links.map((l) => (
            <a
              key={l.href}
              href={l.href}
              className="text-[14.5px] text-muted transition-colors hover:text-gold"
            >
              {l.label}
            </a>
          ))}
        </nav>

        <a
          href="#review"
          className="group flex items-center gap-2 rounded-full border border-gold/40 bg-gold/10 px-4 py-1.5 text-[14.5px] text-gold-bright transition-all hover:bg-gold/20"
        >
          Open workspace
          <span className="transition-transform group-hover:translate-x-0.5">→</span>
        </a>
      </div>
    </header>
  );
}
