import Nav from "./components/Nav";
import Hero from "./components/Hero";
import Pipeline from "./components/Pipeline";
import Ingest from "./components/Ingest";
import Review from "./components/Review";
import Learning from "./components/Learning";
import Eval from "./components/Eval";
import Footer from "./components/Footer";

export default function App() {
  return (
    <div className="relative min-h-screen">
      <div className="atmosphere" />
      <div className="grain" />
      <Nav />
      <main className="relative">
        <Hero />
        <Divider label="01 — Architecture" />
        <Pipeline />
        <Divider label="02 — Ingest" />
        <Ingest />
        <Divider label="03 — Review" />
        <Review />
        <Divider label="04 — Learning" />
        <Learning />
        <Divider label="05 — Evaluation" />
        <Eval />
      </main>
      <Footer />
    </div>
  );
}

function Divider({ label }: { label: string }) {
  return (
    <div className="relative z-10 mx-auto flex max-w-6xl items-center gap-4 px-6">
      <span className="chip whitespace-nowrap text-faint">{label}</span>
      <div className="rule-x h-px flex-1" />
    </div>
  );
}
