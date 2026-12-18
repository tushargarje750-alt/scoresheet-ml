"use client"

import Image from "next/image"
import { useState } from "react"
import { ChartNoAxesColumnIncreasing, GitBranch } from "lucide-react"
import { UploadForm } from "@/components/upload/UploadForm"
import { ResultsDashboard } from "@/components/results/ResultsDashboard"
import type { PipelineResult } from "@/types"

export default function Home() {
  const [result, setResult] = useState<PipelineResult | null>(null)

  return (
    <>
      <header className="masthead">
        <div className="frame masthead-inner">
          <span className="wordmark"><ChartNoAxesColumnIncreasing aria-hidden="true" />ScoreSheet <b>ML</b></span>
          <a href="https://github.com/tushargarje750-alt/scoresheet-ml" aria-label="Visit GitHub" title="Visit GitHub" target="_blank" rel="noopener noreferrer">
            <GitBranch size={18} aria-hidden="true" />
          </a>
        </div>
      </header>
      <main className="frame stage">
        {result ? (
          <section className="results-shell" aria-label="Analysis results">
            <ResultsDashboard result={result} onReset={() => setResult(null)} />
          </section>
        ) : (
          <div className="workspace">
            <section className="intro">
              <h1>Compare models<br />on <em>your data.</em></h1>
              <p>Rank classifiers by macro F1, compare clustering scores, and download a report from one labeled CSV.</p>
              <figure className="iris-figure">
                <figcaption><strong>Iris sample</strong><span>150 flowers · 3 species</span></figcaption>
                <Image src="/iris-petals.svg" width={880} height={320} unoptimized alt="Petal length versus width in centimeters. Setosa forms a distinct group of shorter, narrower petals. Versicolor and virginica overlap." />
                <div className="legend"><span>Setosa</span><span>Versicolor</span><span>Virginica</span></div>
              </figure>
            </section>
            <section className="dataset-panel" aria-labelledby="upload-title">
              <h2 id="upload-title">Dataset setup</h2>
              <p className="panel-subtitle">Choose the CSV you want to analyze.</p>
              <UploadForm onResult={setResult} />
            </section>
          </div>
        )}
      </main>
    </>
  )
}
