"use client"

import { useState } from "react"
import { motion } from "framer-motion"
import { ArrowRight } from "lucide-react"
import { Button } from "@/components/ui/button"
import { FileUpload } from "./FileUpload"
import { analyzeDataset } from "@/lib/api"
import type { PipelineResult } from "@/types"
import { LoadingSteps } from "@/components/shared/LoadingSteps"

interface Props {
  onResult: (result: PipelineResult) => void
}

export function UploadForm({ onResult }: Props) {
  const [file, setFile]         = useState<File | null>(null)
  const [targetCol, setTarget]  = useState("")
  const [loading, setLoading]   = useState(false)
  const [error, setError]       = useState<string | null>(null)

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!file) return

    setLoading(true)
    setError(null)

    try {
      const result = await analyzeDataset(file, targetCol || undefined)
      onResult(result)
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Something went wrong"
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <div className="progress-panel" role="status"><LoadingSteps /></div>

  return (
    <motion.form
      onSubmit={handleSubmit}
      initial={false}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-5"
    >
      <FileUpload
        file={file}
        onFile={setFile}
        onClear={() => setFile(null)}
      />

      <div>
        <label className="target-label" htmlFor="target-column">Target column <span>Optional</span></label>
        <input
          id="target-column"
          type="text"
          value={targetCol}
          onChange={(e) => setTarget(e.target.value)}
          placeholder="e.g. species"
          aria-describedby="target-help"
          className="target-input"
        />
        <p className="field-hint" id="target-help">Leave blank to use the last column.</p>
      </div>

      {error && (
        <motion.p
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="error-box" role="alert"
        >
          {error}
        </motion.p>
      )}

      <Button
        type="submit"
        disabled={!file || loading}
        className="analyze"
      >
        Analyze dataset <ArrowRight aria-hidden="true" />
      </Button>
    </motion.form>
  )
}
