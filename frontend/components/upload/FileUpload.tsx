"use client"

import { useCallback, useState } from "react"
import { useDropzone } from "react-dropzone"
import { motion, AnimatePresence } from "framer-motion"
import { UploadCloud, FileText, X } from "lucide-react"
import { cn } from "@/lib/utils"

interface Props {
  onFile: (file: File) => void
  file: File | null
  onClear: () => void
}

export function FileUpload({ onFile, file, onClear }: Props) {
  const [isDragOver, setIsDragOver] = useState(false)

  const onDrop = useCallback(
    (accepted: File[]) => {
      if (accepted[0]) onFile(accepted[0])
      setIsDragOver(false)
    },
    [onFile]
  )

  const { getRootProps, getInputProps } = useDropzone({
    onDrop,
    accept: { "text/csv": [".csv"] },
    maxFiles: 1,
    onDragEnter: () => setIsDragOver(true),
    onDragLeave: () => setIsDragOver(false),
  })

  return (
    <AnimatePresence mode="wait">
      {file ? (
        <motion.div
          key="file"
          initial={false}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.95 }}
          className="file-chip"
        >
          <FileText className="h-6 w-6 shrink-0 text-teal-800" />
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium">{file.name}</p>
            <p className="field-hint">
              {(file.size / 1024).toFixed(1)} KB
            </p>
          </div>
          <button
            onClick={(e) => { e.stopPropagation(); onClear() }}
            type="button" aria-label="Remove selected file"
          >
            <X className="h-4 w-4" />
          </button>
        </motion.div>
      ) : (
        <motion.div
          key="dropzone"
          initial={false}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.95 }}
        >
          <div
            {...getRootProps({ role: "button", "aria-label": "Choose a CSV dataset" })}
            className={cn(
              "drop-area", isDragOver && "is-over"
            )}
          >
            <input {...getInputProps()} />
            <motion.div
              animate={isDragOver ? { scale: 1.15 } : { scale: 1 }}
              transition={{ type: "spring", stiffness: 300 }}
            >
              <UploadCloud className="upload-glyph" aria-hidden="true" />
            </motion.div>
            <div>
              <strong>{isDragOver ? "Drop your CSV here" : "Drop a CSV file here"}</strong>
              <small className="block">or browse files</small>
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
