import {
  useEffect,
  useRef,
  useState,
} from 'react'

import type { FormEvent } from 'react'

import {
  Link,
  useLocation,
  useSearchParams,
} from 'react-router-dom'

import {
  ShieldCheck,
  LogOut,
  Send,
  ArrowLeft,
  MessageSquare,
} from 'lucide-react'

import { useAuth } from '../context/AuthContext'

import { askQuestion } from '../api/qa'
import { ApiError } from '../api/client'

import { QAResult } from '../components/QAResult'

import type {
  AnswerMode,
  VerifiedQAResponse,
} from '../types/qa'


export function AskPage() {
  const [parameters] = useSearchParams()
  const location = useLocation()

  const rawId = parameters.get('document_id')

  const documentId =
    rawId === null ? null : Number(rawId)

  const invalidDocument =
    rawId !== null &&
    (
      !/^[1-9][0-9]*$/.test(rawId) ||
      !Number.isSafeInteger(documentId)
    )

  const documentName =
    typeof location.state?.documentName === 'string'
      ? location.state.documentName
      : null

  return (
    <AskWorkspace
      key={rawId ?? 'all'}
      documentId={documentId}
      documentName={documentName}
      invalidDocument={invalidDocument}
    />
  )
}


interface AskWorkspaceProps {
  documentId: number | null
  documentName: string | null
  invalidDocument: boolean
}


function AskWorkspace({
  documentId,
  documentName,
  invalidDocument,
}: AskWorkspaceProps) {
  const { token, signOut } = useAuth()

  const [query, setQuery] = useState('')

  const [mode, setMode] =
    useState<AnswerMode>('extractive')

  const [conflictAnalysis, setConflictAnalysis] =
    useState(documentId === null)

  const [result, setResult] =
    useState<VerifiedQAResponse | null>(null)

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const controllerRef =
    useRef<AbortController | null>(null)

  useEffect(() => {
    return () => {
      controllerRef.current?.abort()
    }
  }, [])

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()

    const question = query.trim()

    if (
      !token ||
      !question ||
      loading ||
      invalidDocument
    ) return

    setError('')
    setResult(null)
    setLoading(true)

    const controller = new AbortController()

    controllerRef.current = controller

    try {
      const response = await askQuestion(
        token,
        {
          query: question,
          document_id: documentId,
          answer_mode: mode,
          enable_conflict_analysis: conflictAnalysis,
        },
        controller.signal,
      )

      if (!controller.signal.aborted) {
        setResult(response)
      }

    } catch (error) {

      if (controller.signal.aborted) return

      if (
        error instanceof ApiError &&
        error.status === 401
      ) {
        signOut()
        return
      }

      setError(
        error instanceof Error
          ? error.message
          : 'Unable to answer your question.',
      )

    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
        setLoading(false)
      }
    }
  }

  function cancelRequest() {
    controllerRef.current?.abort()
    controllerRef.current = null
    setLoading(false)
  }

  return (
    <div className="workspace">

      <header className="workspace-header">

        <Link to="/" className="brand">
          <ShieldCheck size={28} />
          <span>VeritasRAG</span>
        </Link>

        <button
          className="logout-button"
          onClick={signOut}
        >
          <LogOut size={18} />
          Sign out
        </button>

      </header>

      <main className="workspace-content">

        <Link to="/" className="back-link">
          <ArrowLeft size={16} />
          Back to documents
        </Link>

        <h1>Ask your documents</h1>

        <section className="workspace-card">

          <form
            className="qa-form"
            onSubmit={handleSubmit}
          >

            <div className="qa-controls">

              <div>
                <span className="control-label">
                  Document scope
                </span>

                <p>
                  {documentId === null
                    ? 'All my documents'
                    : documentName ??
                      `Document #${documentId}`}
                </p>
              </div>

              <label>
                Answer mode

                <select
                  value={mode}
                  disabled={loading}
                  onChange={(event) =>
                    setMode(
                      event.target.value as AnswerMode,
                    )
                  }
                >
                  <option value="extractive">
                    Extractive — local models
                  </option>

                  <option value="generative">
                    Generative — external LLM
                  </option>
                </select>

              </label>

              <label className="conflict-toggle">

                <input
                  type="checkbox"
                  checked={conflictAnalysis}
                  disabled={loading}
                  onChange={(event) =>
                    setConflictAnalysis(
                      event.target.checked,
                    )
                  }
                />

                Detect source conflicts

              </label>

            </div>

            {mode === 'generative' && (
              <div className="qa-notice notice-warning">
                Generative mode may send your question
                and retrieved evidence to the configured
                external LLM provider.
              </div>
            )}

            {invalidDocument && (
              <div className="error-message" role="alert">
                Invalid document selection.
                Return to your document library.
              </div>
            )}

            <label>
              Your question

              <textarea
                value={query}
                maxLength={4000}
                rows={4}
                disabled={loading}
                required
                onChange={(event) =>
                  setQuery(event.target.value)
                }
                placeholder="Ask a question about your documents..."
              />
            </label>

            <div className="qa-actions">

              <small className="muted">
                {query.length}/4000 characters
              </small>

              {loading && (
                <button
                  type="button"
                  className="secondary-button"
                  onClick={cancelRequest}
                >
                  Stop waiting
                </button>
              )}

              <button
                type="submit"
                className="primary-button"
                disabled={
                  loading ||
                  !query.trim() ||
                  invalidDocument
                }
              >
                <Send size={18} />

                {loading
                  ? 'Analyzing documents...'
                  : 'Ask AI'}
              </button>

            </div>

          </form>

          {error && (
            <div className="error-message" role="alert">
              {error}
            </div>
          )}

          {loading && (
            <p role="status" className="muted">
              Retrieving, ranking and verifying evidence...
            </p>
          )}

        </section>

        {result ? (
          <QAResult result={result} />
        ) : !loading && !error && (
          <section className="workspace-card qa-empty">
            <MessageSquare size={36} />

            <h2>Ask your first question</h2>

            <p className="muted">
              Your answer, citations and verification
              results will appear here.
            </p>
          </section>
        )}

      </main>
    </div>
  )
}